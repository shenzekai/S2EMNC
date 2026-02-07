import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
import torch
from pprint import pprint
from transformers import AutoTokenizer, AutoModel, TrainingArguments, Trainer, IntervalStrategy, AutoModelForCausalLM, \
    LlamaTokenizer, LlamaModel
import pandas as pd
from gensim.scripts.glove2word2vec import glove2word2vec
from gensim.models import KeyedVectors



import torch.nn.functional as F
def print_param_per_module(model):
    print("\n=== Parameter count per module ===")
    for name, module in model.named_modules():
        # Skip the top-level model itself (change to continue if you want it displayed)
        if name == "":
            continue

        param_count = sum(p.numel() for p in module.parameters(recurse=False))
        if param_count > 0:
            pprint(f"{name:40s}  {param_count / 1e6:.4f} M params")


def print_requires_grad(model):
    print(f"{'Parameter Name':<60} | Requires Grad")
    print("-" * 70)
    for name, param in model.named_parameters():
        print(f"{name:<60} | {param.requires_grad}")


def load_llm_model(plm_path, cache_dir, save_dir, token=None, device="cuda", move_to_device=True):
    """
    Simplified loading logic (same as original):
      1) Prefer loading from local save_dir if present
      2) Else try loading from plm_path + cache_dir with local_files_only=True (no network)
      3) Finally, attempt to download and cache to cache_dir then save to save_dir
    Returns (model, tokenizer)

    Note:
      - For Llama-style models (detected as in your original code), LlamaModel will be used; otherwise AutoModel is used.
      - To handle older/newer HuggingFace parameter names (use_auth_token vs token), address externally or replace token→use_auth_token.
    """
    # Choose which class to use (keep your original Llama detection logic)
    is_llama = plm_path.startswith("/meta-llama")
    ModelLoad = LlamaModel.from_pretrained if is_llama else AutoModel.from_pretrained
    TokenizerLoad = AutoTokenizer.from_pretrained

    # Fixed kwargs
    base_kwargs = dict(low_cpu_mem_usage=True, torch_dtype=torch.float32)

    # 1) If save_dir contains model files, load from it first
    if os.path.isdir(save_dir):
        print(f"🔁 Loading model from local folder: {save_dir}")
        model = ModelLoad(save_dir, **base_kwargs)
        tokenizer = TokenizerLoad(save_dir, use_fast=False)
        if move_to_device:
            model = model.to(device)
        return model, tokenizer

    # Small helper: try one from_pretrained (can toggle local_files_only)
    def try_load(source, local_only=False, cache_dir_arg=None):
        kwargs = dict(base_kwargs)
        if local_only:
            kwargs["local_files_only"] = True
            if cache_dir_arg:
                kwargs["cache_dir"] = cache_dir_arg
        else:
            if cache_dir_arg:
                kwargs["cache_dir"] = cache_dir_arg
        if token:
            # Keep your original token parameter; to support older transformers API, change to use_auth_token=token
            kwargs["token"] = token
        return ModelLoad(source, **kwargs)

    # 2) Try loading from plm_path's local cache (no network)
    try:
        print(f"🔍 Trying to load from local cache (no network) in {cache_dir} ...")
        model = try_load(plm_path, local_only=True, cache_dir_arg=cache_dir)
        tokenizer = TokenizerLoad(plm_path, local_files_only=True, cache_dir=cache_dir, use_fast=False)
        if move_to_device:
            model = model.to(device)
        print("✅ Loaded from local cache.")
        return model, tokenizer
    except Exception as e:
        print("⚠️ Not found in local cache (or local-only load failed):", e)

    # 3) Download and cache to cache_dir, then save to save_dir
    try:
        print(f"🌐 Downloading model '{plm_path}' from HuggingFace into cache_dir={cache_dir} ...")
        model = try_load(plm_path, local_only=False, cache_dir_arg=cache_dir)
        tokenizer = TokenizerLoad(plm_path, cache_dir=cache_dir, use_fast=False)
        if move_to_device:
            model = model.to(device)

        # Save to save_dir so local dir is preferred next time
        os.makedirs(save_dir, exist_ok=True)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        print("📥 Download finished and cached to disk.")
        return model, tokenizer
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model '{plm_path}'.\n"
            f"Attempted local dir ({save_dir}), local cache ({cache_dir}), and HF download.\n"
            f"Error from download attempt: {e}\n\n"
            "If the model is private, pass a valid token. If running in a restricted environment, "
            "ensure network access and write permission to cache_dir/save_dir."
        )

def mean_pooling(last_hidden_state, attention_mask):
    # last_hidden_state: [B, T, D], attention_mask: [B, T]
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)  # [B, T, 1]
    summed = (last_hidden_state * mask).sum(dim=1)                    # [B, D]
    counts = mask.sum(dim=1).clamp(min=1e-9)                          # [B, 1]
    return summed / counts                                           # [B, D]

def last_token_pooling(last_hidden_state, attention_mask):
    # take representation of last non-pad token for each sequence
    # attention_mask: [B, T] of 0/1
    lengths = attention_mask.sum(dim=1)                              # [B]
    # gather index = lengths-1
    idx = (lengths - 1).clamp(min=0).long()                          # [B]
    batch_idx = torch.arange(last_hidden_state.size(0), device=last_hidden_state.device)
    return last_hidden_state[batch_idx, idx, :]                      # [B, D]

def encode_labels_offline(
    dataset,
    label_path,
    model_name,
    save_dir,
    device="cuda",
    batch_size=16,
    pooling="mean",        # "mean" | "cls" | "last" | "last4_mean"
    fp16=False,
    normalize=True,
    verbose=True
):
    """
    Encode label name+description into embeddings and save them.
    pooling:
      - "mean": mean pooling over tokens (recommended default)
      - "cls": use token 0 (CLS) from last_hidden_state
      - "last": use last non-pad token representation
      - "last4_mean": average mean-pooled vectors from last 4 layers (slower, often better)
    """
    if pooling not in {"mean", "cls", "last", "last4_mean"}:
        raise ValueError("pooling must be one of 'mean','cls','last','last4_mean'")

    if verbose:
        print(f"Loading model {model_name} ...")
    model, tokenizer = load_llm_model(model_name, cache_dir='/.cache/huggingface/save_dir',
                                      save_dir=save_dir, device=device, move_to_device=True)
    model.eval()
    # read labels
    df = pd.read_csv(label_path).fillna('')
    texts = [f"label: {lab}\ndescription: {des}" for lab, des in zip(df['label'], df['description'])]

    all_embs = []
    dtype = torch.float16 if fp16 else torch.float32

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            if pooling == "last4_mean":
                # need hidden states
                outputs = model(**enc, output_hidden_states=True)
                # outputs.hidden_states: tuple of layers, each [B, T, D]
                last4 = outputs.hidden_states[-4:]  # list of 4 tensors
                pooled_layers = []
                for hs in last4:
                    pooled_layers.append(mean_pooling(hs, enc['attention_mask']))  # [B, D]
                emb = torch.stack(pooled_layers, dim=0).mean(dim=0)  # [B, D]
            else:
                outputs = model(**enc)  # at least returns last_hidden_state
                last_hidden = outputs.last_hidden_state  # [B, T, D]

                if pooling == "mean":
                    emb = mean_pooling(last_hidden, enc['attention_mask'])
                elif pooling == "cls":
                    # use first token (CLS). If model has pooler_output and you prefer it, swap here.
                    emb = last_hidden[:, 0, :]
                elif pooling == "last":
                    emb = last_token_pooling(last_hidden, enc['attention_mask'])
                else:
                    # fallback just to mean
                    emb = mean_pooling(last_hidden, enc['attention_mask'])

        if fp16:
            emb = emb.to(dtype=torch.float16)
        else:
            emb = emb.to(dtype=torch.float32)

        if normalize:
            emb = F.normalize(emb, p=2, dim=1)

        all_embs.append(emb.cpu())

    label_embeddings = torch.cat(all_embs, dim=0)  # [num_labels, D]
    label_embeddings = label_embeddings.to(torch.float32)  # or .float()
    print(f"Encoded {len(texts)} labels into embeddings of shape {label_embeddings.shape}")
    label_dir = os.path.dirname(label_path)
    save_path = f'{label_dir}/{model_name.replace("/", "_")}_{pooling}_{dataset}_label_embeddings.pt'
    torch.save({
        "label_texts": texts,
        "embs": label_embeddings,
        "model_name": model_name,
        "pooling": pooling,
        "normalize": normalize
    }, save_path)
    if verbose:
        print(f"Saved label embeddings to {save_path}, shape = {label_embeddings.shape}")
    return save_path

class Truncator:
    """
    Unified truncation utilities (two kinds):
    1) Text-level truncation  (truncate_text)
    2) Tensor-level truncation  (truncate_tensors)
    """

    def __init__(self, tokenizer, max_len=None):
        self.tokenizer = tokenizer
        self.max_len = max_len if max_len is not None else tokenizer.model_max_length

    # ----------------------------
    # A) Text-level truncation
    # ----------------------------
    def truncate_text(self, template_l, text, template_r):
        """
        Truncate `text` so that the token count of `template_l + text + template_r` ≤ max_len
        """
        tokenizer = self.tokenizer
        max_len = self.max_len

        # ===== 1. Tokenize WITHOUT special tokens =====
        L_ids = tokenizer(template_l, add_special_tokens=False)["input_ids"]
        T_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        R_ids = tokenizer(template_r, add_special_tokens=False)["input_ids"]

        bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
        # print('before truncate:', len(bos) , len(L_ids), len(T_ids), len(R_ids), len(eos))
        # ===== 2. Compute available budget =====
        # Final structure:
        # BOS + L_ids + T_truncated + R_ids + EOS
        fixed = len(bos) + len(L_ids) + len(R_ids) + len(eos)

        budget = max_len - fixed
        if budget <= 0:
            # Template is already too long
            return bos + L_ids + R_ids + eos

        # ===== 3. Truncate middle text =====
        if len(T_ids) > budget:
            T_ids = T_ids[:budget]
        # ===== 4. Compose final ids =====
        final_ids = bos + L_ids + T_ids + R_ids + eos
        # print(fixed,len(L_ids),len(R_ids),len(T_ids))
        return final_ids
    # ----------------------------
    # B) Tensor-level truncation (your code)
    # ----------------------------
    def truncate_tensors(self, input_ids, labels, node_id, attention_mask):
        """
        input_ids, labels, node_id, attention_mask: shape (B, L)
        """
        max_len = self.max_len

        if input_ids.size(1) <= max_len:
            return input_ids, labels, node_id, attention_mask

        input_ids = input_ids[:, :max_len].contiguous()
        labels = labels[:, :max_len].contiguous()
        node_id = node_id[:, :max_len].contiguous()
        attention_mask = attention_mask[:, :max_len].contiguous()

        return input_ids, labels, node_id, attention_mask
