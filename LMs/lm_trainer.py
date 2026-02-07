import os
import time

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
import torch
import numpy as np
from pprint import pprint
from transformers import AutoTokenizer, AutoModel, TrainingArguments, Trainer, IntervalStrategy, AutoModelForCausalLM, \
    LlamaTokenizer, LlamaModel
# from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
from core.LMs.model import BertClassifier, BertClaInfModel, LlamaClassifier, LlamaClaInfModel
from core.data_utils.dataset import Dataset
from core.data_utils.load import load_data
from core.utils import init_path, time_logger
from core.utils import get_metrics, print_model_detailed
from core.LMs.LM_utils import *
from core.LMs.prompt_template import *

# from peft import get_peft_model, LoraConfig, TaskType


# def compute_metrics(p):
#     from sklearn.metrics import accuracy_score
#     pred, labels = p
#     pred = np.argmax(pred, axis=1)
#     accuracy = accuracy_score(y_true=labels, y_pred=pred)
#     return {"accuracy": accuracy}

# _old_forward = LlamaRotaryEmbedding.forward
#
# def _patched_forward(self, x, seq_len_dim: int = 1):
#     # x may be on a GPU; ensure inv_freq is on the same device
#     if hasattr(self, "inv_freq") and self.inv_freq.device != x.device:
#         # move inv_freq to x's device (note: this causes a cross-device copy)
#         self.inv_freq = self.inv_freq.to(x.device)
#     return _old_forward(self, x, seq_len_dim)

# LlamaRotaryEmbedding.forward = _patched_forward

# Modified compute_metrics for multi-label classification
def compute_metrics(p):
    preds, labels = p
    # For multi-label classification, apply sigmoid then threshold at 0.5 for binarization
    preds = torch.sigmoid(torch.tensor(preds)).numpy()
    pred_labels = (preds > 0.5).astype(int)

    # Compute multi-label metrics
    all_metrics = get_metrics(
        labels, pred_labels, preds
    )

    return all_metrics

def load_llama_model(plm_path, cache_dir, save_dir, token=None, device="cuda", use_device_to_move=True):
    """
    Logic:
      1) If plm_path is a local dir and exists, load from it
      2) Else try to load from cache_dir with local_files_only=True (no network)
      3) Otherwise download from HuggingFace and cache to cache_dir (network/token required)
    Returns (model, tokenizer)
    """
    # 1) Prefer local directory
    if os.path.isdir(save_dir):
        print(f"🔁 Loading model from local folder: {save_dir}")
        model = LlamaModel.from_pretrained(
            save_dir,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            # device_map="auto",
            use_cache=False,  # disable KV cache
        )

        tokenizer = AutoTokenizer.from_pretrained(save_dir, use_fast=False)

        return model, tokenizer

    # 2) Try loading from cache_dir's local cache (no network)

    try:
        print(f"🔍 Trying to load from local cache (no network) in {save_dir} ...")
        model = LlamaModel.from_pretrained(
            plm_path,
            local_files_only=True,
            cache_dir=cache_dir,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            # device_map="balanced"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            plm_path,
            local_files_only=True,
            cache_dir=cache_dir,
            use_fast=False
        )
        if use_device_to_move:
            model = model.to(device)
        print("✅ Loaded from local cache.")
        return model, tokenizer
    except Exception as e:
        print("⚠️ Not found in local cache (or local-only load failed):", e)

    # 3) Download from HuggingFace and cache to cache_dir (network/token required)
    try:
        print(f"🌐 Downloading model '{plm_path}' from HuggingFace into cache_dir={save_dir} ...")
        model = LlamaModel.from_pretrained(
            plm_path,
            cache_dir=cache_dir,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            token=token  # token optional; required for private models
        )
        tokenizer = AutoTokenizer.from_pretrained(
            plm_path,
            cache_dir=cache_dir,
            use_fast=False,
            token=token
        )
        if use_device_to_move:
            model = model.to(device)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        print("📥 Download finished and cached to disk.")
        # reload from save_dir — verify package works properly
        print(f"🔁 Reloading from local dir: {save_dir}")
        model2 = AutoModelForCausalLM.from_pretrained(save_dir, torch_dtype=torch.float16)
        # tokenizer2 = AutoTokenizer.from_pretrained(save_dir, use_fast=False)

        model2.to(device)

        print("✅ Download + save + reload successful.")
        return model, tokenizer
    except Exception as e:
        # Provide a friendlier error message
        raise RuntimeError(
            f"Failed to load model '{plm_path}'.\n"
            f"Attempted local dir, local cache ({cache_dir}), and HF download.\n"
            f"Error from download attempt: {e}\n\n"
            "If the model is private, pass a valid token via args.hf_token. "
            "If running in a restricted environment, ensure network access and write permission to cache_dir."
        )

class LMTrainer():
    def __init__(self, cfg):
        self.dataset_name = cfg.dataset
        self.seed = cfg.seed

        self.model_name = cfg.lm.model.name
        self.feat_shrink = cfg.lm.model.feat_shrink

        self.weight_decay = cfg.lm.train.weight_decay
        self.dropout = cfg.lm.train.dropout
        self.att_dropout = cfg.lm.train.att_dropout
        self.cla_dropout = cfg.lm.train.cla_dropout
        self.batch_size = cfg.lm.train.batch_size
        self.epochs = cfg.lm.train.epochs
        self.warmup_epochs = cfg.lm.train.warmup_epochs
        self.eval_patience = cfg.lm.train.eval_patience
        self.grad_acc_steps = cfg.lm.train.grad_acc_steps
        self.lr = cfg.lm.train.lr

        self.use_gpt_str = "2" if cfg.lm.train.use_gpt else ""
        # from datetime import datetime
        # Get current time, formatted compactly
        # now = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = f'output/{self.dataset_name}{self.use_gpt_str}/{self.model_name}-seed{self.seed}'
        self.ckpt_dir = f'prt_lm/{self.dataset_name}{self.use_gpt_str}/{self.model_name}-seed{self.seed}'
        device = f'cuda:{cfg.device}' if torch.cuda.is_available() and cfg.device >= 0 else 'cpu'
        # Preprocess data
        raw_data, num_classes, text = load_data(
            device=cfg.device, dataset=self.dataset_name, use_text=True, use_gpt=cfg.lm.train.use_gpt, seed=self.seed)

        from torch_geometric.data import HeteroData
        if isinstance(raw_data, HeteroData):
            print("Detected HeteroData. Converting to homogeneous format for LM training...")

            homo_data = raw_data.to_homogeneous()
            num_user = raw_data['user'].num_nodes

            full_y = torch.zeros((homo_data.num_nodes, num_classes))
            full_y[num_user:] = raw_data['business'].y
            self.data = homo_data
            self.data.y = full_y

            def get_full_mask(short_mask):
                m = torch.zeros(homo_data.num_nodes, dtype=torch.bool)
                m[num_user:] = short_mask
                return m

            self.data.train_mask = get_full_mask(raw_data['business'].train_mask)
            self.data.val_mask = get_full_mask(raw_data['business'].val_mask)
            self.data.test_mask = get_full_mask(raw_data['business'].test_mask)

            full_text = [""] * homo_data.num_nodes
            for i, t in enumerate(text):
                full_text[num_user + i] = t
            text = full_text

        else:
            self.data = raw_data

        self.num_nodes = self.data.y.size(0)
        self.n_labels = num_classes
        if cfg.autodl:
            cfg.lm.model.save_dir = '/Llama-3.1-8B'
            cfg.lm.model.plm_path = 'meta-llama/Llama-3.1-8B'
            self.output_dir = f'output/{self.dataset_name}{self.use_gpt_str}/{self.model_name}-seed{self.seed}'
        # Define pretrained tokenizer and model
        if cfg.lm.model.name == 'microsoft/deberta-base':
            bert_model = AutoModel.from_pretrained(self.model_name)
            self.model = BertClassifier(bert_model,
                                        n_labels=self.n_labels,
                                        feat_shrink=self.feat_shrink)
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        elif cfg.lm.model.name == '/meta-llama/llama-3.2-3B' or cfg.lm.model.name == '/meta-llama/llama-3.1-8B':
            # base_model, tokenizer = load_llm_model(
            #     cfg.lm.model.plm_path,
            #     save_dir=cfg.lm.model.save_dir,
            #     cache_dir='/.cache/huggingface/',
            #     token=cfg.hf_token,
            #     device=device,
            #     move_to_device=True  # If using device_map="auto" or similar, set False and handle separately
            # )
            base_model, tokenizer = load_llama_model(
                cfg.lm.model.plm_path,
                save_dir=cfg.lm.model.save_dir,
                cache_dir='/.cache/huggingface/',
                token=cfg.hf_token,
                device=device,
                use_device_to_move=True  # If using device_map="auto" or similar, set False and handle separately
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                base_model.config.pad_token_id = tokenizer.eos_token_id
            # Select mode
            if cfg.lm.train.mode == 'wo_ft':
                # Freeze base model; remove custom replacements and add a namespace if needed
                for p in base_model.parameters():
                    p.requires_grad = False
                self.model = LlamaClassifier(base_model, n_labels=self.n_labels, feat_shrink=self.feat_shrink,
                                             dropout=self.dropout, multi_label=True, pooling='last')

            elif cfg.lm.train.mode == 'lora':

                # LoRA hyperparams (adjust as needed)
                peft_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    inference_mode=False,
                    r=8,
                    lora_alpha=32,
                    lora_dropout=0.1,
                    target_modules=["q_proj", "v_proj"],  # Note: module names may vary across transformers versions; verify
                )
                base_model = get_peft_model(base_model, peft_config)
                self.model = LlamaClassifier(base_model, n_labels=self.n_labels,
                                             feat_shrink=self.feat_shrink, dropout=self.dropout,
                                             multi_label=True, pooling='last')
                self._llama_mode = 'lora'
            else:
                raise ValueError(f"Unknown cfg.lm.train.mode: {cfg.lm.model.name}")
        else:
            raise ValueError(f"Unknown cfg.lm.model.name: {cfg.lm.model.name}")
        if self.seed==0:
            pprint(self.model)
            print_param_per_module(self.model)

        self.model.config.dropout = self.dropout
        self.model.config.attention_dropout = self.att_dropout
        # print_model_detailed(self.model)
        self.trunc = Truncator(tokenizer, max_len=800)
        # Preprocess text data

        X = tokenizer(text, padding=True, truncation=True, max_length=512)  # original setting is 512; for LLMs consider increasing (e.g., to 2048)

        dataset = Dataset(X, self.data.y.tolist())
        self.inf_dataset = dataset

        self.train_dataset = torch.utils.data.Subset(
            dataset, self.data.train_mask.nonzero().squeeze().tolist())
        self.val_dataset = torch.utils.data.Subset(
            dataset, self.data.val_mask.nonzero().squeeze().tolist())
        self.test_dataset = torch.utils.data.Subset(
            dataset, self.data.test_mask.nonzero().squeeze().tolist())
        trainable_params = sum(p.numel()
                               for p in self.model.parameters() if p.requires_grad)

        pprint(f"\nNumber of parameters: {trainable_params}")

    @time_logger
    def train(self):
        # Define training parameters
        eq_batch_size = self.batch_size * 4
        train_steps = self.num_nodes // eq_batch_size + 1
        eval_steps = self.eval_patience // eq_batch_size
        warmup_steps = int(self.warmup_epochs * train_steps)

        # Define Trainer
        args = TrainingArguments(
            output_dir=self.output_dir,
            do_train=True,
            do_eval=True,
            eval_steps=eval_steps,
            evaluation_strategy=IntervalStrategy.STEPS,
            save_steps=eval_steps,
            learning_rate=self.lr,
            weight_decay=self.weight_decay,
            save_total_limit=1,
            load_best_model_at_end=True,
            gradient_accumulation_steps=self.grad_acc_steps,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size * 8,
            warmup_steps=warmup_steps,
            num_train_epochs=self.epochs,
            dataloader_num_workers=1,
            fp16=True,
            dataloader_drop_last=True,
            disable_tqdm=True,
            # <<< minimal deepspeed patch: specify the deepspeed config file path (relative or absolute) >>>
            # deepspeed="deepspeed_config.json",
        )
        # Override Trainer: set DDP, data device, and loss manually (depends on SFT version)
        self.trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            compute_metrics=compute_metrics,
            # callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )

        # Train pre-trained model
        print_requires_grad(self.model)

        t1 = time.time()
        self.trainer.train()
        t2 = time.time()
        print(f"Training time: {t2 - t1:.2f} seconds")
        # Save model:
        os.makedirs(os.path.dirname(self.ckpt_dir), exist_ok=True)
        if getattr(self, '_llama_mode', None) == 'lora':
            # If using peft/LoRA, save the Peft model (including adapter weights)
            try:
                # If self.model.base_model is a PeftModel, save_pretrained will include adapters
                # But wrappers may differ; prefer saving the base_model
                base = getattr(self.model, 'base_model', None)
                if base is not None and hasattr(base, 'save_pretrained'):
                    base.save_pretrained(self.ckpt_dir)
                else:
                    # fallback: save model.state_dict
                    torch.save(self.model.state_dict(), os.path.join(self.ckpt_dir + ".ckpt"))
            except Exception as e:
                print("Warning: failed to save peft model via save_pretrained(), fallback to state_dict().", e)
                torch.save(self.model.state_dict(), os.path.join(self.ckpt_dir + ".ckpt"))
        else:
            # For only-head or similar setups, save state_dict
            torch.save(self.model.state_dict(), init_path(f"{self.ckpt_dir}.ckpt"))
        torch.save(self.model.state_dict(), init_path(f"{self.ckpt_dir}.ckpt"))
        print(f'LM saved to {self.ckpt_dir}.ckpt')

    @time_logger
    @torch.no_grad()
    def eval_and_save(self, is_test=False):
        # prepare memmap dims
        if self.feat_shrink:
            feat_dim = self.feat_shrink
        else:
            # try to read hidden size from base model config
            try:
                # if LlamaClassifier, base_model present at self.model.base_model
                base_cfg = getattr(self.model, 'base_model', None)
                if base_cfg is None:
                    base_cfg = getattr(self.model, 'bert_encoder', None)
                feat_dim = int(base_cfg.config.hidden_size)
            except Exception:
                feat_dim = 768

        emb = np.memmap(init_path(f"{self.ckpt_dir}.emb"),
                        dtype=np.float16,
                        mode='w+',
                        shape=(self.num_nodes,
                               self.feat_shrink if self.feat_shrink else feat_dim), )  #
        pred = np.memmap(init_path(f"{self.ckpt_dir}.pred"),
                         dtype=np.float16,
                         mode='w+',
                         shape=(self.num_nodes, self.n_labels))
        if is_test:
            self.model.load_state_dict(torch.load(init_path(f"{self.ckpt_dir}.ckpt")))
            print(f'LM loaded from {self.ckpt_dir}.ckpt')
        # choose correct inference wrapper
        if isinstance(self.model, BertClassifier):
            inf_model = BertClaInfModel(self.model, emb, pred, feat_shrink=self.feat_shrink)
        else:
            inf_model = LlamaClaInfModel(self.model, emb, pred, feat_shrink=self.feat_shrink, pooling='last')
        inf_model.eval()
        inference_args = TrainingArguments(
            output_dir=self.output_dir,
            do_train=False,
            do_predict=True,
            per_device_eval_batch_size=self.batch_size * 8,
            dataloader_drop_last=False,
            dataloader_num_workers=1,
            fp16_full_eval=True,
            disable_tqdm=True,
        )

        trainer = Trainer(model=inf_model, args=inference_args)
        predictions = trainer.predict(self.inf_dataset)

        # Get predicted probabilities and labels
        logits = torch.tensor(predictions.predictions, dtype=torch.float32)
        pred_probs = torch.sigmoid(logits).numpy()
        pred_labels = (pred_probs > 0.5).astype(int)

        if "ogbn" in self.dataset_name:
            from ogb.nodeproppred import Evaluator
            _evaluator = Evaluator(name=self.dataset_name)
        else:
            from core.GNNs.gnn_utils import Evaluator
            _evaluator = Evaluator(name=self.dataset_name)

        # def evaluator(preds, labels): return _evaluator.eval({
        #     "y_true": torch.tensor(labels).view(-1, 1),
        #     "y_pred": torch.tensor(preds).view(-1, 1),
        # })["acc"]

        # def eval(x): return evaluator(
        #     np.argmax(pred[x], -1), self.data.y[x])

        # train_acc = eval(self.data.train_mask)
        # val_acc = eval(self.data.val_mask)
        # test_acc = eval(self.data.test_mask)
        # print(
        #     f'[LM] TrainAcc: {train_acc:.4f}, ValAcc: {val_acc:.4f}, TestAcc: {test_acc:.4f}\n')
        # return {'TrainAcc': train_acc, 'ValAcc': val_acc, 'TestAcc': test_acc}

        # Compute multi-label metrics
        def eval_multi_label(mask):
            true_labels = self.data.y[mask].numpy()
            pred_probs_mask = pred_probs[mask]
            pred_labels_mask = pred_labels[mask]

            all_metrics = get_metrics(
                true_labels, pred_labels_mask, pred_probs_mask
            )
            return all_metrics

        train_metrics = eval_multi_label(self.data.train_mask)
        val_metrics = eval_multi_label(self.data.val_mask)
        test_metrics = eval_multi_label(self.data.test_mask)

        # Save test results as an npz file
        results_path = init_path(f"{self.ckpt_dir}_{self.seed}_results.npz")
        print(f'Results saved to {results_path}')
        np.savez(
            results_path,
            train_true_labels=self.data.y[self.data.train_mask].cpu().numpy(),
            train_pred_probs=pred_probs[self.data.train_mask.cpu()],
            train_pred_labels=pred_labels[self.data.train_mask.cpu()],
            train_metrics=train_metrics,
            val_true_labels=self.data.y[self.data.val_mask].cpu().numpy(),
            val_pred_probs=pred_probs[self.data.val_mask.cpu()],
            val_pred_labels=pred_labels[self.data.val_mask.cpu()],
            val_metrics=val_metrics,
            test_true_labels=self.data.y[self.data.test_mask].cpu().numpy(),
            test_pred_probs=pred_probs[self.data.test_mask.cpu()],
            test_pred_labels=pred_labels[self.data.test_mask.cpu()],
            test_metrics=test_metrics,
            all_pred_probs=pred_probs,
            all_pred_labels=pred_labels
        )

        print(f'[LM Multi-label] Train: {train_metrics}')
        print(f'[LM Multi-label] Val: {val_metrics}')
        print(f'[LM Multi-label] Test: {test_metrics}')

        return {
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'test_metrics': test_metrics
        }
