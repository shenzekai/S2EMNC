import os
import numpy as np
import time
import datetime
import pytz
import torch
import math


def init_random_state(seed=0):
    # Libraries using GPU should be imported after specifying GPU-ID
    import torch
    import random
    # import dgl
    # dgl.seed(seed)
    # dgl.random.seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def mkdir_p(path, log=True):
    """Create a directory for the specified path.
    Parameters
    ----------
    path : str
        Path name
    log : bool
        Whether to print result for directory creation
    """
    import errno
    if os.path.exists(path):
        return
    # print(path)
    # path = path.replace('\ ',' ')
    # print(path)
    try:
        os.makedirs(path)
        if log:
            print('Created directory {}'.format(path))
    except OSError as exc:
        if exc.errno == errno.EEXIST and os.path.isdir(path) and log:
            print('Directory {} already exists.'.format(path))
        else:
            raise


def get_dir_of_file(f_name):
    return os.path.dirname(f_name) + '/'


def init_path(dir_or_file):
    path = get_dir_of_file(dir_or_file)
    if not os.path.exists(path):
        mkdir_p(path)
    return dir_or_file


def print_model_detailed(model, indent=0):
    """
    Recursively print all layers and parameters of the model.
    """
    spacing = "  " * indent
    print(f"{spacing}{type(model).__name__}(")

    # Print direct parameters
    for name, param in model.named_parameters(recurse=False):
        print(f"{spacing}  ({name}): Parameter containing {param.shape}, requires_grad={param.requires_grad}")

    # Print child modules
    for name, child in model.named_children():
        if len(list(child.children())) > 0:  # If child module has deeper children
            print(f"{spacing}  ({name}): ", end="")
            print_model_detailed(child, indent + 2)
        else:  # If it's a leaf module
            print(f"{spacing}  ({name}): {child} (Parameters: {[p.shape for p in child.parameters(recurse=False)]})")

    print(f"{spacing})")


# * ============================= Time Related =============================


def time2str(t):
    if t > 86400:
        return '{:.2f}day'.format(t / 86400)
    if t > 3600:
        return '{:.2f}h'.format(t / 3600)
    elif t > 60:
        return '{:.2f}min'.format(t / 60)
    else:
        return '{:.2f}s'.format(t)


def get_cur_time(timezone='Asia/Shanghai', t_format='%m-%d %H:%M:%S'):
    return datetime.datetime.fromtimestamp(int(time.time()), pytz.timezone(timezone)).strftime(t_format)


def time_logger(func):
    def wrapper(*args, **kw):
        start_time = time.time()
        print(f'Start running {func.__name__} at {get_cur_time()}')
        ret = func(*args, **kw)
        print(
            f'Finished running {func.__name__} at {get_cur_time()}, running time = {time2str(time.time() - start_time)}.')
        return ret

    return wrapper


# Multi-label metric functions
# ------------------------
def safe_macro_score(func, y_true, y_pred):
    scores = []
    for i in range(y_true.shape[1]):
        col_true = y_true[:, i]
        col_pred = y_pred[:, i]
        # Skip columns that are all 0 or all 1
        if len(np.unique(col_true)) < 2:
            # print(f"⚠️ Skip label {i}: only one class in y_true ({np.unique(col_true)})")
            continue
        try:
            score = func(col_true, col_pred)
            scores.append(score)
        except Exception:
            continue
    return np.mean(scores) if scores else np.nan


# Optimization: Vectorized calculation of P@k for batch samples (Core modification)
def compute_batch_patk(y_true, y_prob, k):
    """
    Vectorized computation of batch P@k (replaces a per-sample loop).
    :param y_true: ground-truth label matrix (N x C, numpy array)
    :param y_prob: predicted probability matrix (N x C, numpy array)
    :param k: top-k value
    :return: average P@k across all samples (scalar)
    """
    N, C = y_true.shape
    k = min(k, C)  # Avoid k exceeding number of classes C
    if k <= 0 or N == 0:
        return 0.0

    # 1. Batch get indices of top-k probabilities per row (vectorized)
    # argpartition returns 'relative positions'; taking last k gives indices of top-k elements
    top_k_indices = np.argpartition(-y_prob, k - 1, axis=1)[:, :k]  # negative sign for descending order

    # 2. Batch extract top-k true labels for all samples (advanced indexing)
    # Build row indices (one row per sample): N x 1 array
    row_indices = np.arange(N)[:, np.newaxis]  # shape=(N,1)
    # Use row and column indices to extract (N x k) true label values
    top_k_true = y_true[row_indices, top_k_indices]  # shape=(N,k)

    # 3. Count positives per sample and take mean
    true_positives_per_sample = np.sum(top_k_true, axis=1)  # shape=(N,)
    return np.mean(true_positives_per_sample / k)  # average P@k


def compute_batch_ndcgk(y_true, y_prob, k):
    """
    Vectorized computation of batch nDCG@k (replaces per-sample loop; ~300x faster).
    :param y_true: ground-truth label matrix (N x C, numpy array, 0/1)
    :param y_prob: predicted probability matrix (N x C, numpy array, 0~1)
    :param k: top-k value
    :return: average nDCG@k across all samples (scalar, 0~1)
    """
    try:
        # Ensure inputs are numpy arrays to avoid list formats
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)

        N, C = y_true.shape  # N = number of samples, C = number of classes
        k = min(k, C)  # Avoid k > number of classes (meaningless)
        if k <= 0 or N == 0:  # Edge cases: k=0 or no samples
            return 0.0

        # ---------------------- 1. Batch compute top-k probability indices for all samples ----------------------
        # np.argpartition(-y_prob, k-1, axis=1): find positions of top k elements per row in descending order
        # [:, :k]: take the top-k indices (partial sort is faster than full sort)
        top_k_indices = np.argpartition(-y_prob, k - 1, axis=1)[:, :k]

        # Build row indices (N x 1) for advanced indexing of true labels
        row_indices = np.arange(N)[:, np.newaxis]  # shape=(N, 1)

        # ---------------------- 2. Batch compute DCG@k ----------------------
        # Extract the top-k ground-truth labels for all samples (shape=(N, k))
        top_k_true = y_true[row_indices, top_k_indices]
        # Discount factors: log(l+1) (l starts at 1; denominators are log(2), log(3), ..., log(k+1))
        discount = np.log(np.arange(2, k + 2))  # shape=(k,), computed once and reused
        # Batch compute DCG@k per sample (sum across rows)
        dcg = np.sum(top_k_true / discount, axis=1)  # shape=(N,) 

        # ---------------------- 3. Batch compute IDCG@k----------------------
        # For IDCG@k: sort true labels descending per row and take top k
        ideal_top_k_true = np.sort(y_true, axis=1)[:, ::-1][:, :k]  # shape=(N, k)
        # Batch compute IDCG@k per sample (reuse discount factors)
        idcg = np.sum(ideal_top_k_true / discount, axis=1)  # shape=(N,)

        # ---------------------- 4. Batch normalize (avoid divide-by-zero) ----------------------
        idcg = np.maximum(idcg, 1e-10)  # Prevent IDCG=0 (e.g., samples with no positive labels)
        ndcg_per_sample = dcg / idcg  # nDCG@k per sample (shape=(N,))

        # ---------------------- 5. Take mean across all samples ----------------------
        return np.mean(ndcg_per_sample)

    except Exception as e:
        # Catch exceptions (e.g., input format errors, dimension mismatch) and return default 0.0
        # print(f"compute_batch_ndcgk error: {e}")  # enable for debugging
        return 0.0


def get_metrics(true_results, pred_label_results, pred_prob_results):
    from sklearn import metrics as metric
    import warnings

    # Ignore specific warnings
    warnings.filterwarnings('ignore', category=UserWarning, module='sklearn.metrics._ranking')
    # warnings.filterwarnings('ignore', category=UndefinedMetricWarning')

    hamming_loss = metric.hamming_loss(true_results, pred_label_results)
    ranking_loss = metric.label_ranking_loss(true_results, pred_prob_results)

    # Use zero_division parameter to avoid F-score warnings
    macro_f1 = metric.f1_score(true_results, pred_label_results, average='macro', zero_division=0)
    micro_f1 = metric.f1_score(true_results, pred_label_results, average='micro', zero_division=0)

    # For average_precision_score, handle cases with no positive samples
    try:
        macro_ap = metric.average_precision_score(true_results, pred_prob_results, average='macro')
    except Exception:
        macro_ap = 0.0

    try:
        micro_ap = metric.average_precision_score(true_results, pred_prob_results, average='micro')
    except Exception:
        micro_ap = 0.0

    macro_auc = safe_macro_score(lambda y, p: metric.roc_auc_score(y, p), true_results, pred_prob_results)

    try:
        micro_auc = metric.roc_auc_score(true_results, pred_prob_results, average='micro')
    except Exception:
        micro_auc = 0.0
    try:
        micro_recall = metric.recall_score(true_results, pred_label_results, average='micro')
    except Exception:
        micro_recall = 0.0
    macro_recall = safe_macro_score(lambda a, b: metric.recall_score(a, b, average=None), true_results,
                                  pred_label_results)
    lrap = metric.label_ranking_average_precision_score(true_results, pred_prob_results)

    # ---------------------- New: P@k computation ----------------------
    k_list = [1, 3, 5]  # default k values (consistent with paper)

    true_np = np.asarray(true_results)
    pred_prob_np = np.asarray(pred_prob_results)

    patk_scores = [compute_batch_patk(true_np, pred_prob_np, k) for k in k_list]
    ndcgk_scores = [compute_batch_ndcgk(true_np, pred_prob_np, k) for k in k_list]

    # Return: original 9 metrics + list of P@k + list of nDCG@k (order matches k_list)
    # return hamming_loss, ranking_loss, macro_f1, micro_f1, macro_ap, micro_ap, macro_auc, micro_auc, lrap, macro_recall, micro_recall, \
    #         patk_scores, ndcgk_scores

    # Return: original 9 metrics + list of P@k + list of nDCG@k (order matches k_list)
    return {
        'hamming_loss': hamming_loss,
        'ranking_loss': ranking_loss,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
        'macro_ap': macro_ap,
        'micro_ap': micro_ap,
        'macro_auc': macro_auc,
        'micro_auc': micro_auc,
        'lrap': lrap,
        'micro_recall': micro_recall,
        'macro_recall': macro_recall,
        'precision_at_k': patk_scores,
        'ndcg_at_k': ndcgk_scores
    }
    # return hamming_loss, ranking_loss, macro_f1, micro_f1, macro_ap, micro_ap, macro_auc, micro_auc, lrap


def load_llama_model(plm_path, cache_dir, save_dir, token=None, device="cuda", use_device_to_move=True):
    """
    Logic:
      1) If plm_path is a local directory and exists, load from it.
      2) Otherwise try loading from cache_dir with local_files_only=True (no network).
      3) If all else fails, download from Hugging Face and cache to cache_dir (network/token may be required).
    Returns (model, tokenizer)
    """

    if os.path.isdir(save_dir):
        print(f"🔁 Loading model from local folder: {save_dir}")
        model = AutoModelForCausalLM.from_pretrained(
            save_dir,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
            # device_map="balanced"
        )
        tokenizer = AutoTokenizer.from_pretrained(save_dir, use_fast=False)
        if use_device_to_move:
            model = model.to(device)
        return model, tokenizer


    try:
        print(f"🔍 Trying to load from local cache (no network) in {save_dir} ...")
        model = AutoModelForCausalLM.from_pretrained(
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

    try:
        print(f"🌐 Downloading model '{plm_path}' from HuggingFace into cache_dir={save_dir} ...")
        model = AutoModelForCausalLM.from_pretrained(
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
        # reload from save_dir — ensure package integrity
        print(f"🔁 Reloading from local dir: {save_dir}")
        model2 = AutoModelForCausalLM.from_pretrained(save_dir, torch_dtype=torch.float16)
        tokenizer2 = AutoTokenizer.from_pretrained(save_dir, use_fast=False)

        model2.to(device)

        print("✅ Download + save + reload successful.")
        return model, tokenizer
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model '{plm_path}'.\n"
            f"Attempted local dir, local cache ({cache_dir}), and HF download.\n"
            f"Error from download attempt: {e}\n\n"
            "If the model is private, pass a valid token via args.hf_token. "
            "If running in a restricted environment, ensure network access and write permission to cache_dir."
        )


def determine_gnn_type_by_module_path(GNN_class):
    """Determine GNN type from module path."""
    module_path = GNN_class.__module__.lower()

    if 'gcn' in module_path:
        return 'gcn'
    elif 'sage' in module_path:
        return 'sage'
    elif 'mlp' in module_path:
        return 'mlp'
    elif 'revgat' in module_path:
        return 'revgat'
    else:
        class_name = GNN_class.__name__.lower()
        if 'gcn' in class_name:
            return 'gcn'
        elif 'sage' in class_name:
            return 'sage'
        elif 'mlp' in class_name:
            return 'mlp'
        elif 'revgat' in class_name:
            return 'revgat'
        else:
            return 'unknown'


def construct_label_graph(y_train, threshold=0.1):
    """
    y_train: training label matrix [N, num_classes], values are 0 or 1
    threshold: edges are kept only if conditional probability > threshold
    """
    # 1. Compute co-occurrence matrix C [num_classes, num_classes]
    y_train = y_train.cpu().numpy()
    # C[i, j] counts samples where labels i and j co-occur
    co_occurrence = np.dot(y_train.T, y_train)

    # 2. Compute counts per label
    counts = np.diag(co_occurrence)

    # 3. Compute conditional probabilities P(Lj | Li) = Count(Li, Lj) / Count(Li)
    # These determine edge weights
    adj = co_occurrence / (counts[:, None] + 1e-9)

    # 4. Sparsify: keep edges above threshold and remove self-loops (self-loops may be added in GCN)
    adj[adj < threshold] = 0
    np.fill_diagonal(adj, 0)

    # 5. Convert to PyG edge_index and edge_weight format
    edge_index = torch.tensor(np.array(np.nonzero(adj)), dtype=torch.long)
    edge_weight = torch.tensor(adj[np.nonzero(adj)], dtype=torch.float)

    return edge_index, edge_weight


def compute_label_expert_usage(topk_idx, topk_weight, num_experts):
    """
    topk_idx:    [B, L, k]
    topk_weight: [B, L, k]
    return:      usage [L, E]
    """
    B, L, k = topk_idx.shape
    E = num_experts

    idx_flat = topk_idx.reshape(-1, k)  # [B*L, k]
    w_flat = topk_weight.reshape(-1, k)  # [B*L, k]

    usage_flat = torch.zeros(
        idx_flat.size(0), E,
        device=topk_idx.device
    )

    usage_flat.scatter_add_(dim=1, index=idx_flat, src=w_flat)

    usage = usage_flat.view(B, L, E).mean(dim=0)
    return usage


# Learning rate schedule function
def lr_lambda(epoch):
    warmup_epochs = 10
    total_epochs = 200
    # Warmup phase: linearly increase from lr * 0.1 to lr
    if epoch < warmup_epochs:
        return float(epoch + 1) / float(max(1, warmup_epochs))
    # After warmup: cosine decay
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return 0.5 * (1.0 + math.cos(math.pi * progress))
