# lm_profile_utils.py
# Standalone module containing the profile_once utility for LMTrainer
# You can import this file in your training script:
# from lm_profile_utils import profile_once

import os
import time
from collections import defaultdict, OrderedDict
import torch


def bytes_to_mb(n):
    return float(n) / (1024 ** 2)


def sizeof_tensor(t: torch.Tensor):
    return t.numel() * t.element_size()


def params_count(module):
    return sum(p.numel() for p in module.parameters())


def params_size_bytes(module):
    return sum(p.numel() * p.element_size() for p in module.parameters())


def summarize_parameters_top_level(model):
    summary = OrderedDict()
    total_params = params_count(model)
    total_bytes = params_size_bytes(model)

    for name, child in model.named_children():
        p_cnt = params_count(child)
        p_bytes = params_size_bytes(child)
        summary[name] = {"params": p_cnt, "size_bytes": p_bytes}

    children_params = sum(v['params'] for v in summary.values())
    children_bytes = sum(v['size_bytes'] for v in summary.values())
    others_params = total_params - children_params
    others_bytes = total_bytes - children_bytes
    if others_params > 0:
        summary['_others'] = {'params': others_params, 'size_bytes': others_bytes}

    print("==== Parameter summary (top-level children) ====")
    print(f"Total params: {total_params:,}  |  Total size: {bytes_to_mb(total_bytes):.2f} MB")
    for name, v in summary.items():
        print(f"{name:20s}  params: {v['params']:,}  size: {bytes_to_mb(v['size_bytes']):8.2f} MB")

    return summary


class ActivationProfiler:
    """
    Activation profiler using forward hooks.
    """

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = torch.device(device if device is not None else 'cpu')
        self.module_to_name = {}
        for n, m in model.named_modules():
            self.module_to_name[m] = n if n != '' else 'root'
        self.handles = []
        self.stats = defaultdict(lambda: {'out_bytes': 0, 'out_tensors': 0, 'wise': []})
        self._installed = False

    def _hook(self, module, inp, out):
        name = self.module_to_name.get(module, str(module))

        def out_size(x):
            if isinstance(x, torch.Tensor):
                return sizeof_tensor(x)
            elif isinstance(x, (list, tuple)):
                return sum(out_size(i) for i in x)
            elif isinstance(x, dict):
                return sum(out_size(i) for i in x.values())
            else:
                return 0

        b = out_size(out)
        self.stats[name]['out_bytes'] += b
        self.stats[name]['out_tensors'] += 1

        if torch.cuda.is_available() and self.device.type == 'cuda':
            self.stats[name]['wise'].append(torch.cuda.memory_allocated(self.device))

    def install(self):
        if self._installed:
            return
        for m in self.model.modules():
            h = m.register_forward_hook(self._hook)
            self.handles.append(h)
        self._installed = True

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        self._installed = False

    def report(self, top_k=50):
        items = []
        for name, v in self.stats.items():
            out_bytes = v['out_bytes']
            peak_seen = max(v['wise']) if v['wise'] else 0
            items.append((name, out_bytes, peak_seen, v['out_tensors']))
        items.sort(key=lambda x: x[1], reverse=True)

        print("==== Activation estimate (per module) ====")
        for name, out_bytes, peak_seen, n_tensors in items[:top_k]:
            print(
                f"{name:40s}  act_size: {bytes_to_mb(out_bytes):8.2f} MB  | "
                f"peak_alloc_seen: {bytes_to_mb(peak_seen):8.2f} MB  | "
                f"out_tensors: {n_tensors}"
            )
        return items


def profile_once(model, tokenizer, n_labels,
                 batch_size=2, max_length=128,
                 do_backward=True, device=None):
    """
    Standalone profile function.
    model: your nn.Module
    tokenizer: tokenizer used for LM
    n_labels: multi-label output dimension
    """

    if device is None:
        device = f'cuda:0' if torch.cuda.is_available() else 'cpu'
    dev = torch.device(device)

    if tokenizer is None:
        print("[Profile] tokenizer is None — skip.")
        return

    # --- prepare fake batch ---
    texts = ["Profile run input"] * batch_size
    X = tokenizer(texts, padding=True, truncation=True, return_tensors='pt', max_length=max_length)
    labels = torch.zeros((batch_size, n_labels), dtype=torch.float32)
    sample_batch = {
        'input_ids': X['input_ids'],
        'attention_mask': X['attention_mask'],
        'labels': labels,
    }

    model.to(dev)
    batch_on_device = {
        k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
        for k, v in sample_batch.items()
    }

    # --- clear cuda stats ---
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    before = torch.cuda.memory_allocated(dev) if dev.type == 'cuda' else 0

    profiler = ActivationProfiler(model, device=dev)
    profiler.install()

    model.train()
    start = time.time()
    outputs = model(**batch_on_device)
    forward_time = time.time() - start

    loss = getattr(outputs, 'loss', None)
    if loss is None:
        logits = getattr(outputs, 'logits', None)
        if logits is not None:
            lbl = batch_on_device['labels']
            try:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, lbl)
            except Exception:
                loss = logits.abs().sum() * 0.0

    if do_backward and loss is not None:
        model.zero_grad(set_to_none=True)
        loss.backward()

    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    after = torch.cuda.memory_allocated(dev) if dev.type == 'cuda' else 0
    peak = torch.cuda.max_memory_allocated(dev) if dev.type == 'cuda' else 0

    act_stats = profiler.report()
    profiler.remove()
    param_summary = summarize_parameters_top_level(model)

    print("\n==== CUDA reported (MB) ====")
    print(f"before_allocated : {bytes_to_mb(before):8.2f} MB")
    print(f"after_allocated  : {bytes_to_mb(after):8.2f} MB")
    print(f"peak_allocated   : {bytes_to_mb(peak):8.2f} MB")
    print(f"forward_time(s)  : {forward_time:.3f}s")

    return {
        'param_summary': param_summary,
        'activation_stats': act_stats,
        'cuda_before': before,
        'cuda_after': after,
        'cuda_peak': peak,
        'forward_time': forward_time,
    }


# Convenience helper that your LMTrainer can call

def run_profile_if_needed(model, tokenizer, n_labels, device="cuda:0"):
    if os.environ.get("PROFILE_ON_START") == "1":
        print(">>> PROFILE_ON_START=1 detected: running one short forward+backward profile ...")
        try:
            res = profile_once(model, tokenizer, n_labels, batch_size=2, max_length=128,
                               do_backward=True, device=device)
            print(">>> Profile finished.")
            return res
        except Exception as e:
            print(">>> Profile failed:", e)
    return None
