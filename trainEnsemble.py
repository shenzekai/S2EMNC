import os

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
from core.config import cfg, update_cfg
from core.GNNs.ensemble_trainer import EnsembleTrainer
import pandas as pd

import time

def run(cfg):
    seeds = [cfg.seed] if cfg.seed is not None else range(cfg.runs)
    print(cfg)
    # all_runs = []
    start = time.time()

    # Global aggregated results (for final return)
    results = {}
    # Ordered dict for metrics (for final printing)
    ordered_results = {}

    # Added: print interval configuration (default prints every 5 seeds)
    print_interval = getattr(cfg, 'print_interval', 5)
    # Temporary accumulated results (for interval printing)
    temp_results = {}
    # Temporary metric ordering (for interval printing)
    temp_ordered_results = {}
    # Counter
    count = 0

    # Helper: compute mean/std
    def mean_std(arr):
        if not arr:
            return 0.0, 0.0
        n = len(arr)
        mean = sum(arr) / n
        var = sum((x - mean) ** 2 for x in arr) / n
        std = var ** 0.5
        return mean, std

    # Helper: merge a single run's results into the target dict
    def merge_run_result(res, target_dict, target_ordered_dict):
        if isinstance(res, dict) and 'val_metrics' in res and 'test_metrics' in res:
            val_m = res.get('val_metrics', {})
            test_m = res.get('test_metrics', {})
            all_keys = list(val_m.keys())
            for k in test_m.keys():
                if k not in all_keys:
                    all_keys.append(k)
            for k in all_keys:
                v_val = val_m.get(k)
                v_test = test_m.get(k)
                target_dict.setdefault(k, {'val': [], 'test': []})
                target_ordered_dict.setdefault(k, {'val': [], 'test': []})
                if v_val is not None and isinstance(v_val, (int, float)):
                    target_dict[k]['val'].append(float(v_val))
                if v_test is not None and isinstance(v_test, (int, float)):
                    target_dict[k]['test'].append(float(v_test))
        elif isinstance(res, dict) and ('val_acc' in res or 'test_acc' in res):
            metric = 'acc'
            target_dict.setdefault(metric, {'val': [], 'test': []})
            target_ordered_dict.setdefault(metric, {'val': [], 'test': []})
            if 'val_acc' in res and isinstance(res['val_acc'], (int, float)):
                target_dict[metric]['val'].append(float(res['val_acc']))
            if 'test_acc' in res and isinstance(res['test_acc'], (int, float)):
                target_dict[metric]['test'].append(float(res['test_acc']))
        elif isinstance(res, (int, float)):
            metric = 'acc'
            target_dict.setdefault(metric, {'val': [], 'test': []})
            target_ordered_dict.setdefault(metric, {'val': [], 'test': []})
            target_dict[metric]['val'].append(float(res))
            target_dict[metric]['test'].append(float(res))
        elif isinstance(res, dict):
            for k in res.keys():
                v = res[k]
                if not isinstance(v, (int, float)):
                    continue
                if k.startswith('val_'):
                    metric = k[len('val_'):]
                    target_dict.setdefault(metric, {'val': [], 'test': []})
                    target_ordered_dict.setdefault(metric, {'val': [], 'test': []})
                    target_dict[metric]['val'].append(float(v))
                elif k.startswith('test_'):
                    metric = k[len('test_'):]
                    target_dict.setdefault(metric, {'val': [], 'test': []})
                    target_ordered_dict.setdefault(metric, {'val': [], 'test': []})
                    target_dict[metric]['test'].append(float(v))
                else:
                    metric = k
                    target_dict.setdefault(metric, {'val': [], 'test': []})
                    target_ordered_dict.setdefault(metric, {'val': [], 'test': []})
                    target_dict[metric]['val'].append(float(v))

    for seed in seeds:
        cfg.seed = seed
        ensembler = EnsembleTrainer(cfg)
        run_res = ensembler.train()

        # Accumulate to global results (for final return)
        for feature, res in run_res.items():
            if feature not in results:
                results[feature] = {}
                ordered_results[feature] = {}
            merge_run_result(res, results[feature], ordered_results[feature])

        # Accumulate to temporary results (for interval printing)
        for feature, res in run_res.items():
            if feature not in temp_results:
                temp_results[feature] = {}
                temp_ordered_results[feature] = {}
            merge_run_result(res, temp_results[feature], temp_ordered_results[feature])

        count += 1
        # When reaching print_interval seeds, print temporary results and reset
        if count % print_interval == 0:
            print(f"\n=== Aggregated results for last {print_interval} seeds (seed {seed}) ===")
            for feature in temp_results.keys():
                print(f"  Feature: {feature}")
                for metric in temp_ordered_results[feature].keys():
                    val_list = temp_results[feature][metric]['val']
                    test_list = temp_results[feature][metric]['test']
                    val_mean, val_std = mean_std(val_list)
                    test_mean, test_std = mean_std(test_list)
                    print(f"    [{metric}] Val: {val_mean:.6f} ± {val_std:.6f}, Test: {test_mean:.6f} ± {test_std:.6f}")
            # Reset temporary results
            temp_results = {}
            temp_ordered_results = {}
            count = 0  # reset counter

    # Handle remaining seeds fewer than print_interval
    if temp_results:
        print(f"\n=== Aggregated results for remaining {len(temp_results)} seeds ===")
        for feature in temp_results.keys():
            print(f"  Feature: {feature}")
            for metric in temp_ordered_results[feature].keys():
                val_list = temp_results[feature][metric]['val']
                test_list = temp_results[feature][metric]['test']
                val_mean, val_std = mean_std(val_list)
                test_mean, test_std = mean_std(test_list)
                print(f"    [{metric}] Val: {val_mean:.6f} ± {val_std:.6f}, Test: {test_mean:.6f} ± {test_std:.6f}")

    end = time.time()
    avg_time = (end - start) / max(1, len(list(seeds)))
    print(f"\nRunning time per seed: {avg_time}s")

    return results


if __name__ == '__main__':
    cfg = update_cfg(cfg)
    run(cfg)
