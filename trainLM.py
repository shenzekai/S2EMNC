import os

# Set CUDA allocation strategy to reduce fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
# Or try a smaller value
# os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:64'

# Set additional memory optimization environment variables
# os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
# os.environ['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '1'
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
from core.LMs.lm_trainer import LMTrainer
from core.config import cfg, update_cfg
import pandas as pd
import time

def run(cfg):
    seeds = [cfg.seed] if cfg.seed is not None else range(cfg.runs)
    print(cfg)
    # exit()
    all_acc = []
    # Aggregation structure: results[feature][metric] = {'train': [...], 'val': [...], 'test': [...]}
    results = {}
    # Ordered dict for metrics
    ordered_results = {}
    start = time.time()
    for seed in seeds:
        cfg.seed = seed
        trainer = LMTrainer(cfg)
        if cfg.test:
            print("is_test")
            acc = trainer.eval_and_save(is_test=True)
        else:
            trainer.train()
            acc = trainer.eval_and_save(is_test=False)
        all_acc.append(acc)
        # Accumulate into results
        for feature, res in acc.items():
            if feature not in results:
                results[feature] = {}
                ordered_results[feature] = {}  # initialize ordered result
            print(feature, res)
            # Common case: multi-label, res contains train_metrics/val_metrics/test_metrics (dicts)
            if isinstance(res, dict) and 'train_metrics' in res and 'val_metrics' in res and 'test_metrics' in res:
                train_m = res.get('train_metrics', {})
                val_m = res.get('val_metrics', {})
                test_m = res.get('test_metrics', {})

                # Iterate all metric keys (start from train_metrics and include new keys from val/test)
                all_keys = list(train_m.keys())  # collect keys starting from train

                # Add extra keys from val_m
                for k in val_m.keys():
                    if k not in all_keys:
                        all_keys.append(k)

                # Add extra keys from test_m
                for k in test_m.keys():
                    if k not in all_keys:
                        all_keys.append(k)

                for k in all_keys:
                    v_train = train_m.get(k)
                    v_val = val_m.get(k)
                    v_test = test_m.get(k)

                    # Initialize result structure (train/val/test)
                    results[feature].setdefault(k, {'train': [], 'val': [], 'test': []})
                    ordered_results[feature].setdefault(k, {'train': [], 'val': [], 'test': []})  # preserve ordering

                    # Process train data
                    if v_train is not None and isinstance(v_train, (int, float)):
                        results[feature][k]['train'].append(float(v_train))

                    # Process val data
                    if v_val is not None and isinstance(v_val, (int, float)):
                        results[feature][k]['val'].append(float(v_val))

                    # Process test data
                    if v_test is not None and isinstance(v_test, (int, float)):
                        results[feature][k]['test'].append(float(v_test))

            # Common single-label case: res contains train_acc/val_acc/test_acc
            elif isinstance(res, dict) and ('train_acc' in res or 'val_acc' in res or 'test_acc' in res):
                metric = 'acc'
                if metric not in ordered_results[feature]:
                    ordered_results[feature][metric] = {'train': [], 'val': [], 'test': []}
                results[feature].setdefault(metric, {'train': [], 'val': [], 'test': []})

                if 'train_acc' in res and isinstance(res['train_acc'], (int, float)):
                    results[feature][metric]['train'].append(float(res['train_acc']))
                if 'val_acc' in res and isinstance(res['val_acc'], (int, float)):
                    results[feature][metric]['val'].append(float(res['val_acc']))
                if 'test_acc' in res and isinstance(res['test_acc'], (int, float)):
                    results[feature][metric]['test'].append(float(res['test_acc']))

            # Sometimes res is a scalar (minimal case) — put it into val and test, train remains empty or duplicated
            elif isinstance(res, (int, float)):
                metric = 'acc'
                if metric not in ordered_results[feature]:
                    ordered_results[feature][metric] = {'train': [], 'val': [], 'test': []}
                results[feature].setdefault(metric, {'train': [], 'val': [], 'test': []})
                # Add the scalar to both val and test; keep train as an empty list
                results[feature][metric]['val'].append(float(res))
                results[feature][metric]['test'].append(float(res))

            # If res is a dict but contains keys like 'train_', 'val_', 'test_'
            elif isinstance(res, dict):
                # Preserve original key order
                for k in res.keys():  # preserve order
                    v = res[k]
                    if not isinstance(v, (int, float)):
                        continue
                    if k.startswith('train_'):
                        metric = k[len('train_'):]
                        if metric not in ordered_results[feature]:
                            ordered_results[feature][metric] = {'train': [], 'val': [], 'test': []}
                        results[feature].setdefault(metric, {'train': [], 'val': [], 'test': []})
                        results[feature][metric]['train'].append(float(v))
                    elif k.startswith('val_'):
                        metric = k[len('val_'):]
                        if metric not in ordered_results[feature]:
                            ordered_results[feature][metric] = {'train': [], 'val': [], 'test': []}
                        results[feature].setdefault(metric, {'train': [], 'val': [], 'test': []})
                        results[feature][metric]['val'].append(float(v))
                    elif k.startswith('test_'):
                        metric = k[len('test_'):]
                        if metric not in ordered_results[feature]:
                            ordered_results[feature][metric] = {'train': [], 'val': [], 'test': []}
                        results[feature].setdefault(metric, {'train': [], 'val': [], 'test': []})
                        results[feature][metric]['test'].append(float(v))
                    else:
                        # Numeric keys without prefix default to val (conservative)
                        metric = k
                        if metric not in ordered_results[feature]:
                            ordered_results[feature][metric] = {'train': [], 'val': [], 'test': []}
                        results[feature].setdefault(metric, {'train': [], 'val': [], 'test': []})
                        results[feature][metric]['val'].append(float(v))
            else:
                # Other complex cases: skip (could extend handling)
                continue
    end = time.time()

    # Helper to compute mean/std (population std)
    def mean_std(arr):
        if not arr:
            return 0.0, 0.0
        n = len(arr)
        mean = sum(arr) / n
        var = sum((x - mean) ** 2 for x in arr) / n
        std = var ** 0.5
        return mean, std

    # Print results: list Train, Val and Test mean ± std per feature -> metric
    print("\n=== Aggregated results across runs ===")
    for feature in ordered_results.keys():  # use ordered features
        print(f"\nFeature: [{feature}]")
        print(results[feature])
        # Print metrics in original order
        for metric in ordered_results[feature].keys():  # use ordered metrics
            train_list = results[feature][metric].get('train', [])
            val_list = results[feature][metric].get('val', [])
            test_list = results[feature][metric].get('test', [])

            train_mean, train_std = mean_std(train_list)
            val_mean, val_std = mean_std(val_list)
            test_mean, test_std = mean_std(test_list)

            # Normalize metric name (acc or original)
            metric_name = metric

            # Only show non-empty datasets
            result_str = f"  [{metric_name}]"
            if train_list:
                result_str += f" Train: {train_mean:.6f} ± {train_std:.6f}"
            if val_list:
                result_str += f", Val: {val_mean:.6f} ± {val_std:.6f}"
            if test_list:
                result_str += f", Test: {test_mean:.6f} ± {test_std:.6f}"

            print(result_str)

    avg_time = round((end - start) / max(1, len(list(seeds))), 2)
    print(f"\nRunning time per seed: {avg_time}s")

    return results  # return aggregated results

    # df = pd.json_normalize(all_acc, sep="_")


if __name__ == '__main__':
    cfg = update_cfg(cfg)
    run(cfg)
