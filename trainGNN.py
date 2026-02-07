from core.GNNs.gnn_trainer import GNNTrainer
from core.GNNs.dgl_gnn_trainer import DGLGNNTrainer

import pandas as pd
import numpy as np
from core.config import cfg, update_cfg
import time


def run(cfg):
    seeds = [cfg.seed] if cfg.seed is not None else range(cfg.runs)
    print(cfg)
    if cfg.gnn.model.name == 'RevGAT':
        TRAINER = DGLGNNTrainer
        # if cfg.dataset == 'delve':
        #     print(MiniBatchDGLGNNTrainer)
        #     TRAINER = MiniBatchDGLGNNTrainer
        # else:
    else:
        TRAINER = GNNTrainer

    all_acc = []
    start = time.time()
    for seed in seeds:
        cfg.seed = seed
        trainer = TRAINER(cfg, cfg.gnn.train.feature_type, multi_label=True)
        trainer.train()
        _, acc = trainer.eval_and_save()
        all_acc.append(acc)
    end = time.time()

    # After the main loop
    if len(all_acc) > 1:
        df = pd.json_normalize(all_acc, sep="_")

        # Keep only numeric columns (exclude object/list columns, e.g., precision_at_k if it's a list)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        print(f"[{cfg.gnn.model.name} + {cfg.gnn.train.feature_type}] Results over {len(seeds)} seeds:")
        for col in sorted(numeric_cols):
            mean_val = df[col].mean()
            std_val = df[col].std()
            print(f"  {col}: {mean_val:.4f} ± {std_val:.4f}")
    else:
        # Single seed: print result directly
        res = all_acc[0]
        print("Single run results:", res)
    print(f"Running time: {(end-start)/len(seeds):.2f}s")


if __name__ == '__main__':
    cfg = update_cfg(cfg)
    run(cfg)
