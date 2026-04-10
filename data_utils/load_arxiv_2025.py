import torch
import pandas as pd
import numpy as np
import torch
import random
import os




def get_raw_text_arxiv_2025(device, use_text=False, seed=0):

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    # data path
    data=torch.load('../dataset/arxiv2025/arxiv2025_graph.pt', map_location='cpu')
    mask_path = '../dataset/arxiv2025/arxiv_data.pt'
    mask = None
    if os.path.exists(mask_path):
        mask = torch.load(mask_path,  map_location='cpu')
    data.num_nodes = len(data.y)
    num_nodes = data.num_nodes

    data.train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    if mask is not None:
        train_id = mask["train"].cpu()
        val_id = mask["val"].cpu()
        test_id = mask["test"].cpu()
        data.train_mask[train_id] = True
        data.val_mask[val_id] = True
        data.test_mask[test_id] = True
    else:
        # Fallback: 6/2/2 split
        perm = torch.randperm(num_nodes)
        train_end = int(0.6 * num_nodes)
        val_end = train_end + int(0.2 * num_nodes)
        train_id = perm[:train_end]
        val_id = perm[train_end:val_end]
        test_id = perm[val_end:]
        data.train_mask[train_id] = True
        data.val_mask[val_id] = True
        data.test_mask[test_id] = True

        os.makedirs(os.path.dirname(mask_path), exist_ok=True)
        torch.save(
            {"train": train_id.cpu(), "val": val_id.cpu(), "test": test_id.cpu()},
            mask_path,
        )

    if not use_text:
        return data, None

    df = pd.read_csv('../dataset/arxiv2025/arxiv2025_text.csv')
    print(df.shape)
    text = []
    for ti, ab in zip(df['title'], df['abstract']):
        text.append(f'Title: {ti}\nAbstract: {ab}')
    print(len(text))
    return data, text
