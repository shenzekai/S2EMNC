import torch
import pandas as pd
import numpy as np
import torch
import random




def get_raw_text_arxiv_2023(device, use_text=False, seed=0):

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    # data path
    data=torch.load('dataset/arxiv_2025/no_isolated_arxiv2025.pt', map_location={'cuda:1': f'cuda:{device}'})
    mask=torch.load('dataset/arxiv/arxiv_data.pt', map_location={'cuda:1': f'cuda:{device}'})
    data.num_nodes = len(data.y)
    num_nodes = data.num_nodes

    train_id = mask["train"].cpu()
    val_id = mask["val"].cpu()
    test_id = mask["test"].cpu()
    data.train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    data.train_mask[train_id] = True
    data.val_mask[val_id] = True
    data.test_mask[test_id] = True

    if not use_text:
        return data, None

    df = pd.read_csv('dataset/arxiv_2025_orig/no_isolated_paper_info.csv')
    print(df.shape)
    text = []
    for ti, ab in zip(df['title'], df['abstract']):
        text.append(f'Title: {ti}\nAbstract: {ab}')
    print(len(text))
    return data, text
