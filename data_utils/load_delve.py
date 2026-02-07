import pandas as pd
import numpy as np
import torch
import random
from torch_geometric.data import Data
from sklearn.preprocessing import Normalizer
from scipy.sparse import load_npz

def get_labeled_idx(g):
    labeled_data = (g.ndata['label'].sum(dim=-1) >= 1)
    labeled_idx = torch.nonzero(labeled_data).squeeze(-1)
    return labeled_idx

def get_raw_text_delve(device, use_text=False, seed=0):

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    label_data = load_npz('dataset/delve/label.npz').astype(np.int32).toarray()
    feat_data = load_npz('dataset/delve/lsi_ngram.npz').toarray()
    feat_data = Normalizer().fit_transform(feat_data)
    delve_edge = pd.read_csv('dataset/delve/delve_multi2.edgelist', delimiter='\t', header=None, names=['src', 'dst'])
    mask=torch.load('dataset/delve/delve_data.pt', map_location='cpu')
    # PyG requires the edge_index shape to be [2, E].
    edge_index = torch.tensor(
        [delve_edge['src'].to_numpy(),
         delve_edge['dst'].to_numpy()],
        dtype=torch.long
    )
    print("edge_index", edge_index)
    # Building PyG Data
    data = Data(
        x=torch.tensor(feat_data, dtype=torch.float32),
            y=torch.tensor(label_data, dtype=torch.float32),  # Multi-label can retain two-dimensional
        edge_index=edge_index,
    )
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

    if not use_text:
        return data, None

    # Reorder the text to match the order of the graph nodes.
    df = pd.read_csv('dataset/delve/delve_consistent.csv').fillna('')

    text = []
    for idx, row in df.iterrows():
        # Ensure that the paperID is within the effective range.
        text.append(f'Title: {row["title"]}\nKeywords: {row["keywords1"]}\nAbstract: {row["abstract"]}')
    print(len(text))
    return data, text
