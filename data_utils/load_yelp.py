import torch
import pandas as pd
import numpy as np
import random
from torch_geometric.data import HeteroData
import os

def get_raw_text_yelp(
    device,
    use_text=False,
    seed=0,
    hetero_graph_path='dataset/yelp/bipartite_graph.pt',
    metadata_path='dataset/yelp/node_metadata.csv',
    review_path='dataset/yelp/review.csv'
):
    
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    data: HeteroData = torch.load(
        hetero_graph_path,
        map_location='cpu'
    )
    mask_path = 'dataset/yelp/yelp_data_mask.pt'
    mask = None
    if os.path.exists(mask_path):
        mask = torch.load(mask_path, map_location='cpu')
    # number of business nodes
    num_business = data['business'].x.size(0)

    train_mask = torch.zeros(num_business, dtype=torch.bool)
    val_mask = torch.zeros(num_business, dtype=torch.bool)
    test_mask = torch.zeros(num_business, dtype=torch.bool)

    if mask is not None:
        train_id = mask["train"].cpu()
        val_id = mask["val"].cpu()
        test_id = mask["test"].cpu()

        train_mask[train_id] = True
        val_mask[val_id] = True
        test_mask[test_id] = True
    else:
        # Fallback: 6/2/2 split
        perm = torch.randperm(num_business)
        train_end = int(0.6 * num_business)
        val_end = train_end + int(0.2 * num_business)
        train_id = perm[:train_end]
        val_id = perm[train_end:val_end]
        test_id = perm[val_end:]

        train_mask[train_id] = True
        val_mask[val_id] = True
        test_mask[test_id] = True

        os.makedirs(os.path.dirname(mask_path), exist_ok=True)
        torch.save(
            {"train": train_id.cpu(), "val": val_id.cpu(), "test": test_id.cpu()},
            mask_path,
        )

    data['business'].train_mask = train_mask
    data['business'].val_mask = val_mask
    data['business'].test_mask = test_mask

    # Return directly without using text
    if not use_text:
        return data, None

    # load node_metadata.csv
    meta_df = pd.read_csv(metadata_path)

    # Only retain business nodes
    business_meta = meta_df[meta_df['node_type'] == 'business']

    # global_node_id -> business node index
    global2business = dict(
        zip(business_meta['global_node_id'], business_meta['node_id'])
    )

    # raw business id -> business node index
    raw2business = dict(
        zip(business_meta['raw_id'], business_meta['node_id'])
    )

    # Read review.csv and aggregate the text
    review_df = pd.read_csv(review_path)

    business_texts = [[] for _ in range(num_business)]

    for _, row in review_df.iterrows():
        raw_business_id = row['business_id']
        review_text = row['text']

        if raw_business_id not in raw2business:
            continue

        b_idx = raw2business[raw_business_id]
        business_texts[b_idx].append(review_text)


    final_text = []
    for texts in business_texts:
        if len(texts) == 0:
            final_text.append("")
        else:
            final_text.append(
                " ".join(texts[:20])
            )

    return data, final_text
