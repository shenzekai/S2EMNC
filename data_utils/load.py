import os
import json
import torch
import csv
import numpy as np
from data_utils.dataset import CustomDGLDataset


def load_data(device, dataset, use_dgl=False, use_text=False, seed=0):
    print('load_data:', dataset, 'use_text:', use_text, 'seed:', seed)
    if dataset == 'arxiv_2025':
        from data_utils.load_arxiv_2025 import get_raw_text_arxiv_2023 as get_raw_text
        # num_classes = 40
        num_classes = 38
    elif dataset == 'delve':
        from data_utils.load_delve import get_raw_text_delve as get_raw_text
        num_classes = 20
    elif dataset=='yelp':
        from data_utils.load_yelp import get_raw_text_yelp as get_raw_text
        num_classes = 100
    elif dataset=='IMDB':
        from data_utils.load_imdb import get_raw_text_data as get_raw_text
        num_classes = 25
    else:
        exit(f'Error: Dataset {dataset} not supported')

    # for training GNN
    if not use_text:
        data, _ = get_raw_text(device, use_text=False, seed=seed)
        if use_dgl:
            data = CustomDGLDataset(dataset, data)
        return data, num_classes

    # for finetuning LM
    data, text = get_raw_text(device, use_text=True, seed=seed)

    return data, num_classes, text
