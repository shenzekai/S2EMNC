# S2EMNC
$S^2$EMNC is a framework for multi-label node classification (MLNC) on text-attributed graphs (TAGs).

## Project Structure
Key modules and entry scripts in this repository:

* `S2EMNC`:  our $S^2$EMNC framework implementation

- `GNNs/`: graph-structure models and components
- `LMs/`: text semantic encoders and components
- `data_utils/`: data loading and preprocessing utilities
- `dataset`:  multi-label node classification TAG datasets
- `loss.py`: loss functions and optimization logic
- `trainGNN.py` / `trainLM.py` / `trainEnsemble.py`: training entry points
- `utils.py` / `config.py`: shared utilities and configuration
- `loss.py`：loss functions including our Double-Imbalance Calibration$L_{\text{DIC}}$

## Quick Start

### 1. Fine-tune / run LM pipeline

Use the original text attributes to generate PLM embeddings 

```
WANDB_DISABLED=True TOKENIZERS_PARALLELISM=False CUDA_VISIBLE_DEVICES=0,1 python -m trainLM dataset {dataset_name}
```

## 2. Training the GNNs

Use different GNN models

```
python -m trainEnsemble gnn.model.name MLP
python -m trainEnsemble gnn.model.name GCN
python -m trainEnsemble gnn.model.name SAGE
python -m trainEnsemble gnn.model.name RevGAT gnn.train.lr 0.002 gnn.train.dropout 0.75
```

Use different types of features

```
# Our enriched features
python -m trainEnsemble gnn.train.feature_type GL

# Original features (shallow embedding)
python -m trainGNN gnn.train.feature_type ogb
```

## Datasets

The four datasets used in this paper are constructed from publicly accessible raw data sources. 

The four datasets used in this paper are constructed from publicly accessible raw data sources. 
- `arxiv_2025`
- `delve`
- `yelp`
- `IMDB`

We provide [arxiv2025](./dataset/arxiv2025) in this repository for verification and reproducibility during anonymous review.