# $S^2$EMNC



$S^2$EMNC is a framework for multi-label node classification (MLNC) on text-attributed graphs (TAGs).

## 🗂️ Project Structure



Key modules and entry scripts in this repository:

- `S2EMNC`: our $S^2$EMNC framework implementation
- `GNNs/`: graph-structure models and components
- `LMs/`: text semantic encoders and components
- `data_utils/`: data loading and preprocessing utilities
- `dataset/`: multi-label node classification TAG datasets
- `loss.py`: loss functions and optimization logic (including Double-Imbalance Calibration LDIC)
- `trainGNN.py` / `trainLM.py` / `trainEnsemble.py`: training entry points
- `utils.py` / `config.py`: shared utilities and configuration

## 📦 Datasets



The four datasets used in this paper are constructed from publicly accessible raw data sources:

- `arxiv_2025`
- `delve`
- `yelp`
- `IMDB`

Here is the link in [Google Drive](https://drive.google.com/drive/folders/1d18o2_S-FlUiad1fS5WKrSMCZDW6dxwc?usp=drive_link)

### Expected folder layout

After downloading and extracting each dataset, place them under `dataset/`.

> Note: some datasets in this repo may currently use slightly different legacy folder names (e.g., `arxiv2025`). If needed, align folder names with your `config.py` settings.

## ⚡ Quick Start	

### 1. 💻 Fine-tune / run LM pipeline



Use the original text attributes to generate PLM embeddings:

```
WANDB_DISABLED=True TOKENIZERS_PARALLELISM=False CUDA_VISIBLE_DEVICES=0,1 python -m trainLM dataset {dataset_name}
```



### 2. 🧩 Train GNNs



Use different types of features:

```
# Our S²EMNC enriched features (main setting in this framework)
python -m trainEnsemble gnn.train.feature_type GL
```



If you need a baseline for comparison, run:

```
# Original shallow features baseline
python -m trainGNN gnn.train.feature_type ogb
```



Use different GNN models:

```
python -m trainEnsemble gnn.model.name MLP
python -m trainEnsemble gnn.model.name GCN
python -m trainEnsemble gnn.model.name SAGE
python -m trainEnsemble gnn.model.name RevGAT gnn.train.lr 0.002 gnn.train.dropout 0.75
```

