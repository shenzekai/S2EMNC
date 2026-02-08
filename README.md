# S2EMNC
$S^2$EMNC is a research framework for multi-label node classification (MLNC) on text-attributed graphs (TAGs). Existing methods struggle to balance modal heterogeneity between structure and semantics, distinguish semantically similar labels, and cope with the dual imbalance of label frequency and label cardinality. $S^2$EMNC addresses these challenges with a dual-expert encoder to decouple modal features, a label-aware router to dynamically arbitrate expert knowledge, and dual-imbalance calibration to reduce prediction bias. Experiments on four real-world datasets show SOTA performance.

## Project Structure
Key modules and entry scripts in this repository:

- `GNNs/`: graph-structure models and components
- `LMs/`: text semantic encoders and components
- `data_utils/`: data loading and preprocessing utilities
- `loss.py`: loss functions and optimization logic
- `label_embedding.py`: label-embedding implementations
- `trainGNN.py` / `trainLM.py` / `trainEnsemble.py`: training entry points
- `utils.py` / `config.py`: shared utilities and configuration
