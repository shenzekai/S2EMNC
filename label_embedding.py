from core.LMs.LM_utils import *
# nohup bash -c "WANDB_DISABLED=True TOKENIZERS_PARALLELISM=False CUDA_VISIBLE_DEVICES=0,1 python -u -m core.LMs.LabelEmbedding --is_test dataset delve" > 1_1215_llama3.2-38b_delve.log 2>&1 &
def run():
    for pooling in ["mean", "cls", "last", "last4_mean"]:
        encode_labels_offline(dataset='delve',label_path='../arXiv/dataset/arxiv_2025/arxiv_label.csv',
                              model_name='microsoft/deberta-base',save_dir='../deberta',pooling=pooling)
if __name__ == '__main__':
    run()