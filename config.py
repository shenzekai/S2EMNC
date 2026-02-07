import os
import argparse
from yacs.config import CfgNode as CN


def set_cfg(cfg):

    # ------------------------------------------------------------------------ #
    # Basic options
    # ------------------------------------------------------------------------ #
    # Dataset name
    cfg.dataset = 'cora'
    # Cuda device number, used for machine with multiple gpus
    cfg.device = 0
    cfg.hf_token='your_token'
    # Whether fix the running seed to remove randomness
    cfg.seed = None
    cfg.test = False
    cfg.autodl = False
    cfg.contrastive = False
    cfg.pretrain=False
    cfg.finetune=False
    cfg.use_label_embed=True
    # cfg.adaptive = False # adaptive fusion
    cfg.gate=None # 'evidence' or 'adaptive' 'None'
    # Number of runs with random init
    cfg.runs = 2
    cfg.gnn = CN()
    cfg.lm = CN()
    cfg.loss= CN()
    # ------------------------------------------------------------------------ #
    # GNN Model options
    # ------------------------------------------------------------------------ #
    cfg.gnn.model = CN()
    # GNN model name
    cfg.gnn.model.name = 'GCN'
    # Number of gnn layers
    cfg.gnn.model.num_layers = 4
    # Hidden size of the model
    cfg.gnn.model.hidden_dim = 128

    # ------------------------------------------------------------------------ #
    # GNN Training options
    # ------------------------------------------------------------------------ #
    cfg.gnn.train = CN()
    # The weight decay to apply (if not zero) to all layers except all bias and LayerNorm weights
    cfg.gnn.train.weight_decay = 0.0
    # Maximal number of epochs
    cfg.gnn.train.epochs = 200
    # Node feature type, options: ogb, TA, P, E
    # cfg.gnn.train.feature_type = 'TA_P_E'
    # cfg.gnn.train.feature_type = 'TA_E'
    cfg.gnn.train.feature_type = 'GLFM'
    # Number of epochs with no improvement after which training will be stopped
    cfg.gnn.train.early_stop = 50
    # Base learning rate
    cfg.gnn.train.lr = 0.005
    # L2 regularization, weight decay
    cfg.gnn.train.wd = 0.0
    # Dropout rate
    cfg.gnn.train.dropout = 0.0
    cfg.gnn.train.warmup_epochs=10
    cfg.loss.gemma_loss_weight = 1.0
    cfg.loss.alpha = 1.0
    cfg.loss.beta = 0.1
    cfg.loss.gemma = 0.01
    # ------------------------------------------------------------------------ #
    # LM Model options
    # ------------------------------------------------------------------------ #
    cfg.lm.model = CN()
    # LM model name
    cfg.lm.model.name = 'microsoft/deberta-base' #  'microsoft/deberta-base' /meta-llama/llama-3.1-8B  /meta-llama/llama-3.2-3B
    cfg.lm.model.feat_shrink = ""
    cfg.lm.model.plm_path = "microsoft/deberta-base" # meta-llama/Llama-3.1-8B  meta-llama/Llama-3.2-3B 'microsoft/deberta-base
    cfg.lm.model.save_dir = "../deberta/"  # Llama-3.1-8B/ deberta /Llama-3.2-3B/

    # ------------------------------------------------------------------------ #
    # LM Training options
    # ------------------------------------------------------------------------ #
    cfg.lm.train = CN()
    # Training mode: "finetune" or "linear_probe" or "wo_ft"
    cfg.lm.train.mode="wo_ft"  # "finetune" or "linear_probe"
    #  Number of samples computed once per batch per device
    cfg.lm.train.batch_size = 1
    # Number of training steps for which the gradients should be accumulated
    cfg.lm.train.grad_acc_steps = 1
    # Base learning rate
    cfg.lm.train.lr = 2e-5
    # Maximal number of epochs
    cfg.lm.train.epochs = 4
    # The number of warmup steps
    cfg.lm.train.warmup_epochs = 0.6
    # Number of update steps between two evaluations
    cfg.lm.train.eval_patience = 50000
    # The weight decay to apply (if not zero) to all layers except all bias and LayerNorm weights
    cfg.lm.train.weight_decay = 0.0
    # The dropout probability for all fully connected layers in the embeddings, encoder, and pooler
    cfg.lm.train.dropout = 0.3
    # The dropout ratio for the attention probabilities
    cfg.lm.train.att_dropout = 0.1
    # The dropout ratio for the classifier
    cfg.lm.train.cla_dropout = 0.4
    # Whether or not to use the gpt responses (i.e., explanation and prediction) as text input
    # If not, use the original text attributes (i.e., title and abstract)
    cfg.lm.train.use_gpt = False
    return cfg


# Principle means that if an option is defined in a YACS config object,
# then your program should set that configuration option using cfg.merge_from_list(opts) and not by defining,
# for example, --train-scales as a command line argument that is then used to set cfg.TRAIN.SCALES.


def update_cfg(cfg, args_str=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default="",
                        metavar="FILE", help="Path to config file")
    # opts arg needs to match set_cfg
    parser.add_argument("opts", default=[], nargs=argparse.REMAINDER,
                        help="Modify config options using the command-line")
    parser.add_argument("test", action="store_true", help="whether in test mode")
    parser.add_argument("autodl", action="store_true",help="whether to use auto dl")
    args = parser.parse_args(args_str)

    if isinstance(args_str, str):
        # parse from a string
        args = parser.parse_args(args_str.split())
    else:
        # parse from command line
        args = parser.parse_args()
    # Clone the original cfg
    cfg = cfg.clone()

    # Update from config file
    if os.path.isfile(args.config):
        cfg.merge_from_file(args.config)

    # Update from command line
    cfg.merge_from_list(args.opts)
    # 🔥 manually add argparse flag to cfg
    # cfg.test = args.test
    return cfg


"""
    Global variable
"""
cfg = set_cfg(CN())
