from time import time
import numpy as np
import torch

from core.GNNs.gnn_utils import EarlyStopping
from core.data_utils.load import load_data, load_gpt_preds, load_label_embeddings
from core.loss import ASLWithCardinalityAdaptive
from core.utils import get_metrics, time_logger, construct_label_graph, compute_label_expert_usage, lr_lambda
import torch_geometric.transforms as T
from torch_geometric.data import HeteroData


# from core.MemoryAnalyze import profile_model
LOG_FREQ = 10


class GNNTrainer():

    def __init__(self, cfg, feature_type, multi_label):
        self.seed = cfg.seed
        self.device = cfg.device
        self.dataset_name = cfg.dataset
        self.gnn_model_name = cfg.gnn.model.name
        self.lm_model_name = cfg.lm.model.name
        self.hidden_dim = cfg.gnn.model.hidden_dim
        self.num_layers = cfg.gnn.model.num_layers
        self.dropout = cfg.gnn.train.dropout
        self.lr = cfg.gnn.train.lr
        self.feature_type = feature_type
        self.epochs = cfg.gnn.train.epochs
        self.multi_label = multi_label  
        self.loss_weight = cfg.loss.gemma_loss_weight
        self.contrastive = cfg.contrastive
        self.finetune = cfg.finetune
        self.gate = cfg.gate  # default, scalar, vector
        # ! Load data 
        print('='*50)
        print('gnn_trainer.py: Loading data...')
        print('='*50)
        data, num_classes = load_data(
            self.device, self.dataset_name, use_dgl=False, use_text=False, seed=self.seed)
        self.num_classes = num_classes
        if isinstance(data, HeteroData):
            if self.gnn_model_name == "MLP":
                print(f"Adapting HeteroData '{self.dataset_name}' for GNNTrainer...")
                self.features = data['business'].x
                self.data = data.to(self.device)
                data.y = data['business'].y
                data.x = data['business'].x if 'x' in data['business'] else None
                

                data.train_mask = data['business'].train_mask
                data.val_mask = data['business'].val_mask
                data.test_mask = data['business'].test_mask
                
 
                data.edge_index = torch.empty((2, 0), dtype=torch.long)

                self.num_nodes = data.y.shape[0]
            else:
                print("Detected HeteroData. Processing for GNN models...")
                data = T.ToUndirected()(data)
                
                num_user = data['user'].x.size(0)
                num_business = data['business'].x.size(0)
                total_nodes = num_user + num_business
                
                homo_data = data.to_homogeneous()
                

                def align_mask(short_mask):
                    full_mask = torch.zeros(total_nodes, dtype=torch.bool)
                    full_mask[num_user : num_user + num_business] = short_mask
                    return full_mask


                homo_data.y_full = torch.zeros((total_nodes, self.num_classes)) 
                homo_data.y_full[num_user:] = data['business'].y
                
                self.data = homo_data.to(self.device)
                self.data.train_mask = align_mask(data['business'].train_mask).to(self.device)
                self.data.val_mask = align_mask(data['business'].val_mask).to(self.device)
                self.data.test_mask = align_mask(data['business'].test_mask).to(self.device)
                self.data.y = homo_data.y_full.to(self.device) 

                self.features = homo_data.x.to(self.device)
                data = homo_data
                self.num_nodes = total_nodes
        else:
            self.num_nodes = data.y.shape[0]
        alpha_is_set = (
                hasattr(cfg, "loss")
                and hasattr(cfg.loss, "alpha")
                and (cfg.loss.alpha is not None)
        )
        self.alpha = cfg.loss.alpha
        self.card_alpha=0.1
        if self.seed == 0:
            self.alpha = 1.0
        elif self.seed == 1:
            self.alpha = 2.0
        elif self.seed == 2:
            self.alpha = 4.0
        elif self.seed == 3:
            self.alpha = 7.0
        print('='*50)
        print(f'alpha: {self.alpha}')
        print('='*50)
        # if self.seed == 0:
        #     self.card_alpha = 0.0
        # elif self.seed == 1:
        #     self.card_alpha = 0.1
        # elif self.seed == 2:
        #     self.card_alpha = 0.3
        # elif self.seed == 3:
        #     self.card_alpha = 0.5
        # elif self.seed == 4:
        #     self.card_alpha = 0.7
        # elif self.seed == 4:
        #     self.card_alpha = 0.7
        # else:
        #     self.alpha = 0.9
        # print('='*50)
        # print(f'card_alpha: {self.card_alpha}')
        # print('='*50)
        self.beta = cfg.loss.beta
        self.gemma = cfg.loss.gemma
        self.autodl = cfg.autodl
        if not multi_label:
            data.y = data.y.squeeze()

        # ! Init gnn feature
        topk = 3 if self.dataset_name == 'pubmed' else 5
        if self.feature_type == 'ogb':
            print("Loading OGB features...")
            features = data.x
        elif self.feature_type == 'TA':
            print("Loading pretrained LM features (title and abstract) ...")
            if cfg.autodl:
                LM_emb_path = f"prt_lm/{self.dataset_name}/{self.lm_model_name}-seed{self.seed}.emb"
            else:
                LM_emb_path = f"./prt_lm/{self.dataset_name}/{self.lm_model_name}-seed{self.seed}.emb"
            print(f"LM_emb_path: {LM_emb_path}")
            features = torch.from_numpy(np.array(
                np.memmap(LM_emb_path, mode='r',
                          dtype=np.float16,
                          shape=(self.num_nodes, 768)))
            ).to(torch.float32)
        elif self.feature_type == 'E':
            print("Loading pretrained LM features (explanations) ...")
            # LM_emb_path = f"prt_lm/{self.dataset_name}2/{self.lm_model_name}-seed{self.seed}.emb"
            if cfg.autodl:
                LM_emb_path = f"Embedding/{self.dataset_name}/{self.lm_model_name}-seed{self.seed}.emb"
            else:
                LM_emb_path = f"./prt_lm/{self.dataset_name}/{self.lm_model_name}-seed{self.seed}.emb"
            print(f"LM_emb_path: {LM_emb_path}")
            features = torch.from_numpy(np.array(
                np.memmap(LM_emb_path, mode='r',
                          dtype=np.float16,
                          shape=(self.num_nodes, 768)))
            ).to(torch.float32)
        elif self.feature_type == 'P':
            print("Loading top-k prediction features ...")
            features = load_gpt_preds(self.dataset_name, topk)
        elif self.feature_type == 'GLM' or self.feature_type == 'GLFM':
            features = data.x
            print("Loading pretrained LM features (title and abstract) ...")
            if cfg.autodl:
                LM_emb_path = f"prt_lm/{self.dataset_name}/{self.lm_model_name}-seed{3}.emb"
            else:
                LM_emb_path = f"./prt_lm/{self.dataset_name}/{self.lm_model_name}-seed{3}.emb"
            print(f"LM_emb_path: {LM_emb_path}")
            self.LM_features = torch.from_numpy(np.array(
                np.memmap(LM_emb_path, mode='r',
                          dtype=np.float16,
                          shape=(self.num_nodes, 768)))
            ).to(torch.float32)
        else:
            print(
                f'Feature type {self.feature_type} not supported. Loading OGB features...')
            self.feature_type = 'ogb'
            features = data.x

        self.features = features.to(self.device)
        self.data = data.to(self.device)
        # print(f"Feature shape: {self.features.shape}")
        # print(f"Number of classes: {self.num_classes}")
        from datetime import datetime
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        if cfg.autodl:
            self.ckpt = f"output/{self.dataset_name}/{self.seed}_{self.gnn_model_name}_{feature_type}_{now}.pt"
        else:
            self.ckpt = f"output/{self.dataset_name}/{now}/{self.gnn_model_name}_{feature_type}_{self.seed}.pt"
        # ! Trainer init
        use_pred = self.feature_type == 'P'

        if self.gnn_model_name == "GCN":
            from core.GNNs.GCN.model import GCN as GNN
        elif self.gnn_model_name == "SAGE":
            from core.GNNs.SAGE.model import SAGE as GNN
        elif self.gnn_model_name == "MLP":
            from core.GNNs.MLP.model import MLP as GNN
        else:
            print(f"Model {self.gnn_model_name} is not supported! Loading MLP ...")
            from core.GNNs.MLP.model import MLP as GNN

        if self.feature_type == 'GLM':
            self.LM_features = self.LM_features.to(self.device)
        elif self.feature_type == 'GLFM':
            # from core.GNNs.GLMOE.GLMOE import LG_DS_MoE as GLMOE
            from core.GNNs.GLMOE.Label2MoE import LabelAwareMoE, TAGMultiLabelLoss
            self.LM_features = self.LM_features.to(self.device)
            # self.label_features =load_label_embeddings(self.dataset_name,cfg, self.seed, key="embs").to(self.device)
            # self.label_edge_index, self.label_edge_weight = construct_label_graph(
            #     y_train=self.data.y[self.data.train_mask])
            # self.label_edge_index = self.label_edge_index.to(self.device)
            # self.label_edge_weight = self.label_edge_weight.to(self.device)
            # print(self.label_features.device,self.label_edge_weight.device)
            self.model = LabelAwareMoE(GNN, input_dim=self.features.shape[1], llm_dim=self.LM_features.shape[1],
                                       hidden_dim=self.hidden_dim, proj_dim=self.hidden_dim,
                                       out_channels=self.num_classes,
                                       num_layers=self.num_layers, bottleneck_dim=self.hidden_dim, dropout=self.dropout,
                                       num_experts=4, k=2).to(self.device)

        else:
            self.model = GNN(in_channels=self.hidden_dim * topk if use_pred else self.features.shape[1],
                             hidden_channels=self.hidden_dim,
                             out_channels=self.num_classes,
                             num_layers=self.num_layers,
                             dropout=self.dropout,
                             use_pred=use_pred).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=0.0)
        # self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        # self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)
        trainable_params = sum(p.numel()
                               for p in self.model.parameters() if p.requires_grad)
        if self.seed == 0:
            print(self.model)
        print(f"\nNumber of parameters: {trainable_params}")

        self.stopper = EarlyStopping(
            patience=cfg.gnn.train.early_stop, path=self.ckpt) if cfg.gnn.train.early_stop > 0 else None
        # self.loss_func = torch.nn.CrossEntropyLoss()
        from core.GNNs.gnn_utils import Evaluator
        self._evaluator = Evaluator(name=self.dataset_name)
        self.evaluator = lambda pred, labels: self._evaluator.eval(
            {"y_pred": pred.argmax(dim=-1, keepdim=True),
             "y_true": labels.view(-1, 1)}
        )["acc"]
        print("multi_label:", multi_label)
        if multi_label:
            self.evaluator = self._multi_label_evaluator
            if alpha_is_set:
                #self.loss_func = ASLWithCardinalityAdaptive(gamma_neg=self.alpha,cardinality_alpha=self.card_alpha,adaptive_max_mode='batch_percentile')
                self.loss_func = ASLWithCardinalityAdaptive(gamma_neg=self.alpha, adaptive_max_mode='batch_percentile')
                # print("Loss function", self.loss_func)
            else:
                self.loss_func = torch.nn.BCEWithLogitsLoss(reduction='mean')
            print("Loss function", self.loss_func)
        else:
            self.evaluator = lambda pred, labels: self._evaluator.eval(
                {"y_pred": pred.argmax(dim=-1, keepdim=True),
                 "y_true": labels.view(-1, 1)}
            )["acc"]
            self.loss_func = torch.nn.CrossEntropyLoss(
                label_smoothing=0.3, reduction='mean')
            if multi_label:
                self.evaluator = self._multi_label_evaluator
            else:
                self.evaluator = lambda pred, labels: self._evaluator.eval(
                    {"y_pred": pred.argmax(dim=-1, keepdim=True),
                     "y_true": labels.view(-1, 1)}
                )["acc"]

    @staticmethod
    def _multi_label_evaluator(pred, labels):
        pred_probs = torch.sigmoid(pred).detach().cpu().numpy()
        pred_labels = (pred_probs > 0.5).astype(int)
        true_labels = labels.cpu().numpy()

        # hamming_loss, ranking_loss, macro_f1, micro_f1, macro_ap, micro_ap, macro_auc, micro_auc, lrap = get_metrics(
        #     true_labels, pred_labels, pred_probs
        # )

        # hamming_loss, ranking_loss, macro_f1, micro_f1, macro_ap, micro_ap, macro_auc, micro_auc, lrap, patk_scores, ndcgk_scores = get_metrics(
        #     true_labels, pred_labels, pred_probs
        # )
        results = get_metrics(true_labels, pred_labels, pred_probs)
        micro_f1 = results['micro_f1']
        return micro_f1

    def _forward(self, x, edge_index, epoch=None):
        if self.feature_type == 'GLM':
            result = self.model(x, edge_index, LM_feature=self.LM_features, epoch=epoch)
            return result
        elif self.feature_type == 'GLFM':
            data = {'feature': self.LM_features, 'graph': edge_index,
                    'LM_feature': self.LM_features}
            result = self.model(data)
            return result
        else:
            logits = self.model(x, edge_index)
            return logits

    def _train(self, epoch):
        # ! Shared
        self.model.train()
        self.optimizer.zero_grad()
        # ! Specific
        if self.feature_type == 'GLM':
            result = self._forward(self.features, self.data.edge_index, epoch=epoch)
            logits = result[0]
        elif self.feature_type == 'GLFM':
            result = self._forward(self.features, self.data.edge_index)
            logits = result[0]
            expert_outputs = result[1]
            routing_weights = result[2]
        else:
            logits = self._forward(self.features, self.data.edge_index)
            # Some models return (logits, aux). Ensure logits is a Tensor
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
        # loss = self.loss_func(
        #     logits[self.data.train_mask], self.data.y[self.data.train_mask])
        if self.multi_label:
            if self.feature_type == 'GLM':
                loss = self.loss_func(
                    logits[self.data.train_mask],
                    self.data.y[self.data.train_mask].float()
                )
            elif self.feature_type == 'GLFM':
                loss = self.loss_func(
                    logits[self.data.train_mask],
                    self.data.y[self.data.train_mask].float())
            else:
                loss = self.loss_func(
                    logits[self.data.train_mask],
                    self.data.y[self.data.train_mask].float()
                )
        else:
            loss = self.loss_func(
                logits[self.data.train_mask],
                self.data.y[self.data.train_mask]
            )
        train_acc = self.evaluator(
            logits[self.data.train_mask], self.data.y[self.data.train_mask])
        loss.backward()
        self.optimizer.step()
        # self.scheduler.step()
        # if self.feature_type == 'GLM':
        #     return loss.item(), train_acc
        # elif self.feature_type == 'GLFM':
        #     return loss.item(), train_acc
        return loss.item(), train_acc

    @torch.no_grad()
    def _evaluate(self, save=False):
        self.model.eval()
        if self.feature_type == 'GLM':
            result = self._forward(self.features, self.data.edge_index)
            logits = result[0]
        elif self.feature_type == 'GLFM':
            result = self._forward(self.features, self.data.edge_index)
            logits = result[0]
            # expert_outputs= result[1]
            routing_weights = result[2]
        else:
            logits = self._forward(self.features, self.data.edge_index)  # N,F
            # Some models (e.g., GCN) return (logits, hidden); unpack if needed
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
        val_acc = self.evaluator(logits[self.data.val_mask], self.data.y[self.data.val_mask])
        test_acc = self.evaluator(logits[self.data.test_mask], self.data.y[self.data.test_mask])
        if self.feature_type == 'GLFM' and save:
            torch.save(routing_weights, self.ckpt.replace('.pt', '_label_weights.pt'))
        return val_acc, test_acc, logits

    @time_logger
    def train(self):
        # ! Training
        for epoch in range(self.epochs):
            t0, es_str = time(), ''
            if self.feature_type == 'GLM':
                loss, edl_loss, pos_ens, train_acc = self._train(epoch)
            elif self.feature_type == 'GLFM':
                loss, train_acc = self._train(epoch)
            else:
                loss, train_acc = self._train(epoch)
            val_acc, test_acc, _ = self._evaluate(epoch)
            if self.stopper is not None:
                es_flag, es_str = self.stopper.step(val_acc, self.model, epoch)
                if es_flag:
                    print(f'Early stopped, loading model from epoch-{self.stopper.best_epoch}')
                    break
            if epoch % LOG_FREQ == 0:
                if self.feature_type == 'GLM':
                    print(f'Epoch: {epoch}, Time: {time() - t0:.4f}, Loss: {loss:.4f}, '
                          f'TrainAcc: {train_acc:.4f}, '
                          f'ValAcc: {val_acc:.4f}, ES: {es_str}'
                          f'lr={self.scheduler.get_last_lr()[0]:.6f} ')
                elif self.feature_type == 'GLFM':
                    print(
                        f'Epoch: {epoch}, Time: {time() - t0:.4f}, Loss: {loss:.4f}, TrainAcc: {train_acc:.4f}, ValAcc: {val_acc:.4f}, ES: {es_str},')
                else:
                    print(
                        f'Epoch: {epoch}, Time: {time() - t0:.4f}, Loss: {loss:.4f}, TrainAcc: {train_acc:.4f}, ValAcc: {val_acc:.4f}, ES: {es_str}')
        # ! Finished training, load checkpoints
        if self.stopper is not None:
            self.model.load_state_dict(torch.load(self.stopper.path))
        # if self.feature_type == 'GLM':
        #     torch.save(weights, self.ckpt.replace('.pt', '_weights.pt'))
        return self.model

    @torch.no_grad()
    def eval_and_save(self):
        val_acc, test_acc, logits = self._evaluate(self.epochs)
        if self.multi_label:
            pred_probs = torch.sigmoid(logits).detach().cpu().numpy()
            pred_labels = (pred_probs > 0.5).astype(int)

            def compute_detailed_metrics(mask):
                true_labels = self.data.y[mask].cpu().numpy()
                pred_probs_mask = pred_probs[mask.cpu()]
                pred_labels_mask = pred_labels[mask.cpu()]
                all_metrics = get_metrics(
                    true_labels, pred_labels_mask, pred_probs_mask
                )

                return all_metrics

            train_metrics = compute_detailed_metrics(self.data.train_mask)
            val_metrics = compute_detailed_metrics(self.data.val_mask)
            test_metrics = compute_detailed_metrics(self.data.test_mask)

            print(f'[{self.gnn_model_name} + {self.feature_type} ] Multi-label Results:')
            print(f'Train: {train_metrics}')
            print(f'Val: {val_metrics}')
            print(f'Test: {test_metrics}')


            results_path = self.ckpt.replace('.pt', '_results.npz')
            np.savez(
                results_path,
                train_true_labels=self.data.y[self.data.train_mask].cpu().numpy(),
                train_pred_probs=pred_probs[self.data.train_mask.cpu()],
                train_pred_labels=pred_labels[self.data.train_mask.cpu()],
                train_metrics=train_metrics,
                val_true_labels=self.data.y[self.data.val_mask].cpu().numpy(),
                val_pred_probs=pred_probs[self.data.val_mask.cpu()],
                val_pred_labels=pred_labels[self.data.val_mask.cpu()],
                val_metrics=val_metrics,
                test_true_labels=self.data.y[self.data.test_mask].cpu().numpy(),
                test_pred_probs=pred_probs[self.data.test_mask.cpu()],
                test_pred_labels=pred_labels[self.data.test_mask.cpu()],
                test_metrics=test_metrics,
                all_pred_probs=pred_probs,
                all_pred_labels=pred_labels
            )
            print(f'Results saved to {results_path}')

            res = {
                'val_metrics': val_metrics,
                'test_metrics': test_metrics,
                'val_acc': val_acc,  
                'test_acc': test_acc  
            }
        else:
            print(
                f'[{self.gnn_model_name} + {self.feature_type}] ValAcc: {val_acc:.4f}, TestAcc: {test_acc:.4f}\n')
            res = {'val_acc': val_acc, 'test_acc': test_acc}
        return logits, res