import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
import torch
from time import time
import numpy as np

from core.GNNs.RevGAT.model import RevGAT
from core.GNNs.gnn_utils import EarlyStopping
from core.data_utils.load import load_data, load_gpt_preds, load_label_embeddings
from core.utils import time_logger
from core.utils import get_metrics, construct_label_graph
from core.loss import ASLWithCardinalityAdaptive

LOG_FREQ = 10


class DGLGNNTrainer():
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
        self.weight_decay = cfg.gnn.train.weight_decay
        self.epochs = cfg.gnn.train.epochs
        self.multi_label = multi_label  # multi-label flag
        self.multi_gpu = (cfg.dataset == 'delve')
        self.n_heads = 3
        self.input_drop = 0.25
        self.attn_drop = 0.0
        self.edge_drop = 0.3
        self.no_attn_dst = True
        self.use_norm = False
        self.group = 2
        self.input_norm = 'T'
        self.contrastive = cfg.contrastive
        self.gate = cfg.gate
        self.loss_weight = cfg.loss.gemma_loss_weight
        self.alpha = cfg.loss.alpha
        # self.card_alpha=0.0 1,3,5,7
        if self.seed == 0:
            self.alpha = 1.0
        elif self.seed == 1:
            self.alpha = 2.0
        elif self.seed == 2:
            self.alpha = 4.0
        elif self.seed == 3:
            self.alpha = 7.0
        # elif self.seed == 4:
        #     self.alpha = 0.7
        # else:
        #     self.alpha = 0.9
        self.beta = cfg.loss.beta
        self.gemma = cfg.loss.gemma
        self.autodl = cfg.autodl
        self.use_label_embed = cfg.use_label_embed
        # ! Load data
        dataset, num_classes = load_data(self.device, self.dataset_name, use_dgl=True,
                                         use_text=False, seed=self.seed)
        raw_data = dataset.data if hasattr(dataset, 'data') else dataset[0]

        import dgl
        import torch_geometric.transforms as T
        from torch_geometric.data import HeteroData

        if isinstance(raw_data, HeteroData):
            print("Converting HeteroData to DGL compatible format...")
            temp_data = T.ToUndirected()(raw_data)
            homo_data = temp_data.to_homogeneous()

            row, col = homo_data.edge_index
            data = dgl.graph((row, col), num_nodes=homo_data.x.size(0))
            data.ndata['feat'] = homo_data.x

            num_user = raw_data['user'].num_nodes

            def get_full_mask(short_mask):
                m = torch.zeros(data.num_nodes(), dtype=torch.bool)
                m[num_user:] = short_mask
                return m

            self.train_mask = get_full_mask(raw_data['business'].train_mask)
            self.val_mask = get_full_mask(raw_data['business'].val_mask)
            self.test_mask = get_full_mask(raw_data['business'].test_mask)

            self.y = torch.zeros((data.num_nodes(), num_classes))
            self.y[num_user:] = raw_data['business'].y
            self.y = self.y.to(self.device)

            self.data = data.to(self.device)
            self.num_nodes = self.data.num_nodes()
            self.num_classes = num_classes

        else:
            data = dataset[0]
            self.train_mask = dataset.train_mask
            self.val_mask = dataset.val_mask
            self.test_mask = dataset.test_mask
            self.y = data.ndata['label'].squeeze().to(self.device)
            self.data = data.to(self.device)
            self.num_nodes = data.num_nodes()
            self.num_classes = num_classes
        # Check whether cfg explicitly provides loss.alpha (exists and not None)
        alpha_is_set = (
                hasattr(cfg, "loss")
                and hasattr(cfg.loss, "alpha")
                and (cfg.loss.alpha is not None)
        )



        # ! Init gnn feature
        topk = 3 if self.dataset_name == 'pubmed' else 5
        if self.feature_type == 'ogb':
            print("Loading OGB features...")
            features = data.ndata['feat']
        elif self.feature_type == 'TA':
            print("Loading pretrained LM features (title and abstract) ...")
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
        elif self.feature_type == 'E':
            print("Loading pretrained LM features (explanations) ...")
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
            features = data.ndata['feat']
            print("Loading pretrained LM features (title and abstract) ...")
            if cfg.autodl:
                LM_emb_path = f"Embedding/{self.dataset_name}/{self.lm_model_name}-seed{self.seed % 4}.emb"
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
            features = data.ndata['feat']

        self.features = features.to(self.device)
        self.data = data.to(self.device)

        # ! Trainer init
        use_pred = self.feature_type == 'P'
        if self.gnn_model_name == "RevGAT":
            self.model = RevGAT(in_feats=self.hidden_dim * topk if use_pred else self.features.shape[1],
                                n_classes=self.num_classes,
                                n_hidden=self.hidden_dim,
                                n_layers=self.num_layers,
                                n_heads=self.n_heads,
                                activation=torch.nn.Mish(),
                                dropout=self.dropout,
                                input_drop=self.input_drop,
                                attn_drop=self.attn_drop,
                                edge_drop=self.edge_drop,
                                use_attn_dst=not self.no_attn_dst,
                                use_symmetric_norm=self.use_norm,
                                group=self.group,
                                input_norm=self.input_norm == 'T',
                                use_pred=use_pred
                                ).to(self.device)
        if self.feature_type == 'GLM':
            self.LM_features = self.LM_features.to(self.device)
        elif self.feature_type == 'GLFM':
            # from core.GNNs.GLIB.GLIB import GraphLMIB
            from core.GNNs.GLMOE.label_emb_MoE import LabelAwareMoE
            self.LM_features = self.LM_features.to(self.device)
            # self.label_features = load_label_embeddings(self.dataset_name, cfg, self.seed, key="embs").to(self.device)
            # self.label_edge_index, self.label_edge_weight = construct_label_graph(y_train=self.y[self.train_mask])
            # self.label_edge_index = self.label_edge_index.to(self.device)
            # self.label_edge_weight = self.label_edge_weight.to(self.device)
            # print(self.label_features.device,self.label_edge_weight.device)
            self.model = LabelAwareMoE(GNN=RevGAT, input_dim=self.features.shape[1], llm_dim=self.LM_features.shape[1],
                                       hidden_dim=self.hidden_dim, proj_dim=self.hidden_dim,
                                       out_channels=self.num_classes,
                                       num_layers=self.num_layers, bottleneck_dim=self.hidden_dim, dropout=self.dropout,
                                       n_heads=self.n_heads, activation=torch.nn.Mish(), input_drop=self.input_drop,
                                       attn_drop=self.attn_drop, edge_drop=self.edge_drop,
                                       use_attn_dst=not self.no_attn_dst,
                                       use_symmetric_norm=self.use_norm, group=self.group,
                                       input_norm=self.input_norm == 'T',
                                       use_pred=use_pred, use_pretrained_labels=False,
                                       ).to(self.device)
        else:
            self.model = RevGAT(in_feats=self.hidden_dim * topk if use_pred else self.features.shape[1],
                                n_classes=self.num_classes,
                                n_hidden=self.hidden_dim,
                                n_layers=self.num_layers,
                                n_heads=self.n_heads,
                                activation=torch.nn.Mish(),
                                dropout=self.dropout,
                                input_drop=self.input_drop,
                                attn_drop=self.attn_drop,
                                edge_drop=self.edge_drop,
                                use_attn_dst=not self.no_attn_dst,
                                use_symmetric_norm=self.use_norm,
                                group=self.group,
                                input_norm=self.input_norm == 'T',
                                use_pred=use_pred
                                ).to(self.device)
        # else:
        #     exit(f'Error: model {self.gnn_model_name} not supported')

        self.optimizer = torch.optim.RMSprop(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        trainable_params = sum(p.numel()
                               for p in self.model.parameters() if p.requires_grad)
        if self.seed == 0:
            print(self.model)
        print(f"\nNumber of parameters: {trainable_params}")
        # Get current time, formatted compactly
        from datetime import datetime
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        if cfg.autodl:
            self.ckpt = f"output/{self.dataset_name}/{self.seed}_{self.gnn_model_name}_{feature_type}_{now}.pt"
        else:
            self.ckpt = f"output/{self.dataset_name}/{now}_alpha{self.alpha}/{self.gnn_model_name}_alpha{self.alpha}_{feature_type}_{self.seed}.pt"
        self.stopper = EarlyStopping(
            patience=cfg.gnn.train.early_stop, path=self.ckpt) if cfg.gnn.train.early_stop > 0 else None

        from core.GNNs.gnn_utils import Evaluator
        self._evaluator = Evaluator(name=self.dataset_name)
        if multi_label:
            # Use multi-label evaluator
            self.evaluator = self._multi_label_evaluator
            # Use BCEWithLogitsLoss for multi-label classification
            if alpha_is_set:
                # self.loss_func = ASLWithCardinalityAdaptive(gamma_neg=self.alpha,cardinality_alpha=self.card_alpha,adaptive_max_mode='batch_percentile')
                self.loss_func = ASLWithCardinalityAdaptive(gamma_neg=self.alpha, adaptive_max_mode='batch_percentile')
                # print("Loss function", self.loss_func)
            else:
                self.loss_func = torch.nn.BCEWithLogitsLoss(reduction='mean')
            print("Loss function", self.loss_func)
        else:
            # Use single-label evaluator
            self.evaluator = lambda pred, labels: self._evaluator.eval(
                {"y_pred": pred.argmax(dim=-1, keepdim=True),
                 "y_true": labels.view(-1, 1)}
            )["acc"]
            # Use CrossEntropyLoss for single-label classification
            self.loss_func = torch.nn.CrossEntropyLoss(
                label_smoothing=0.3, reduction='mean')

    @staticmethod
    def _multi_label_evaluator(pred, labels):
        """Multi-label evaluation function"""
        # Convert logits to probabilities
        pred_probs = torch.sigmoid(pred).detach().cpu().numpy()
        pred_labels = (pred_probs > 0.5).astype(int)
        true_labels = labels.cpu().numpy()

        # Compute multi-label metrics
        # hamming_loss, ranking_loss, macro_f1, micro_f1, macro_ap, micro_ap, macro_auc, micro_auc, lrap, \
        #     patk_scores, ndcgk_scores = get_metrics(true_labels, pred_labels, pred_probs)

        results = get_metrics(true_labels, pred_labels, pred_probs)
        micro_f1 = results['micro_f1']
        # Return a combined metric for early stopping (using micro_f1 here)
        return micro_f1

    def _forward(self, *cfg):
        if self.feature_type == 'GLFM':
            # logits = self._forward(self.data, self.features)
            # Unpack x and edge_index from *cfg
            edge_index, x, *rest = cfg
            data = {'feature': self.LM_features, 'graph': edge_index,
                    'LM_feature': self.LM_features}
                    # 'label_features': self.label_features,
            result = self.model(data)
            return result
        else:
            logits = self.model(*cfg)  # small-graph
            return logits

    def _train(self):
        # ! Shared
        self.model.train()
        self.optimizer.zero_grad()
        # ! Specific
        if self.feature_type == 'GLM':
            result = self._forward(self.data, self.features, self.LM_features)
            logits = result[0]
        elif self.feature_type == 'GLFM':
            result = self._forward(self.data, self.features)
            # print(result)
            logits = result[0]
            expert_outputs = result[1]
            routing_weights = result[2]
        else:
            logits = self._forward(self.data, self.features)
        if self.multi_label:
            if self.feature_type == 'GLM':
                # For multi-label classification: ensure labels are float
                loss = self.loss_func(
                    logits[self.train_mask],
                    self.y[self.train_mask].float()
                )
            elif self.feature_type == 'GLFM':
                loss = self.loss_func(
                    logits[self.train_mask],
                    self.y[self.train_mask].float())
            else:
                loss = self.loss_func(
                    logits[self.train_mask],
                    self.y[self.train_mask]
                )
        else:
            # Single-label classification
            loss = self.loss_func(
                logits[self.train_mask],
                self.y[self.train_mask]
            )
        train_acc = self.evaluator(
            logits[self.train_mask], self.y[self.train_mask])
        loss.backward()
        self.optimizer.step()
        if self.feature_type == 'GLM':
            return loss.item(), train_acc
        elif self.feature_type == 'GLFM':
            return loss.item(), train_acc
        return loss.item(), train_acc

    @torch.no_grad()
    def _evaluate(self):
        self.model.eval()
        if self.feature_type == 'GLM':
            result = self._forward(self.data, self.features, self.LM_features)
            logits = result[0]
        elif self.feature_type == 'GLFM':
            result = self._forward(self.data, self.features)
            logits = result[0]
            # expert_outputs= result[1]
            routing_weights = result[2]
        else:
            logits = self._forward(self.data, self.features)
        val_acc = self.evaluator(
            logits[self.val_mask], self.y[self.val_mask])
        test_acc = self.evaluator(
            logits[self.test_mask], self.y[self.test_mask])
        if self.feature_type == 'GLFM':
            torch.save(routing_weights, self.ckpt.replace('.pt', '_label_weights.pt'))
        return val_acc, test_acc, logits

    @time_logger
    def train(self):
        # ! Training
        for epoch in range(self.epochs):
            if epoch <= 50 and self.gnn_model_name == 'RevGAT':
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self.lr * epoch / 50
            t0, es_str = time(), ''
            # Note: train loop no longer unpacks by pattern
            if self.feature_type == 'GLM':
                loss, edl_loss, pos_ens, train_acc = self._train()
            elif self.feature_type == 'GLFM':
                loss, train_acc = self._train()
            else:
                loss, train_acc = self._train()
            val_acc, test_acc, _ = self._evaluate()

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
                else:
                    print(
                        f'Epoch: {epoch}, Time: {time() - t0:.4f}, Loss: {loss:.4f}, TrainAcc: {train_acc:.4f}, ValAcc: {val_acc:.4f}, ES: {es_str}')
        # ! Finished training, load checkpoints
        if self.stopper is not None:
            self.model.load_state_dict(torch.load(self.stopper.path))

        return self.model

    @torch.no_grad()
    def eval_and_save(self):
        torch.save(self.model.state_dict(), self.ckpt)
        val_acc, test_acc, logits = self._evaluate()
        # print(
        #     f'[{self.gnn_model_name} + {self.feature_type}] ValAcc: {val_acc:.4f}, TestAcc: {test_acc:.4f}\n')
        # res = {'val_acc': val_acc, 'test_acc': test_acc}
        # return logits, res
        # Multi-label classification: compute and print detailed metrics
        if self.multi_label:
            # Multi-label classification: compute and print detailed metrics
            pred_probs = torch.sigmoid(logits).detach().cpu().numpy()
            pred_labels = (pred_probs > 0.5).astype(int)

            def compute_detailed_metrics(mask):
                true_labels = self.y[mask].cpu().numpy()
                pred_probs_mask = pred_probs[mask.cpu()]
                pred_labels_mask = pred_labels[mask.cpu()]

                all_mertics = get_metrics(true_labels, pred_labels_mask, pred_probs_mask)

                return all_mertics

            train_metrics = compute_detailed_metrics(self.train_mask)
            val_metrics = compute_detailed_metrics(self.val_mask)
            test_metrics = compute_detailed_metrics(self.test_mask)

            print(f'[{self.gnn_model_name} + {self.feature_type}] Multi-label Results:')
            print(f'Train: {train_metrics}')
            print(f'Val: {val_metrics}')
            print(f'Test: {test_metrics}')


            results_path = self.ckpt.replace('.pt', '_results.npz')
            np.savez(
                results_path,
                train_true_labels=self.y[self.train_mask].cpu().numpy(),
                train_pred_probs=pred_probs[self.train_mask.cpu()],
                train_pred_labels=pred_labels[self.train_mask.cpu()],
                train_metrics=train_metrics,
                val_true_labels=self.y[self.val_mask].cpu().numpy(),
                val_pred_probs=pred_probs[self.val_mask.cpu()],
                val_pred_labels=pred_labels[self.val_mask.cpu()],
                val_metrics=val_metrics,
                test_true_labels=self.y[self.test_mask].cpu().numpy(),
                test_pred_probs=pred_probs[self.test_mask.cpu()],
                test_pred_labels=pred_labels[self.test_mask.cpu()],
                test_metrics=test_metrics,
                all_pred_probs=pred_probs,
                all_pred_labels=pred_labels
            )
            print(f'Results saved to {results_path}')

            res = {
                'val_metrics': val_metrics,
                'test_metrics': test_metrics,
                'val_acc': val_acc,  # for compatibility
                'test_acc': test_acc  # for compatibility
            }
        else:
            # Single-label classification
            print(
                f'[{self.gnn_model_name} + {self.feature_type}] ValAcc: {val_acc:.4f}, TestAcc: {test_acc:.4f}\n')
            res = {'val_acc': val_acc, 'test_acc': test_acc}
        return logits, res
