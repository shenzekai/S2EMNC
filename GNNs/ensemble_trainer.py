import torch

from core.GNNs.gnn_trainer import GNNTrainer
# from core.GNNs.ablation_w2v_gnn_trainer import GNNTrainer
# from core.GNNs.ablation_moe_gnn_trainer import GNNTrainer
# from core.GNNs.ablation_woGNN_gnn_trainer import GNNTrainer
# from core.GNNs.dgl_gnn_trainer import DGLGNNTrainer
from core.GNNs.ablation_w2v_dgl_trainer import DGLGNNTrainer
# from core.GNNs.ablation_moe_dgl_trainer import DGLGNNTrainer
# from core.GNNs.ablation_woGNN_dgl_trainer import DGLGNNTrainer
from core.data_utils.load import load_data

from core.utils import get_metrics
LOG_FREQ = 10


class EnsembleTrainer():
    def __init__(self, cfg, multi_label=True):
        self.cfg = cfg
        self.device = cfg.device
        self.dataset_name = cfg.dataset
        self.gnn_model_name = cfg.gnn.model.name
        self.lm_model_name = cfg.lm.model.name
        self.hidden_dim = cfg.gnn.model.hidden_dim
        self.num_layers = cfg.gnn.model.num_layers

        self.dropout = cfg.gnn.train.dropout
        self.lr = cfg.gnn.train.lr
        self.feature_type = cfg.gnn.train.feature_type
        self.epochs = cfg.gnn.train.epochs
        self.weight_decay = cfg.gnn.train.weight_decay

        self.multi_label = multi_label  # multi-label flag

        # ! Load data
        data, _ = load_data(self.device, self.dataset_name, use_dgl=False, use_text=False, seed=cfg.seed)


        from torch_geometric.data import HeteroData
        if isinstance(data, HeteroData):
            print(f"Adapting HeteroData '{self.dataset_name}' for Ensemble Evaluation...")

            num_user = data['user'].num_nodes
            num_business = data['business'].num_nodes
            total_nodes = num_user + num_business

            y_full = torch.zeros(
                (total_nodes, data['business'].y.size(1)),
                device=data['business'].y.device
            )
            y_full[num_user:] = data['business'].y
            data.y = y_full


            def align_mask(biz_mask):
                full_mask = torch.zeros(total_nodes, dtype=torch.bool, device=biz_mask.device)
                full_mask[num_user:num_user + num_business] = biz_mask
                return full_mask

            data.train_mask = align_mask(data['business'].train_mask)
            data.val_mask   = align_mask(data['business'].val_mask)
            data.test_mask  = align_mask(data['business'].test_mask)



        # For single-label tasks keep original squeeze behavior; for multi-label keep shape (N, C)
        if not self.multi_label:
            data.y = data.y.squeeze()
        self.data = data.to(self.device)

        from core.GNNs.gnn_utils import Evaluator
        self._evaluator = Evaluator(name=self.dataset_name)
        # Single-label uses the original evaluator (accuracy)
        if not self.multi_label:
            self.evaluator = lambda pred, labels: self._evaluator.eval(
                {"y_pred": pred.argmax(dim=-1, keepdim=True),
                 "y_true": labels.view(-1, 1)}
            )["acc"]
        else:
            # For multi-label, use the multi-label evaluator defined below (returns micro_f1 for early stopping/quick comparison)
            self.evaluator = self._multi_label_evaluator

        if cfg.gnn.model.name == 'RevGAT':
            self.TRAINER = DGLGNNTrainer
        else:
            self.TRAINER = GNNTrainer

    @staticmethod
    def _multi_label_evaluator(pred, labels):
        """Multi-label evaluation function"""
        # Convert logits to probabilities
        pred_probs = torch.sigmoid(pred).detach().cpu().numpy()
        pred_labels = (pred_probs > 0.5).astype(int)
        true_labels = labels.cpu().numpy()


        # hamming_loss, ranking_loss, macro_f1, micro_f1, macro_ap, micro_ap, macro_auc, micro_auc, lrap = get_metrics(
        #     true_labels, pred_labels, pred_probs
        # )
        _, _, _, micro_f1, _, _, _, _, _ = get_metrics(true_labels, pred_labels, pred_probs)
        # Return a combined metric for early stopping (using micro_f1 here)
        return micro_f1

    @ torch.no_grad()
    def _evaluate(self, logits):
        """
        Final evaluation on logits
        - single-label: returns (val_acc, test_acc)
        - multi-label: returns (val_metrics_dict, test_metrics_dict)
        """
        if not self.multi_label:
            val_acc = self.evaluator(logits[self.data.val_mask], self.data.y[self.data.val_mask])
            test_acc = self.evaluator(logits[self.data.test_mask], self.data.y[self.data.test_mask])
            return val_acc, test_acc
        else:
            # Convert logits to probabilities and process on CPU
            pred_probs = torch.sigmoid(logits).detach().cpu().numpy()
            pred_labels = (pred_probs > 0.5).astype(int)
            y_all = self.data.y.cpu().numpy()

            val_mask = self.data.val_mask.cpu().numpy().astype(bool)
            test_mask = self.data.test_mask.cpu().numpy().astype(bool)

            val_metrics_list = get_metrics(y_all[val_mask], pred_labels[val_mask], pred_probs[val_mask])
            test_metrics_list = get_metrics(y_all[test_mask], pred_labels[test_mask], pred_probs[test_mask])

            # keys = ['hamming_loss', 'ranking_loss', 'macro_f1', 'micro_f1', 'macro_ap', 'micro_ap', 'macro_auc',
            #         'micro_auc', 'lrap','precision_at_k','ndcg_at_k']
            # val_metrics = dict(zip(keys, val_metrics_list))
            # test_metrics = dict(zip(keys, test_metrics_list))

            return val_metrics_list, test_metrics_list

    @ torch.no_grad()
    def eval(self, logits):
        """
        Print and return evaluation results. For multi-label, returns a detailed metrics dict.
        """
        if not self.multi_label:
            val_acc, test_acc = self._evaluate(logits)
            print(f'({self.feature_type}) ValAcc: {val_acc:.4f}, TestAcc: {test_acc:.4f}\n')
            res = {'val_acc': val_acc, 'test_acc': test_acc}
        else:
            val_metrics, test_metrics = self._evaluate(logits)
            print(f'({self.feature_type}) Multi-label Val: {val_metrics}')
            print(f'({self.feature_type}) Multi-label Test: {test_metrics}\n')
            # Also return to facilitate higher-level aggregation
            res = {'val_metrics': val_metrics, 'test_metrics': test_metrics}
        return res
    def train(self):
        all_pred = []
        all_acc = {}
        feature_types = self.feature_type.split('_')
        for feature_type in feature_types:
            trainer = self.TRAINER(self.cfg, feature_type, multi_label=True)
            trainer.train()
            pred, acc = trainer.eval_and_save()
            all_pred.append(pred)
            all_acc[feature_type] = acc
        pred_ensemble = sum(all_pred)/len(all_pred)
        acc_ensemble = self.eval(pred_ensemble)
        all_acc['ensemble'] = acc_ensemble
        return all_acc
