import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------- Main Model Wrapper ---------------------------
class GraphLMIB(nn.Module):
    def __init__(self, GNN, input_dim, llm_dim, hidden_dim, out_channels, proj_dim, num_layers, dropout,
                 bottleneck_dim=None, ib_mode='conditional',
                 n_heads=4, activation=None, input_drop=0.0, attn_drop=0.0,
                 edge_drop=0.0, use_attn_dst=True, use_symmetric_norm=False,
                 group=1, input_norm=False, use_pred=False, pretrain=False,
                 **kwargs):
        """
        label_trainable: if True, label embeddings will be trainable parameters (fine-tunable).
                         if False, embeddings are registered as buffers (frozen).
        returns:
        logits = Hp @ Lp.T * logit_scale (Used for BCEWithLogitsLoss)
        Hp (Node projection, do not double-normalize; specify if you want to normalize within the loss)
        Lp (Label projection)
        """

        super().__init__()
        self.bottleneck_dim = bottleneck_dim or hidden_dim
        self.ib_mode = ib_mode.lower()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.activation = activation or nn.Mish()
        self.input_drop = input_drop
        self.attn_drop = attn_drop
        self.edge_drop = edge_drop
        self.use_attn_dst = use_attn_dst
        self.use_symmetric_norm = use_symmetric_norm
        self.group = group
        self.input_norm = input_norm
        self.use_pred = use_pred
        self.gnn_type = determine_gnn_type_by_module_path(GNN)


        if self.gnn_type == 'gcn' or self.gnn_type == 'sage' or self.gnn_type == 'mlp':
            print(f"Using {self.gnn_type} as GNN encoder.")
            self.G_encoder = GNN(in_channels=input_dim, hidden_channels=self.hidden_dim, out_channels=self.out_channels,
                                 num_layers=self.num_layers, dropout=self.dropout, use_pred=False)
            gnn_out_dim = hidden_dim
            self.L_encoder = GNN(in_channels=llm_dim, hidden_channels=self.hidden_dim, out_channels=self.out_channels,
                                 num_layers=self.num_layers, dropout=self.dropout, use_pred=False)
        elif self.gnn_type == 'revgat':
            print("Using RevGAT as GNN encoder.")
            self.G_encoder = GNN(in_feats=input_dim, n_classes=self.out_channels, n_hidden=self.hidden_dim,
                                 n_layers=self.num_layers, n_heads=self.n_heads, activation=self.activation,
                                 dropout=self.dropout, input_drop=self.input_drop, attn_drop=self.attn_drop,
                                 edge_drop=self.edge_drop, use_attn_dst=self.use_attn_dst,
                                 use_symmetric_norm=self.use_symmetric_norm, group=self.group,
                                 input_norm=self.input_norm, use_pred=self.use_pred)
            gnn_out_dim = hidden_dim * n_heads
            self.L_encoder = GNN(in_feats=llm_dim, n_classes=self.out_channels, n_hidden=self.hidden_dim,
                                 n_layers=self.num_layers, n_heads=self.n_heads, activation=self.activation,
                                 dropout=self.dropout, input_drop=self.input_drop, attn_drop=self.attn_drop,
                                 edge_drop=self.edge_drop, use_attn_dst=self.use_attn_dst,
                                 use_symmetric_norm=self.use_symmetric_norm, group=self.group,
                                 input_norm=self.input_norm, use_pred=self.use_pred)
        else:
            raise ValueError(f"Unsupported GNN type: {self.gnn_type}")

        self.proj_graph = nn.Sequential(
            nn.Linear(gnn_out_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        self.proj_text = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        # --- Robust Gating ---
        self.gate_net = nn.Sequential(
            nn.Linear(2 * gnn_out_dim, gnn_out_dim // 2),
            nn.ReLU(),
            nn.Linear(gnn_out_dim // 2, 2)
        )


        self._init_gate_weights()


        self.classifier = nn.Linear(gnn_out_dim, out_channels)

        self.text_scale = nn.Parameter(torch.tensor(1.0))
        self.graph_scale = nn.Parameter(torch.tensor(1.0))

    def _init_gate_weights(self):
        """
        Force initialize the last layer of the gating layer to 0.
        This ensures that at epoch 0, gate_logits are close to [0, 0], and weights are [0.5, 0.5] after Softmax.
        Prevents Modality Collapse during the early stages of training.
        """
        nn.init.constant_(self.gate_net[-1].weight, 0.0)
        nn.init.constant_(self.gate_net[-1].bias, 0.0)

    def forward(self, X, A=None, LM_feature=None, feature_fuse=True, epoch=None):
        logits_graph, feat_G = self.G_encoder(X, A)
        if self.gnn_type == 'gcn' or self.gnn_type == 'sage' or self.gnn_type == 'mlp':
            logits_text, feat_L = self.L_encoder(LM_feature, A)
        else:
            logits_text, feat_L = self.L_encoder(X, LM_feature)


        # h_graph = self.proj_graph(feat_G)  # [N, hidden]
        # h_text = self.proj_text(feat_L)  # [N, hidden]
        # normalize + learnable scale
        h_graph = F.normalize(feat_G, p=2, dim=1) * torch.clamp(self.graph_scale, min=1e-6)
        h_text = F.normalize(feat_L, p=2, dim=1) * torch.clamp(self.text_scale, min=1e-6)

        # per-modality logits (decision layer)
        # logits_text = self.classifier_text(h_text)  # [N, C]
        # logits_graph = self.classifier_graph(h_graph)  # [N, C]

        combined = torch.cat([h_text, h_graph], dim=1)  # [N, 2*hidden]
        gate_logits = self.gate_net(combined)  # [N, 2]
        # T = get_gate_temperature(epoch=epoch, max_epoch=200)
        # weights = F.softmax(gate_logits / T, dim=1)  # [N, 2]
        # simplest reliable fusion: learnable global scalar on logits
        weights = torch.sigmoid(gate_logits)  # scalar

        w_text = weights[:, 0].unsqueeze(1)
        w_graph = weights[:, 1].unsqueeze(1)

        h_fused = w_text * h_text + w_graph * h_graph
        # logits_fuse = w_text * logits_text + w_graph * logits_graph

        logits_fuse = self.classifier(h_fused)

        entropy = -torch.sum(weights * torch.log(weights + 1e-8), dim=1).mean()
        # pprint(weights)
        return logits_fuse, entropy, weights


def get_gate_temperature(epoch, max_epoch, T_start=3.0, T_end=0.8):
    ratio = epoch / max_epoch
    return T_start + (T_end - T_start) * ratio


def determine_gnn_type_by_module_path(GNN_class):
    module_path = GNN_class.__module__.lower()

    if 'gcn' in module_path:
        return 'gcn'
    elif 'sage' in module_path:
        return 'sage'
    elif 'mlp' in module_path:
        return 'mlp'
    elif 'revgat' in module_path:
        return 'revgat'
    else:
        class_name = GNN_class.__name__.lower()
        if 'gcn' in class_name:
            return 'gcn'
        elif 'sage' in class_name:
            return 'sage'
        elif 'mlp' in class_name:
            return 'mlp'
        elif 'revgat' in class_name:
            return 'revgat'
        else:
            return 'unknown'
