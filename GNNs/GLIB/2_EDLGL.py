import math
from pprint import pprint
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import APPNP


def gaussian_kl(mu_q, logvar_q, mu_p, logvar_p, dim=-1):
    # KL(N(mu_q, var_q) || N(mu_p, var_p)) per sample sum over dim
    var_q = torch.exp(logvar_q)
    var_p = torch.exp(logvar_p)
    # element-wise KL: 0.5 * ( log(var_p/var_q) + (var_q + (mu_q-mu_p)^2)/var_p - 1 )
    kl_elem = 0.5 * ((logvar_p - logvar_q)
                     + (var_q + (mu_q - mu_p).pow(2)) / (var_p + 1e-12)
                     - 1.0)
    return kl_elem.sum(dim=dim)  # [batch]


class ProjectionHead(nn.Module):

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, dim_out),
            nn.ReLU(),
            nn.Linear(dim_out, dim_out)
        )

    def forward(self, x):
        return self.net(x)


from torch_geometric.nn import APPNP


class TextAPPNPEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.5, K=10, alpha=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.prop = APPNP(K=K, alpha=alpha)

    def forward(self, x, edge_index):
        h = self.mlp(x)
        h_smooth = self.prop(h, edge_index)
        return h_smooth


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
        self.pretrain = pretrain
        self.gnn_type = self.determine_gnn_type_by_module_path(GNN)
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
            nn.Linear(gnn_out_dim // 2, 2)  # output [score_text, score_graph]
        )


        self._init_gate_weights()


        # self.classifier = nn.Linear(gnn_out_dim, out_channels)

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

    def forward(self, X, A=None, LM_feature=None, feature_fuse=True, ib_mode=None):
        self.ib_mode = ib_mode or self.ib_mode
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
        weights = F.softmax(gate_logits, dim=1)  # [N, 2]
        # simplest reliable fusion: learnable global scalar on logits
        weights = torch.sigmoid(weights)  # scalar

        w_text = weights[:, 0].unsqueeze(1)
        w_graph = weights[:, 1].unsqueeze(1)


        # h_fused = w_text * h_text + w_graph * h_graph
        logits_fuse = w_text * logits_text + w_graph * logits_graph


        # logits_fuse = self.classifier(h_fused)


        entropy = -torch.sum(weights * torch.log(weights + 1e-8), dim=1).mean()
        # pprint(weights)
        return logits_fuse, entropy, weights


class EvidentialFusionModel(nn.Module):
    def __init__(self, GNN, input_dim, llm_dim, hidden_dim, out_channels, proj_dim, num_layers, dropout,
                 n_heads=4, activation=None, input_drop=0.0, attn_drop=0.0,
                 edge_drop=0.0, use_attn_dst=True, use_symmetric_norm=False,
                 group=1, input_norm=False, use_pred=False, **kwargs):
        super().__init__()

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


        # self.text_edl_head = nn.Linear(gnn_out_dim, 2 * out_channels)
        # self.graph_edl_head = nn.Linear(gnn_out_dim, 2 * out_channels)
        self.text_edl_head = nn.Linear(gnn_out_dim, 2 * out_channels)
        self.graph_edl_head = nn.Linear(gnn_out_dim, 2 * out_channels)

        self.hidden_dim = hidden_dim
        self.num_classes = out_channels

        # self.classifier = nn.Linear(hidden_dim, out_channels)

    # ====== helper to split a linear head into two evidences per label ======
    def split_beta_evidence(self, raw_output, hidden_dim):
        """
        raw_output: [batch, 2 * hidden_dim]  (Each label outputs two values -> evidence_pos, evidence_neg)
        hidden_dim: number of labels
        returns: e_pos, e_neg  each shape (batch, hidden_dim), >=0
        """
        batch = raw_output.shape[0]
        out = raw_output.view(batch, hidden_dim, 2)  # [batch, labels, 2]
        e_pos_raw = out[..., 0]
        e_neg_raw = out[..., 1]
        e_pos = F.softplus(e_pos_raw) + 1e-6
        e_neg = F.softplus(e_neg_raw) + 1e-6
        return e_pos, e_neg

    def forward(self, X, A,LM_feature=None):
        logits_g, h_g = self.G_encoder(X, A)
        if self.gnn_type=='gcn' or self.gnn_type=='sage' or self.gnn_type=='mlp':
            logits_t, h_t = self.L_encoder(LM_feature,A)
        else:
            logits_t, h_t = self.L_encoder(X, LM_feature)
        h_g = F.relu(h_g)
        h_t = F.relu(h_t)
        # --- 2. evidential parameters ---
        e_t = self.text_edl_head(h_t)
        e_g = self.graph_edl_head(h_g)

        e_pos_t, e_neg_t = self.split_beta_evidence(e_t, self.num_classes)
        e_pos_g, e_neg_g = self.split_beta_evidence(e_g, self.num_classes)
        # --- 3. evidential fusion (evidence accumulation) ---
        e_pos = e_pos_t + e_pos_g
        e_neg = e_neg_t + e_neg_g


        # --- 4. predictive mean ---
        a = e_pos + 1.0
        b = e_neg + 1.0
        logits = a / (a + b)  # [batch, labels]

        # --- 5. logits (optional) ---
        # logits = self.classifier(prob)
        return logits, (e_pos, e_neg)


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
