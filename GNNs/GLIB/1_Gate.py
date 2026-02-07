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
    """Projection Head: Project node features and label embedding into the same alignment space
    """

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
        # K: Number of propagation steps (covers K-hop neighbors)
        # alpha: Teleport probability (how much original information to retain; 0.1 means mainly influenced by neighbors, 0.9 means mainly influenced by self)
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
        # specific parameters for RevGAT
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
        # --- 1. Encoder Design (Decoupling Semantics and Structure) ---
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
        # --- 2. Alignment and Normalization (Critical! Solving scale issues) ---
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
        # --- 3. Robust Gating ---
        self.gate_net = nn.Sequential(
            nn.Linear(2 * gnn_out_dim, gnn_out_dim // 2),
            nn.ReLU(),
            nn.Linear(gnn_out_dim // 2, 2)  # output [score_text, score_graph]
        )

        # --- 4. Initialization here is the core to solving "instability" ---
        self._init_gate_weights()

        # --- 5. Classifier ---
        # self.classifier = nn.Linear(gnn_out_dim, out_channels)

        self.text_scale = nn.Parameter(torch.tensor(1.0))
        self.graph_scale = nn.Parameter(torch.tensor(1.0))

        '''
        # 
        self.text_gate = nn.Linear(gnn_out_dim, 1)
        self.graph_gate = nn.Linear(gnn_out_dim, 1)
        self.node_proj = ProjectionHead(hidden_dim, proj_dim)
        self.llm_proj= ProjectionHead(llm_dim, proj_dim)  
        self.llm_proj = nn.Linear(hidden_dim, proj_dim)
        self.fuse1 = nn.Linear(hidden_dim * 2, hidden_dim * 10, bias=False)
        self.fuse2 = nn.Linear(hidden_dim * 10, hidden_dim, bias=False)
        
        if self.ib_mode in ['standard', 'conditional']:
            self.mu_proj = nn.Linear(hidden_dim, self.bottleneck_dim)
            self.logvar_proj = nn.Linear(hidden_dim, self.bottleneck_dim)

            
            if self.ib_mode == 'conditional':
                self.prior_mu = nn.Linear(hidden_dim, self.bottleneck_dim)
                self.prior_logvar = nn.Linear(hidden_dim, self.bottleneck_dim)
        self.act = nn.SiLU()
        '''

    def _init_gate_weights(self):
        """
        Force initialize the last layer of the gating layer to 0.
        This ensures that at epoch 0, gate_logits are close to [0, 0], and weights are [0.5, 0.5] after Softmax.
        Prevents Modality Collapse during early training.
        """
        nn.init.constant_(self.gate_net[-1].weight, 0.0)
        nn.init.constant_(self.gate_net[-1].bias, 0.0)

    def forward(self, X, A=None, LM_feature=None, feature_fuse=True, ib_mode=None):
        self.ib_mode= ib_mode or self.ib_mode
        logits_graph, feat_G = self.G_encoder(X, A)
        if self.gnn_type=='gcn' or self.gnn_type=='sage' or self.gnn_type=='mlp':
            logits_text, feat_L = self.L_encoder(LM_feature,A)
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
        return logits_fuse, entropy,weights

        '''
        # --- Gating Mechanism ---
        if self.gnn_type=='gcn' or self.gnn_type=='sage' or self.gnn_type=='mlp':
            logits_G, Hp = self.G_encoder(X, A)  # [N, H]
            logits_L, Lp = self.L_encoder(LM_feature, A)
        else:
            logits_G, Hp = self.G_encoder(X, A)
            logits_L, Lp = self.L_encoder(X, LM_feature)
        # print(Hp.shape,Lp.shape)
        # g_text = self.text_gate(Lp)  # [N, 1]
        # g_graph = self.graph_gate(Hp)  # [N, 1]
        gate_logits = torch.cat([g_text, g_graph], dim=1)
        weights = F.softmax(gate_logits, dim=1)
        w_text = weights[:, 0:1]
        w_graph = weights[:, 1:2]

        # --- Fusion ---
        h_fused = w_text * Lp + w_graph * Hp
        # --- Classification ---
        # out = logits_L
        out = self.classifier(h_fused)
        # out=w_text * logits_L + w_graph * logits_G
        entropy = -torch.sum(weights * torch.log(weights + 1e-8), dim=1).mean()  
        # print(weights)
        return out, entropy
        '''

        # if self.ib_mode == 'none':
        #     if self.pretrain:
        #         return logits_G, logits_L
        #
        #     return (logits_G + logits_L) / 2
        #
        # elif self.ib_mode in ['standard', 'conditional']:
        #
        #     fused, node_out, lm_out = self._fuse_features(Hp, Lp)
        #     output, kl_loss = self._apply_variational_bottleneck(
        #         fused, lm_out if self.ib_mode == 'conditional' else None
        #     )
        #     logits = self.classifier(output)
        #     # kl_loss = self.kl_beta * kl_loss
        #     if self.pretrain:
        #         return logits_G, logits_L, kl_loss
        #     return (logits_G + logits_L) / 2, kl_loss
        # else:
        #     raise ValueError(f"Unknown IB mode: {self.ib_mode}")

    # def _fuse_features(self, node_features, lm_feature):
    #
    #     node_out = self.node_proj(node_features)  # [M, hidden_size]
    #     lm_out = self.llm_proj(lm_feature)
    #     combined = torch.cat((node_out, lm_out), dim=1)  # [M, 2*hidden_size]
    #     fused = self.act(self.fuse1(combined))  # [M, 10*hidden_size]
    #     fused = self.fuse2(fused)  # [M, hidden_size]
    #     return fused, node_out, lm_out
    #
    # def _apply_variational_bottleneck(self, features, lm_feature=None):
    #
    #     mu = self.mu_proj(features)
    #     logvar = self.logvar_proj(features)
    #
    #
    #     logvar = torch.clamp(logvar, min=-10.0, max=10.0)
    #
    #
    #     std = torch.exp(0.5 * logvar)
    #     eps = torch.randn_like(std)
    #     z = mu + std * eps
    #
    #
    #     if self.ib_mode == 'standard':
    #
    #         mu_p = torch.zeros_like(mu)
    #         logvar_p = torch.zeros_like(logvar)
    #     elif self.ib_mode == 'conditional':
    #
    #         mu_p = self.prior_mu(lm_feature)
    #         logvar_p = self.prior_logvar(lm_feature)
    #         logvar_p = torch.clamp(logvar_p, min=-10.0, max=10.0)
    #
    #     kl_per_sample = gaussian_kl(mu, logvar, mu_p, logvar_p)
    #     kl_loss = torch.mean(kl_per_sample)
    #
    #
    #     output = z
    #     # if self.is_pretraining and self.extend is not None:
    #     #     output = self.extend(z)
    #
    #     return output, kl_loss
    @staticmethod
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


class DecoupledFusionModel(nn.Module):
    def __init__(self, GNN, input_dim, llm_dim, hidden_dim, out_channels, proj_dim, num_layers, dropout,
                 bottleneck_dim=None, ib_mode='conditional',
                 n_heads=4, activation=None, input_drop=0.0, attn_drop=0.0,
                 edge_drop=0.0, use_attn_dst=True, use_symmetric_norm=False,
                 group=1, input_norm=False, use_pred=False, pretrain=False,
                 **kwargs):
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
        self.shared_dim = hidden_dim // 2
        self.private_dim = hidden_dim // 2

        # 1. Text Branch: Output (shared + private)
        self.text_encoder = nn.Sequential(
            nn.Linear(llm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 2. Graph Branch: Output (shared + private)
        if self.gnn_type == 'gcn' or self.gnn_type == 'sage' or self.gnn_type == 'mlp':
            print(f"Using {self.gnn_type} as GNN encoder.")
            self.graph_encoder = GNN(in_channels=input_dim, hidden_channels=self.hidden_dim, out_channels=self.out_channels,
                                 num_layers=self.num_layers, dropout=self.dropout, use_pred=False)
            gnn_out_dim = hidden_dim
            # self.L_encoder = GNN(in_channels=llm_dim, hidden_channels=self.hidden_dim, out_channels=self.out_channels,
            #                      num_layers=self.num_layers, dropout=self.dropout, use_pred=False)
        elif self.gnn_type == 'revgat':
            print("Using RevGAT as GNN encoder.")
            self.graph_encoder = GNN(in_feats=input_dim, n_classes=self.out_channels, n_hidden=self.hidden_dim,
                                 n_layers=self.num_layers, n_heads=self.n_heads, activation=self.activation,
                                 dropout=self.dropout, input_drop=self.input_drop, attn_drop=self.attn_drop,
                                 edge_drop=self.edge_drop, use_attn_dst=self.use_attn_dst,
                                 use_symmetric_norm=self.use_symmetric_norm, group=self.group,
                                 input_norm=self.input_norm, use_pred=self.use_pred)

        # 3. Gating Network: Fuse only for the Private part
        self.gate_net = nn.Linear(self.private_dim * 2, 2)
        nn.init.constant_(self.gate_net.weight, 0)
        nn.init.constant_(self.gate_net.bias, 0)

        self.classifier = nn.Linear(hidden_dim, out_channels)

    def forward(self, X, A, LM_feature):
        t_out = self.text_encoder(LM_feature)  # [N, hidden]
        _, g_out = self.graph_encoder(X, A)  # [N, hidden]


        t_shared = t_out[:, :self.shared_dim]
        t_private = t_out[:, self.shared_dim:]

        g_shared = g_out[:, :self.shared_dim]
        g_private = g_out[:, self.shared_dim:]


        gate_input = torch.cat([t_private, g_private], dim=1)
        gate_weights = F.softmax(self.gate_net(gate_input), dim=1)


        h_private_fused = gate_weights[:, 0:1] * t_private + gate_weights[:, 1:2] * g_private


        h_shared_fused = (t_shared + g_shared) / 2


        h_final = torch.cat([h_shared_fused, h_private_fused], dim=1)
        logits = self.classifier(h_final)
        sim_ortho_loss = decoupled_loss_fn(
            (t_shared, t_private),
            (g_shared, g_private)
        )

        return logits, sim_ortho_loss, gate_weights
    @staticmethod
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



def decoupled_loss_fn(t_parts, g_parts, alpha=1.0, beta=1.0):
    t_shared, t_private = t_parts
    g_shared, g_private = g_parts


    # cls_loss = F.cross_entropy(logits, labels)

    # 2. Similarity Loss
    sim_loss = F.mse_loss(t_shared, g_shared)

    # 3. Orthogonality Loss
    def get_ortho_loss(shared, private):
        # shared, private: [N, D]
        dot_product = torch.sum(shared * private, dim=1)
        return torch.mean(dot_product ** 2)

    ortho_loss = get_ortho_loss(t_shared, t_private) + get_ortho_loss(g_shared, g_private)

    total_loss = alpha * sim_loss + beta * ortho_loss
    return total_loss, sim_loss, ortho_loss
    # return total_loss, (cls_loss, sim_loss, ortho_loss)