from typing import Union, Callable, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.module import T
from torch.utils.hooks import RemovableHandle
from torch_geometric.nn import GCNConv, GATConv
import numpy as np
from core.utils import *


def build_label_correlation_graph(y_train, threshold=0.1, top_k=None):
    """
    Construct the Label Correlation Graph

    Args:
        y_train (torch.Tensor or np.array): Binary label matrix of shape [num_samples, num_classes].
        threshold (float): Threshold for filtering edges; edges with probabilities lower than this will be discarded.
        top_k (int, optional): Retain only the Top-K neighbors with the highest weights for each label (sparsification).

    Returns:
        adj (torch.Tensor): Normalized adjacency matrix of shape [num_classes, num_classes].
    """

    if isinstance(y_train, torch.Tensor):
        y_train = y_train.cpu().numpy()

    num_classes = y_train.shape[1]

    # Co-occurrence Matrix
    # y_train.T (C, N) @ y_train (N, C) -> (C, C)
    co_occurrence = np.dot(y_train.T, y_train)


    label_counts = np.diag(co_occurrence)

    # Conditional Probability Matrix
    # P(Lj | Li) = Count(Li, Lj) / Count(Li)
    conditional_prob = co_occurrence / (label_counts[:, None] + 1e-9)


    np.fill_diagonal(conditional_prob, 1.0)

    # Thresholding & Top-K
    adj = conditional_prob.copy()


    adj[adj < threshold] = 0


    if top_k is not None:

        for i in range(num_classes):
            row = adj[i, :]

            if len(row) > top_k:
                cutoff = np.partition(row, -top_k)[-top_k]
                adj[i, row < cutoff] = 0

    # Normalization


    adj_tensor = torch.from_numpy(adj).float()

    # (Symmetric Normalization) D^-0.5 A D^-0.5
    row_sum = adj_tensor.sum(1)
    d_inv_sqrt = torch.pow(row_sum, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)

    # A_norm = D^-0.5 * A * D^-0.5
    norm_adj = torch.mm(torch.mm(d_mat_inv_sqrt, adj_tensor), d_mat_inv_sqrt)

    return norm_adj


# ==========================================
# Label Graph Module
# ==========================================
class LabelGraphEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()

        self.gcn = GCNConv(input_dim, hidden_dim)

    def forward(self, label_feat, label_edge_index, label_edge_weight):
        # label_feat: Initial label semantic vectors (e.g., descriptions extracted by BERT)
        # label_edge_index: Edges constructed from the co-occurrence matrix
        x = self.gcn(label_feat, label_edge_index, edge_weight=label_edge_weight)  # L,D
        return F.normalize(x, p=2, dim=1)


# ==========================================
# Dual-Stream Encoder
# ==========================================
class DualStreamNodeEncoder(nn.Module):
    def __init__(self, GNN, input_dim, llm_dim, hidden_dim, out_channels, proj_dim, num_layers, dropout,
                 bottleneck_dim=None,
                 n_heads=4, activation=None, input_drop=0.0, attn_drop=0.0,
                 edge_drop=0.0, use_attn_dst=True, use_symmetric_norm=False,
                 group=1, input_norm=False, use_pred=False, pretrain=False,
                 **kwargs):
        super().__init__()
        self.bottleneck_dim = bottleneck_dim or hidden_dim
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
            # self.L_encoder = GNN(in_channels=llm_dim, hidden_channels=self.hidden_dim, out_channels=self.out_channels,
            #                      num_layers=self.num_layers, dropout=self.dropout, use_pred=False)
        elif self.gnn_type == 'revgat':
            print("Using RevGAT as GNN encoder.")
            self.G_encoder = GNN(in_feats=input_dim, n_classes=self.out_channels, n_hidden=self.hidden_dim,
                                 n_layers=self.num_layers, n_heads=self.n_heads, activation=self.activation,
                                 dropout=self.dropout, input_drop=self.input_drop, attn_drop=self.attn_drop,
                                 edge_drop=self.edge_drop, use_attn_dst=self.use_attn_dst,
                                 use_symmetric_norm=self.use_symmetric_norm, group=self.group,
                                 input_norm=self.input_norm, use_pred=self.use_pred)
            gnn_out_dim = hidden_dim * n_heads
            # self.L_encoder = GNN(in_feats=llm_dim, n_classes=self.out_channels, n_hidden=self.hidden_dim,
            #                      n_layers=self.num_layers, n_heads=self.n_heads, activation=self.activation,
            #                      dropout=self.dropout, input_drop=self.input_drop, attn_drop=self.attn_drop,
            #                      edge_drop=self.edge_drop, use_attn_dst=self.use_attn_dst,
            #                      use_symmetric_norm=self.use_symmetric_norm, group=self.group,
            #                      input_norm=self.input_norm, use_pred=self.use_pred)
        else:
            raise ValueError(f"Unsupported GNN type: {self.gnn_type}")

        self.L_encoder = nn.Sequential(
                nn.Linear(llm_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
        )

        self.fusion = nn.Linear(gnn_out_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x_w2v, x_plm, edge_index):

        # logits_graph, feat_G = self.G_encoder(X, A)

        #     logits_text, feat_L = self.L_encoder(LM_feature, A)  # 纯语义特征
        # else:
        #     logits_text, feat_L = self.L_encoder(X, LM_feature)  # 纯语义特征
        # Stream A
        _, h_struct = self.G_encoder(x_w2v, edge_index)

        # Stream B
        # if self.gnn_type == 'gcn' or self.gnn_type == 'sage' or self.gnn_type == 'mlp':
        #     _, h_sem = self.L_encoder(x_plm, edge_index)
        # else:
        #     _, h_sem = self.L_encoder(x_w2v, x_plm)
        h_sem=self.L_encoder(x_plm)

        # Fusion
        combined = torch.cat([h_struct, h_sem], dim=1)
        h_node = self.fusion(combined)
        return self.dropout(h_node)


# ==========================================
# Label-Guided MoE
# ==========================================
class LabelGuidedMoE(nn.Module):
    def __init__(self, hidden_dim, num_experts=4, k=2):
        super().__init__()
        self.num_experts = num_experts
        self.k = k  # Top-k routing
        self.temperature = 1.0
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(num_experts)
        ])

        # Router
        # self.router = nn.Linear(hidden_dim*3, num_experts)
        self.router= nn.Linear(hidden_dim, num_experts)
    def forward(self, h_node, h_label_context):
        """
        h_node: [Batch, Dim]
        h_label_context: [Batch, Dim] -> This is a trick: injecting label information into the routing process.
        """
        # Fuse node information and label context information for decision-making.
        # For example: If the text is "Theoretical" (Node) and the label space trends toward "AI" (Context), activate the "Algorithm Expert."
        routing_input = h_node + h_label_context
        logits = self.router(routing_input)

        # Top-K Gating
        top_k_logits, indices = torch.topk(logits, self.k, dim=1)
        weights = F.softmax(top_k_logits, dim=1)


        final_output = torch.zeros_like(h_node)
        for i in range(self.k):
            idx = indices[:, i]
            w = weights[:, i].unsqueeze(1)


            expert_out_list = torch.stack([e(h_node) for e in self.experts], dim=1)


            # [Batch, Num_Experts, Dim] -> gather -> [Batch, 1, Dim]
            selected_expert_out = expert_out_list[torch.arange(h_node.size(0)), idx]

            final_output += w * selected_expert_out

        return final_output, indices, weights
'''
    def forward(self, h_node, h_label_context):
        """
        h_node: [B, D]
        h_label_context: [L, D]
        Returns:
            H_refined: [B, L, D]  (per-node-per-label refined representations)
            gate_logits: [B, L, E]  (raw logits per (b,l,e) -- useful for balance loss / viz)
            topk_idx: [B, L, k]  (indices of selected experts)
            topk_weights: [B, L, k] (normalized weights over the selected k experts)
        """
        B, D = h_node.size()
        L = h_label_context.size(0)
        E = self.num_experts
        device = h_node.device

        # -------------------------
        # Step 1: compute expert outputs once per node
        # expert_outs: [B, E, D]
        # -------------------------
        expert_outs = torch.stack([expert(h_node) for expert in self.experts], dim=1)  # [B, E, D]

        # -------------------------
        # Step 2: build router inputs for all (b, l)
        # node_expand: [B, L, D]
        # label_expand: [B, L, D]
        # routing_input: [B, L, 3D]
        # -------------------------
        node_expand = h_node.unsqueeze(1).expand(B, L, D)  # [B, L, D]
        label_expand = h_label_context.unsqueeze(0).expand(B, L, D)  # [B, L, D]
        hadamard = node_expand * label_expand  # [B, L, D]
        # print(node_expand.size(),label_expand.size(),hadamard.size())
        routing_input = torch.cat([node_expand, label_expand, hadamard], dim=-1)  # [B, L, 3D]
        # print(routing_input.size())
        # Apply router (flatten first)
        routing_input_flat = routing_input.view(B * L, 3 * D)  # [B*L, 3D]
        # print(routing_input_flat.size())
        gate_logits_flat = self.router(routing_input_flat)  # [B*L, E]
        gate_logits = gate_logits_flat.view(B, L, E)  # [B, L, E]

        # -------------------------
        # Step 3: top-k selection per (b, l)
        # topk_vals: [B, L, k]
        # topk_idx : [B, L, k]
        # -------------------------
        # If k == E, this reduces to full softmax over experts
        topk_vals, topk_idx = torch.topk(gate_logits, self.k, dim=-1)  # both [B, L, k]

        # Normalize only the selected logits (typical MoE pattern)
        topk_weights = F.softmax(topk_vals / (self.temperature if self.temperature != 0 else 1.0), dim=-1)  # [B, L, k]

        # -------------------------
        # Step 4: gather selected expert outputs
        # expert_outs: [B, E, D] -> expand to [B, L, E, D]
        # selected: [B, L, k, D]
        # -------------------------
        # expand expert outputs to align with label dim
        expert_outs_exp = expert_outs.unsqueeze(1).expand(B, L, E, D)  # [B, L, E, D]

        # prepare indices for gather: need shape [B, L, k, D]
        topk_idx_exp = topk_idx.unsqueeze(-1).expand(B, L, self.k, D)  # [B, L, k, D]

        # gather selected expert outputs
        selected = torch.gather(expert_outs_exp, 2, topk_idx_exp)  # [B, L, k, D]

        # weight and sum over k
        topk_weights_exp = topk_weights.unsqueeze(-1)  # [B, L, k, 1]
        weighted = selected * topk_weights_exp  # [B, L, k, D]
        H_refined = weighted.sum(dim=2)  # [B, L, D]

        return H_refined, gate_logits, topk_idx, topk_weights
'''


# ==========================================
# The Integration
# ==========================================
class LG_DS_MoE(nn.Module):
    def __init__(self, GNN, input_dim, llm_dim, hidden_dim, out_channels, proj_dim, num_layers, dropout,
                 bottleneck_dim=None, num_experts=4, k=2,
                 n_heads=4, activation=None, input_drop=0.0, attn_drop=0.0,
                 edge_drop=0.0, use_attn_dst=True, use_symmetric_norm=False,
                 group=1, input_norm=False, use_pred=False, pretrain=False,
                 **kwargs):
        super().__init__()


        self.label_encoder = LabelGraphEncoder(input_dim=llm_dim, hidden_dim=hidden_dim)


        self.node_encoder = DualStreamNodeEncoder(GNN, input_dim, llm_dim, hidden_dim, out_channels, proj_dim,
                                                  num_layers, dropout, bottleneck_dim=None,
                                                  n_heads=4, activation=None, input_drop=0.0, attn_drop=0.0,
                                                  edge_drop=0.0, use_attn_dst=True, use_symmetric_norm=False,
                                                  group=1, input_norm=False, use_pred=False, pretrain=False,
                                                  **kwargs)


        self.moe = LabelGuidedMoE(hidden_dim=hidden_dim, num_experts=num_experts, k=k)


    '''
    def forward(self, data):
        # Unpack data
        x_w2v, x_plm, edge_index = data['x'], data['LM_feature'], data['edge_index']
        label_feat, label_edge_index, label_edge_weight = data['label_features'], data['label_edge_index'], data[
            'label_edge_weight']

        # ----------------------------------------
        # Get Label Embeddings
        # ----------------------------------------
        # h_label_context: [Num_Classes, Hidden_Dim]
        # print(label_feat.device, label_edge_index.device, label_edge_weight.device)
        H_label = self.label_encoder(label_feat, label_edge_index, label_edge_weight)

        # Step2: Node Embeddings
        H_node = self.node_encoder(x_w2v, x_plm, edge_index)  # [B, D]

        # Step3: per-label top-k MoE
        H_refined, gate_logits, topk_idx, topk_weights = self.moe(H_node, H_label)  # [B, L, D]

        # Step4: logits
        logits = torch.sum(H_refined * H_label.unsqueeze(0), dim=-1)  # [B, L]

        return logits, topk_idx, topk_weights
    '''

    def forward(self, data):
        # Unpack data
        x_w2v, x_plm, edge_index = data['x'], data['LM_feature'], data['edge_index']
        label_feat, label_edge_index, label_edge_weight = data['label_features'], data['label_edge_index'], data[
            'label_edge_weight']

        # ----------------------------------------
        # Get Label Embeddings
        # ----------------------------------------
        # H_label: [Num_Classes, Hidden_Dim]
        H_label = self.label_encoder(label_feat, label_edge_index, label_edge_weight)

        # ----------------------------------------
        # Get Node Embeddings
        # ----------------------------------------
        # H_node: [Batch, Hidden_Dim]
        H_node = self.node_encoder(x_w2v, x_plm, edge_index)

        # ----------------------------------------
        # Build Label Context
        # ----------------------------------------
        # Sim: [Batch, Num_Classes]
        sim_coarse = torch.matmul(H_node, H_label.t())
        attn_score = F.softmax(sim_coarse, dim=1)
        # Context: [Batch, Hidden_Dim]
        label_context = torch.matmul(attn_score, H_label)

        # ----------------------------------------
        # MoE Processing (Feature Refinement)
        # ----------------------------------------
        # H_refined: [Batch, Hidden_Dim]
        H_refined, topk_idx, topk_weights = self.moe(H_node, label_context)

        # ----------------------------------------
        # Dot Product Classifier
        # ----------------------------------------

        logits = torch.matmul(H_refined, H_label.t())

        return logits, topk_idx, topk_weights