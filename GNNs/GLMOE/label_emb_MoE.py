import torch
import torch.nn as nn
import torch.nn.functional as F
from core.utils import determine_gnn_type_by_module_path
from core.loss import ASLWithCardinalityAdaptive, AsymmetricLossSampleWise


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
            self.G_encoder = GNN(in_channels=llm_dim, hidden_channels=self.hidden_dim, out_channels=self.out_channels,
                                 num_layers=self.num_layers, dropout=self.dropout, use_pred=False)
            gnn_out_dim = hidden_dim
            # self.L_encoder = GNN(in_channels=llm_dim, hidden_channels=self.hidden_dim, out_channels=self.out_channels,
            #                      num_layers=self.num_layers, dropout=self.dropout, use_pred=False)
        elif self.gnn_type == 'revgat':
            print("Using RevGAT as GNN encoder.")
            self.G_encoder = GNN(in_feats=llm_dim, n_classes=self.out_channels, n_hidden=self.hidden_dim,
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
        # self.dropout = nn.Dropout(0.2)

    def forward(self, x_w2v, x_plm, graph):
        if self.gnn_type == 'gcn' or self.gnn_type == 'sage' or self.gnn_type == 'mlp':
            _, h_struct = self.G_encoder(x_w2v, graph)
            # _, h_sem = self.L_encoder(x_plm, graph)
        else:
            _, h_struct = self.G_encoder(graph, x_w2v)
            # _, h_sem = self.L_encoder(graph, x_plm)
        h_sem=self.L_encoder(x_plm)

        # combined = torch.cat([h_struct, h_sem], dim=1)
        # h_node = self.fusion(combined)
        # return self.dropout(h_struct),self.dropout(h_sem)
        return h_struct, h_sem


class LabelAwareMoE(nn.Module):
    def __init__(self, GNN, input_dim, llm_dim, hidden_dim, out_channels, proj_dim, num_layers, dropout,
                 bottleneck_dim=None,

                 n_heads=4, activation=None, input_drop=0.0, attn_drop=0.0,
                 edge_drop=0.0, use_attn_dst=True, use_symmetric_norm=False,
                 group=1, input_norm=False, use_pred=False, pretrain=False,
                 label_embedding=None, use_pretrained_labels=False,
                 **kwargs):
        super(LabelAwareMoE, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_labels = out_channels
        # self.num_experts = num_experts
        self.scale = self.hidden_dim ** 0.5
        self.gnn_type = determine_gnn_type_by_module_path(GNN)
        self.use_pretrained_labels = use_pretrained_labels
        if self.gnn_type == 'revgat':
            self.gnn_out_dim = hidden_dim * n_heads
        else:
            self.gnn_out_dim = hidden_dim

        self.node_encoder = DualStreamNodeEncoder(GNN, input_dim, llm_dim, hidden_dim, out_channels, proj_dim,
                                                  num_layers, dropout, bottleneck_dim=None,
                                                  n_heads=n_heads, activation=activation, input_drop=input_drop,
                                                  attn_drop=attn_drop,
                                                  edge_drop=edge_drop, use_attn_dst=use_attn_dst,
                                                  use_symmetric_norm=use_symmetric_norm,
                                                  group=group, input_norm=input_norm, use_pred=use_pred,
                                                  pretrain=pretrain,
                                                  **kwargs)
        self.expert_structure = nn.Sequential(
            nn.Linear(self.gnn_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5)
        )


        self.expert_semantic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        if label_embedding is not None:
            self.label_embeddings=self.load_label_embedding(label_embedding)
            self.label_encoder = nn.Sequential(
                nn.Linear(label_embedding.shape[1], hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
            self.use_pretrained_labels = True
        else:
            self.label_embeddings = nn.Parameter(torch.Tensor(out_channels, hidden_dim))
            nn.init.xavier_uniform_(self.label_embeddings)


        # Label-Specific Router
        self.router_matrix = nn.Parameter(torch.Tensor(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.router_matrix)


        self.output_bias = nn.Parameter(torch.zeros(out_channels))

    def load_label_embedding(self, label_embeddings):
        embed = torch.nn.Embedding(label_embeddings.size(0), label_embeddings.size(1))
        embed.weight = torch.nn.Parameter(label_embeddings)
        return embed
    def forward(self, data):
        """
        x_struct: [Batch, Hidden]
        x_sem:    [Batch, Hidden]
        """

        # Unpack data
        x_w2v, x_plm, edge_index = data['feature'], data['LM_feature'], data['graph']

        # H_g: [Batch, Hidden_Dim]
        h_struct, h_sem = self.node_encoder(x_w2v, x_plm, edge_index)
        # -------------------------------------------------

        # [Batch, Hidden] -> [Batch, 1, Hidden]
        h_struct = self.expert_structure(h_struct).unsqueeze(1)
        h_sem = self.expert_semantic(h_sem).unsqueeze(1)
        # h_struct=h_struct.unsqueeze(1)
        # h_sem=h_sem.unsqueeze(1)
        # [Batch, Num_Experts, Hidden]
        # Experts = [Structure, Semantic]
        expert_outputs = torch.cat([h_struct, h_sem], dim=1)
        # -------------------------------------------------
        # Label-Specific Gating

        # Label Embeddings: [Num_Labels, Hidden]
        # Expert Outputs:   [Batch, Num_Experts, Hidden]

        # Attention Scores
        # Score = Label @ W @ Expert^T
        # [Num_Labels, Hidden] @ [Hidden, Hidden] -> [Num_Labels, Hidden]
        if self.use_pretrained_labels:
            label_embeds = self.label_encoder(self.label_embeddings.weight.data)
        else:
            label_embeds=self.label_embeddings
        label_query = torch.mm(label_embeds, self.router_matrix)
        # [Batch, Num_Experts, Hidden] -> [Batch, Hidden, Num_Experts]
        expert_key = expert_outputs.permute(0, 2, 1)

        # Attention: [Batch, Num_Labels, Num_Experts]
        # attention_logits = torch.matmul(label_query, expert_key)
        attention_logits = torch.einsum('lh,bhe->ble', label_query, expert_key) / self.scale

        routing_weights = F.softmax(attention_logits, dim=-1)

        # -------------------------------------------------

        # routing_weights: [Batch, Num_Labels, Num_Experts]
        # expert_outputs:  [Batch, Num_Experts, Hidden]
        # =================================================================

        # (Expert * Weight).sum -> Feature; Feature * Label -> Logits
        # [Batch, Num_Labels, Num_Experts, Hidden]

        # Expert * Label -> PreLogits; PreLogits * Weight -> Logits
        # [Batch, Num_Experts, Num_Labels]

        # expert_outputs: [Batch, Num_Experts, Hidden]
        # label_embeds.t(): [Hidden, Num_Labels]
        # Result: [Batch, Num_Experts, Num_Labels]
        expert_logits_per_label = torch.matmul(expert_outputs, label_embeds.t())


        # routing_weights: [Batch, Num_Labels, Num_Experts]
        # -> transpose -> [Batch, Num_Experts, Num_Labels]
        routing_weights_t = routing_weights.transpose(1, 2)


        # Element-wise multiply: [Batch, Num_Experts, Num_Labels]
        # Sum over experts (dim 1): -> [Batch, Num_Labels]
        weighted_logits = (expert_logits_per_label * routing_weights_t).sum(dim=1)

        logits = weighted_logits + self.output_bias

        return logits, expert_outputs, routing_weights
        '''
        # [Batch, 1, Num_Experts, Hidden]
        expert_outputs_expanded = expert_outputs.unsqueeze(1)

        # [Batch, Num_Labels, Num_Experts, 1]
        routing_weights_expanded = routing_weights.unsqueeze(-1)

        # Weighted Sum:
        # Sum over experts dim -> [Batch, Num_Labels, Hidden]
        label_specific_features = (expert_outputs_expanded * routing_weights_expanded).sum(dim=2)

        # -------------------------------------------------
        # [Batch, Num_Labels, Hidden] * [Num_Labels, Hidden] -> [Batch, Num_Labels]

        logits = (label_specific_features * label_embeds.unsqueeze(0)).sum(dim=-1)
        logits = logits + self.output_bias

        return logits, expert_outputs, routing_weights
        '''