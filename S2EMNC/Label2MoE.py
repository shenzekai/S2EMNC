import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import determine_gnn_type_by_module_path


# Dual-Stream Encoder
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
        elif self.gnn_type == 'revgat':
            print("Using RevGAT as GNN encoder.")
            self.G_encoder = GNN(in_feats=llm_dim, n_classes=self.out_channels, n_hidden=self.hidden_dim,
                                 n_layers=self.num_layers, n_heads=self.n_heads, activation=self.activation,
                                 dropout=self.dropout, input_drop=self.input_drop, attn_drop=self.attn_drop,
                                 edge_drop=self.edge_drop, use_attn_dst=self.use_attn_dst,
                                 use_symmetric_norm=self.use_symmetric_norm, group=self.group,
                                 input_norm=self.input_norm, use_pred=self.use_pred)
            gnn_out_dim = hidden_dim * n_heads
        else:
            raise ValueError(f"Unsupported GNN type: {self.gnn_type}")

        self.L_encoder = nn.Sequential(
                nn.Linear(llm_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
        )

        self.fusion = nn.Linear(gnn_out_dim * 2, hidden_dim)

    def forward(self, x_str, x_sem, graph):
        if self.gnn_type == 'gcn' or self.gnn_type == 'sage' or self.gnn_type == 'mlp':
            _, h_struct = self.G_encoder(x_str, graph)
        else:
            _, h_struct = self.G_encoder(graph, x_str)
        h_sem=self.L_encoder(x_sem)
        return h_struct, h_sem


class LabelAwareMoE(nn.Module):
    def __init__(self, GNN, input_dim, llm_dim, hidden_dim, out_channels, proj_dim, num_layers, dropout,
                 bottleneck_dim=None, num_experts=4, k=2,
                 n_heads=4, activation=None, input_drop=0.0, attn_drop=0.0,
                 edge_drop=0.0, use_attn_dst=True, use_symmetric_norm=False,
                 group=1, input_norm=False, use_pred=False, pretrain=False,
                 label_embedding=None,
                 **kwargs):
        super(LabelAwareMoE, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_labels = out_channels
        self.num_experts = num_experts
        self.scale = self.hidden_dim ** 0.5
        self.gnn_type = determine_gnn_type_by_module_path(GNN)
        self.use_pretrained_labels = False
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
        # Label Embeddings
        if label_embedding is not None:
            self.label_embeddings=label_embedding
            self.label_encoder = nn.Sequential(
                nn.Linear(llm_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
            self.use_pretrained_labels = True
        else:
            self.label_embeddings = nn.Parameter(torch.Tensor(out_channels, hidden_dim))
            nn.init.xavier_uniform_(self.label_embeddings)


        # Label-aware Router
        self.router_matrix = nn.Parameter(torch.Tensor(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.router_matrix)


        self.output_bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, data):
        """
        x_struct: [Batch, Hidden]
        x_sem:    [Batch, Hidden]
        """

        # Unpack data
        x_str, x_sem, edge_index = data['feature'], data['LM_feature'], data['graph']

        h_struct, h_sem = self.node_encoder(x_str, x_sem, edge_index)

        h_struct = self.expert_structure(h_struct).unsqueeze(1)
        h_sem = self.expert_semantic(h_sem).unsqueeze(1)

        expert_outputs = torch.cat([h_struct, h_sem], dim=1)

        if self.use_pretrained_labels:
            label_embeds = self.label_encoder(self.label_embeddings)
        else:
            label_embeds=self.label_embeddings
        label_query = torch.mm(label_embeds, self.router_matrix)
        # [Batch, Num_Experts, Hidden] -> [Batch, Hidden, Num_Experts]
        expert_key = expert_outputs.permute(0, 2, 1)

        attention_logits = torch.einsum('lh,bhe->ble', label_query, expert_key) / self.scale
        routing_weights = F.softmax(attention_logits, dim=-1)
        expert_logits_per_label = torch.matmul(expert_outputs, label_embeds.t())
        routing_weights_t = routing_weights.transpose(1, 2)
        weighted_logits = (expert_logits_per_label * routing_weights_t).sum(dim=1)
        logits = weighted_logits + self.output_bias

        return logits, expert_outputs, routing_weights
