import torch
import torch.nn as nn
import torch.nn.functional as F
from core.utils import determine_gnn_type_by_module_path
from core.loss import ASLWithCardinalityAdaptive, AsymmetricLossSampleWise


# ==========================================
# Dual-Stream Encoder
# ==========================================
class DualStreamNodeEncoder(nn.Module):
    def __init__(self, GNN, input_dim, hidden_dim, out_channels, proj_dim, num_layers, dropout,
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
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
        )
        self.fusion = nn.Linear(gnn_out_dim * 2, hidden_dim)
        # self.dropout = nn.Dropout(0.2)

    def forward(self, x_w2v, graph):
        if self.gnn_type == 'gcn' or self.gnn_type == 'sage' or self.gnn_type == 'mlp':
            _, h_struct = self.G_encoder(x_w2v, graph)
            # _, h_sem = self.L_encoder(x_plm, graph)
        else:
            _, h_struct = self.G_encoder(graph, x_w2v)
            # _, h_sem = self.L_encoder(graph, x_plm)
        h_sem=self.L_encoder(x_w2v)
        # combined = torch.cat([h_struct, h_sem], dim=1)
        # h_node = self.fusion(combined)
        # return self.dropout(h_struct),self.dropout(h_sem)
        return h_struct, h_sem


class LabelAwareMoE(nn.Module):
    def __init__(self, GNN, input_dim, hidden_dim, out_channels, proj_dim, num_layers, dropout,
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
        self.node_encoder = DualStreamNodeEncoder(GNN, input_dim, hidden_dim, out_channels, proj_dim,
                                                  num_layers, dropout, bottleneck_dim=None,
                                                  # RevGAT 特定参数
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
            self.label_embeddings=label_embedding
            self.label_encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
            self.use_pretrained_labels = True
        else:
            self.label_embeddings = nn.Parameter(torch.Tensor(out_channels, hidden_dim))
            nn.init.xavier_uniform_(self.label_embeddings)


        # Label-Specific Router
        # Map Label Embeddings to the Expert weight space
        # We use a Bilinear Attention mechanism
        self.router_matrix = nn.Parameter(torch.Tensor(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.router_matrix)

        # Final Classifier
        # No large classification head is needed here because the features are already Label-Specific
        # Requires only a simple dot product or linear mapping
        self.output_bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, data):
        """
        x_struct: [Batch, Hidden]
        x_sem:    [Batch, Hidden]
        """

        # Unpack data
        x_w2v,  edge_index = data['feature'], data['graph']

        # H_g: [Batch, Hidden_Dim]
        h_struct, h_sem = self.node_encoder(x_w2v, edge_index)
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
            label_embeds = self.label_encoder(self.label_embeddings)
        else:
            label_embeds=self.label_embeddings
        label_query = torch.mm(label_embeds, self.router_matrix)
        # [Batch, Num_Experts, Hidden] -> [Batch, Hidden, Num_Experts]
        expert_key = expert_outputs.permute(0, 2, 1)

        # Attention: [Batch, Num_Labels, Num_Experts]
        # attention_logits = torch.matmul(label_query, expert_key)
        attention_logits = torch.einsum('lh,bhe->ble', label_query, expert_key) / self.scale
        # Softmax over experts
        routing_weights = F.softmax(attention_logits, dim=-1)

        # -------------------------------------------------
        # routing_weights: [Batch, Num_Labels, Num_Experts]
        # expert_outputs:  [Batch, Num_Experts, Hidden]
        # =================================================================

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
        # Feature @ Label_Embedding.T
        # [Batch, Num_Labels, Hidden] * [Num_Labels, Hidden] -> [Batch, Num_Labels]

        logits = (label_specific_features * label_embeds.unsqueeze(0)).sum(dim=-1)
        logits = logits + self.output_bias

        return logits, expert_outputs, routing_weights
        '''



class TAGMultiLabelLoss(nn.Module):
    def __init__(self,
                 alpha=1.0,
                 beta=0.1,
                 gamma=0.01,
                 warmup_epochs=5,
                 decay_epochs=0):
        """
        alpha: Primary loss weight (usually 1.0)
        target_beta: Target value for orthogonality loss after warm-up
        target_gamma: Target value for routing entropy loss after warm-up
        warmup_epochs: Linearly increase from 0 to target within the first warmup_epochs
        decay_epochs: Number of epochs to linearly decay back to 0 after warm-up completes.
                      If 0, no decay is applied (maintains target value).
        """
        super(TAGMultiLabelLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.warmup_epochs = int(warmup_epochs)
        self.decay_epochs = int(decay_epochs)
        if self.alpha > 1.0:
            self.cls_loss = ASLWithCardinalityAdaptive(gamma_neg=self.alpha,gamma_pos=1.0,
                                                       adaptive_max_mode='batch_percentile')
            # self.cls_loss = AsymmetricLossSampleWise(gamma_neg=self.gamma, gamma_pos=0.0, clip=0.1)
            self.alpha = 1.0
        else:
            self.cls_loss = nn.BCEWithLogitsLoss(reduction='mean')

    def _sched_scale(self, epoch, target):
        # epoch: 0-based index (int)
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            # linear warm-up from 0 -> target
            return float(epoch) / float(max(1, self.warmup_epochs)) * target
        # after warm-up
        if self.decay_epochs <= 0:
            return float(target)
        # linear decay over decay_epochs
        t = epoch - self.warmup_epochs
        if t >= self.decay_epochs:
            return 0.0
        # decay from target -> 0 linearly
        return target * (1.0 - float(t) / float(self.decay_epochs))

    def forward(self, logits, targets, expert_outputs, routing_weights, epoch):
        """
        logits: [Batch, Num_Labels]
        targets: [Batch, Num_Labels]
        expert_outputs: [Batch, Num_Experts, Hidden_Dim]
        routing_weights: [Batch, Num_Labels, Num_Experts]
        """

        # 1. Main Classification Loss (BCE)
        loss_cls = self.cls_loss(logits, targets)

        # 2. Orthogonality Loss
        exp1 = expert_outputs[:, 0, :]
        exp1 = F.normalize(exp1, dim=1)  # L2

        exp2 = expert_outputs[:, 1, :]
        exp2 = F.normalize(exp2, dim=1)


        cosine_sim = torch.sum(exp1 * exp2, dim=1) ** 2
        loss_orth = torch.mean(cosine_sim)

        # 3. Routing Entropy Loss
        # routing_weights: [Batch, Num_Labels, Num_Experts]


        entropy = -torch.sum(routing_weights * torch.log(routing_weights + 1e-8), dim=-1)
        loss_entropy = torch.mean(entropy)


        # beta = self._sched_scale(epoch, self.beta)
        # gamma = self._sched_scale(epoch, self.gamma)

        # beta_t = torch.tensor(beta, device=loss_cls.device, dtype=loss_cls.dtype)
        # gamma_t = torch.tensor(gamma, device=loss_cls.device, dtype=loss_cls.dtype)
        # if epoch%10==0:
        #     print(f"Epoch {epoch}: beta={beta:.4f}, gamma={gamma:.4f}")

        # total_loss = self.alpha * loss_cls + beta_t * loss_orth + gamma_t * loss_entropy
        total_loss = self.alpha * loss_cls + self.beta * loss_orth + self.gamma * loss_entropy
        return total_loss, {
            "loss_cls": loss_cls.item(),
            "loss_orth": loss_orth.item(),
            "loss_entropy": loss_entropy.item()
        }
