# Multi-label Classification on Text-Attribute Graphs: Feature-Label Alignment Pseudocode
# Goal: Improve label separability by aligning feature representations with label representations
# (especially effective when categories overlap or are semantically similar).

# Inputs:
#   X: [N, F]  Node features (encoded text features or raw attributes)
#   A: Adjacency or graph structure (optional)
#   Y: [N, M]  Multi-label binary matrix (0/1)
# Outputs:
#   logits: [N, M] -> Used for multi-label BCE prediction

# High-level Core Logic:
# 1) Use a GNN/Encoder to extract node representations: H = Encoder(X, A) -> [N, D]
# 2) Learn a trainable label embedding for each class: L = [M, D] (or encode from label descriptions)
# 3) Use an alignment loss (Contrastive / InfoNCE) to pull node representations closer to their
#    positive label embeddings and push them away from negative label embeddings.
# 4) Final prediction uses a dot product or cross-attention: logits = H_proj @ L_proj.T
# 5) Total Loss = BCEWithLogitsLoss + lambda_align * AlignLoss + lambda_reg * RegLoss

# Pseudocode Implementation (Structure + Training Loop)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------- Module Define ---------------------------
class FeatureEncoder(nn.Module):
    """
    Node Feature Encoder: Can be a simple MLP or a GNN (GCN/GAT)
    Input X: [N, F]
    Output H: [N, D]
    """

    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x, adj=None):
        return self.net(x)


class LabelEncoder(nn.Module):
    """
    Label Encoder: Two common approaches
       - Learnable Embeddings: A unique trainable vector for each label [M, D]
       - Text Encoder: If label descriptions are available (e.g., "machine learning"),
         use a text encoder to generate the embeddings.
    """

    def __init__(self, llm_dim, hidden_dim):
        super().__init__()


        self.proj = nn.Linear(llm_dim, hidden_dim)
        self.label_emb = None

    def forward(self, label_descs=None):
        # label_descs: list or batch of label strings -> text_encoder -> [M, out_dim]
        # txt_feats = self.text_encoder(label_descs)  # return [M, out_dim]
        return self.proj(label_descs)  # -> [M, D]


class ProjectionHead(nn.Module):
    """Projection Head: Projects node features and label embeddings into the same shared alignment space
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


# Optional Cross-attention Module (label-as-query, attending to nodes)
class LabelAttentionLayer(nn.Module):
    """Uses label embeddings as queries to attend to node representations,
    resulting in label-conditioned logits.
    - queries: L [M, D]
    - keys/values: H [N, D]
    Output: attn_scores: [N, M] or [M, N] (transpose as needed)
    """

    def __init__(self, d_model):
        super().__init__()
        self.scale = d_model ** -0.5
        self.to_q = nn.Linear(d_model, d_model)
        self.to_k = nn.Linear(d_model, d_model)
        self.to_v = nn.Linear(d_model, d_model)

    def forward(self, H, L):
        # H: [N, D], L: [M, D]
        Q = self.to_q(L)  # [M, D]
        K = self.to_k(H)  # [N, D]
        V = self.to_v(H)  # [N, D]
        # scores: [M, N]
        scores = torch.matmul(Q, K.transpose(0, 1)) * self.scale
        attn = torch.softmax(scores, dim=-1)  # [M, N]
        # label-conditioned summary: [M, D]
        summary = torch.matmul(attn, V)  # [M, D]
        return scores.transpose(0, 1)  # -> [N, M]


# --------------------------- Main Model Wrapper ---------------------------
class AlignMultiLabelModel(nn.Module):
    def __init__(self, feature_encoder, llm_dim, hidden_dim, proj_dim):
        """
        label_trainable: If True, label embeddings will be trainable parameters (fine-tunable).
                         If False, embeddings are registered as buffers (frozen).
        Returns:
            logits = Hp @ Lp.T * logit_scale (Used for BCEWithLogitsLoss)
            Hp (Node projection; do not double-normalize. Specify if normalization is intended for the loss.)
            Lp (Label projection)
        """
        super().__init__()
        self.encoder = feature_encoder
        self.label_encoder = LabelEncoder(llm_dim, hidden_dim)
        self.node_proj = ProjectionHead(hidden_dim, proj_dim)
        self.label_proj = ProjectionHead(hidden_dim, proj_dim)
        # self.logit_scale = nn.Parameter(torch.tensor(1.0 / 0.07))
        # self.label_attn = LabelAttentionLayer(proj_dim)

    def forward(self, X, A=None, label_descs=None, label_trainable=False, feature_fuse=False):
        if label_trainable:
            # make it a parameter so optimizer will update it
            self.label_emb = nn.Parameter(label_descs.clone())  # requires_grad defaults to True
        else:
            # register buffer -> not a parameter, won't be trained
            # we keep the raw embedding (in llm_dim); we will project it in forward or precompute projected buffer
            self.register_buffer("label_emb", label_descs.clone())
        logits, H = self.encoder(X, A)  # [N, H]
        L = self.label_encoder(label_descs)  # [M, H]
        Hp = self.node_proj(H)  # [N, D]
        Lp = self.label_proj(L)  # [M, D]

        # logits: dot product -> [N, M]
        # logits_align = torch.matmul(Hp, Lp.transpose(0, 1)) # [N, M]

        # optionally, combine with label-attention logits
        # attn_logits = self.label_attn(Hp, Lp)  # [N, M]
        # logits = logits + attn_logits

        return logits, Hp, Lp
