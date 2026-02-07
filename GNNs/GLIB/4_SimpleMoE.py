import torch
import torch.nn as nn
import torch.nn.functional as F



class Expert(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
            nn.LayerNorm(out_dim)  # keep outputs normalized-ish
        )
    def forward(self, x):
        return self.net(x)

class MoE(nn.Module):
    """
    Simple Mixture-of-Experts for node-level fusion.
    - experts_spec: list of strings, each 'graph'|'text'|'fusion' specifying expert input
    - in_dims: dict with 'graph' and 'text' dims (e.g. both hidden_dim)
    - out_dim: desired expert output dim (e.g. hidden_dim)
    """
    def __init__(self, experts_spec, in_dims, out_dim, top_k=2, use_sparse=False, expert_hidden=256, aux_classifier=False, n_classes=None):
        super().__init__()
        self.experts_spec = experts_spec
        self.E = len(experts_spec)
        self.top_k = top_k
        self.use_sparse = use_sparse  # if True, route only top_k experts (sparse); else dense
        self.out_dim = out_dim
        self.experts = nn.ModuleList()
        for spec in experts_spec:
            if spec == 'graph':
                in_dim = in_dims['graph']
            elif spec == 'text':
                in_dim = in_dims['text']
            elif spec == 'fusion':
                in_dim = in_dims['graph'] + in_dims['text']
            else:
                raise ValueError(spec)
            self.experts.append(Expert(in_dim, out_dim, hidden=expert_hidden))
        # gating network: input is concat([h_text, h_graph])
        gate_in = in_dims['graph'] + in_dims['text']
        self.gate = nn.Sequential(
            nn.Linear(gate_in, gate_in // 2),
            nn.ReLU(),
            nn.Linear(gate_in // 2, self.E)
        )
        # optional per-expert auxiliary classifiers (help experts learn)
        self.aux_classifier = aux_classifier
        if aux_classifier:
            assert n_classes is not None
            self.aux_heads = nn.ModuleList([nn.Linear(out_dim, n_classes) for _ in range(self.E)])
        # initialize gate last layer to zeros to start near-uniform
        nn.init.constant_(self.gate[-1].weight, 0.0)
        nn.init.constant_(self.gate[-1].bias, 0.0)

    def forward(self, h_graph, h_text, topk=None, return_aux=False):
        """
        h_graph: [N, Dg]
        h_text: [N, Dt]
        returns:
            h_moe: [N, out_dim]
            aux: dict with keys 'load', 'importance', 'expert_probs', 'expert_logits', 'aux_preds' (if enabled)
        """
        if topk is None:
            topk = self.top_k
        N = h_graph.size(0)
        device = h_graph.device
        gate_input = torch.cat([h_text, h_graph], dim=1)  # [N, Dg+Dt]
        gate_logits = self.gate(gate_input)  # [N, E]
        gate_probs = F.softmax(gate_logits, dim=1)  # dense probabilities

        # Option A: dense mixture (weighted sum of all experts' outputs)
        # construct inputs per expert type
        expert_inputs = []
        for spec in self.experts_spec:
            if spec == 'graph':
                expert_inputs.append(h_graph)
            elif spec == 'text':
                expert_inputs.append(h_text)
            elif spec == 'fusion':
                expert_inputs.append(torch.cat([h_text, h_graph], dim=1))
        # compute all expert outputs
        # experts_out: [E, N, out_dim]
        experts_out = []
        for e, ex in enumerate(self.experts):
            experts_out.append(ex(expert_inputs[e]).unsqueeze(0))
        experts_out = torch.cat(experts_out, dim=0)  # [E, N, out_dim]

        # gate_probs: [N, E] -> transpose to [E, N, 1]
        weights = gate_probs.transpose(0, 1).unsqueeze(2)  # [E, N, 1]
        # weighted sum
        h_moe = torch.sum(weights * experts_out, dim=0)  # [N, out_dim]

        aux = {}
        # compute load balancing statistics (GShard importance)
        # importance = sum over tokens of gate_probs per expert
        # importance = gate_probs.sum(dim=0)  # [E]
        # load = sum over tokens of dispatched tokens (for sparse topk we'd do dispatch counts). For dense, importance ~ load
        # load = importance

        aux['importance'] = gate_probs
        aux['load'] = gate_probs
        aux['expert_probs'] = gate_probs
        aux['expert_logits'] = gate_logits

        if self.aux_classifier:
            aux_preds = []
            for e, head in enumerate(self.aux_heads):
                # head expects [N, out_dim] -> returns [N, n_classes]
                pred = head(experts_out[e])  # experts_out[e] is [N, out_dim]
                aux_preds.append(pred)
            aux['aux_preds'] = aux_preds

        return h_moe, aux

    @staticmethod
    def load_balance_loss(importance, num_tokens, eps=1e-9):
        """
        importance: [E] sum of gate probs per expert
        num_tokens: scalar N
        GShard-style loss: E * sum((importance / num_tokens)^2)
        """
        importance=importance.sum(dim=0)  # [E]
        E = importance.numel()
        p = importance / (num_tokens + eps)  # probability mass per expert
        loss = E * torch.sum(p * p)
        return loss



# --------------------------- Main Model Wrapper ---------------------------
class GraphLMIB(nn.Module):
    def __init__(self, GNN, input_dim, llm_dim, hidden_dim, out_channels, proj_dim, num_layers, dropout,
                 bottleneck_dim=None, ib_mode='conditional',
                 n_heads=4, activation=None, input_drop=0.0, attn_drop=0.0,
                 edge_drop=0.0, use_attn_dst=True, use_symmetric_norm=False,
                 group=1, input_norm=False, use_pred=False,
                 # MoE specific
                 experts_spec=None, moe_top_k=0, moe_aux=False, moe_expert_hidden=256,
                 **kwargs):
        """
        Patching MoE directly into the original GraphLMIB:
        - experts_spec: List, e.g., ['graph', 'text', 'fusion', 'fusion']
        - moe_top_k: 0 for dense; >0 keeps the top_k probabilities per node and renormalizes (sparse approximation)
        - moe_aux: Whether to enable auxiliary classification heads for experts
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
        # self.L_encoder = nn.Sequential(
        #         nn.Linear(llm_dim, hidden_dim),
        #         nn.ReLU(),
        #         nn.Dropout(dropout),
        #         nn.Linear(hidden_dim, hidden_dim)
        # )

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

        # ---  MoE replaces gate_net ---
        experts_spec = experts_spec or ['graph', 'text', 'fusion', 'fusion']
        self.moe = MoE(experts_spec=experts_spec, in_dims={'graph': hidden_dim, 'text': hidden_dim}, out_dim=hidden_dim,
                       top_k=moe_top_k, expert_hidden=moe_expert_hidden, aux_classifier=moe_aux,
                       n_classes=self.out_channels)

        # self._init_gate_weights()


        self.classifier = nn.Linear(gnn_out_dim, out_channels)

        # learnable scale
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

        # feat_L=self.L_encoder(LM_feature)


        h_graph = self.proj_graph(feat_G)
        h_text = self.proj_text(feat_L)
        h_graph = F.normalize(h_graph, p=2, dim=1) * torch.clamp(self.graph_scale, min=1e-6)
        h_text = F.normalize(h_text, p=2, dim=1) * torch.clamp(self.text_scale, min=1e-6)



        #  MoE fusion
        h_moe, moe_aux = self.moe(h_graph, h_text)

        #  residual skip
        h_fused = h_moe + 0.1 * h_graph + 0.1 * h_text


        logits_fuse = self.classifier(h_fused)


        gate_probs = moe_aux['expert_probs']
        gate_entropy = -torch.sum(gate_probs * torch.log(gate_probs + 1e-9), dim=1).mean()
        # for key in moe_aux:
        #     print(f"MoE aux key: {key}, shape: {moe_aux[key].shape if isinstance(moe_aux[key], torch.Tensor) else 'N/A'}")
        return logits_fuse, gate_entropy, moe_aux


        # h_fused = w_text * h_text + w_graph * h_graph
        logits_fuse = w_text * logits_text + w_graph * logits_graph


        # logits_fuse = self.classifier(h_fused)


        entropy = -torch.sum(weights * torch.log(weights + 1e-8), dim=1).mean()
        # print(weights)
        return logits_fuse, entropy, weights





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

def compute_total_loss(logits, labels, gate_entropy, moe_aux, alpha=0.1, beta=0.01, gamma=0.1):
    """
    logits: [N, C]
    labels: [N, C] (multi-label)
    moe_aux: Includes 'importance' (E,), 'expert_probs' [N, E], and optional 'aux_preds' list
    Returns: total_loss, stats_dict
    """
    bce = nn.BCEWithLogitsLoss()
    L_task = bce(logits, labels)


    N = labels.size(0)
    importance = moe_aux['importance'] # [E]
    importance_norm = importance / importance.sum()
    L_load = MoE.load_balance_loss(importance, num_tokens=N)


    L_gate_ent = gate_entropy


    L_expert_aux = torch.tensor(0.0, device=logits.device)
    if 'aux_preds' in moe_aux:
        aux_preds = moe_aux['aux_preds']
        for p in aux_preds:
            L_expert_aux = L_expert_aux + bce(p, labels)
            L_expert_aux = L_expert_aux / len(aux_preds)


    total = L_task + alpha * L_load + beta * L_gate_ent + gamma * L_expert_aux
    stats = {
    'L_task': L_task.detach().cpu().item(),
    'L_load': L_load.detach().cpu().item(),
    'importance_norm': importance_norm.detach().cpu().numpy(),
    'L_gate_ent': L_gate_ent.detach().cpu().item(),
    'L_expert_aux': L_expert_aux.detach().cpu().item() if isinstance(L_expert_aux, torch.Tensor) else float(L_expert_aux)
    }
    return total, stats