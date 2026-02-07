import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class AsymmetricLoss(nn.Module):
    def __init__(
            self,
            gamma_pos=0.0,
            gamma_neg=4.0,
            clip=0.05,
            eps=1e-8,
            reduction="mean",
    ):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.eps = eps
        self.reduction = reduction

    def forward(self, logits, targets):
        prob = torch.sigmoid(logits)
        prob = torch.clamp(prob, self.eps, 1 - self.eps)

        pos_loss = targets * torch.log(prob)
        neg_loss = (1 - targets) * torch.log(1 - prob)

        if self.clip and self.clip > 0:
            neg_loss = torch.log(
                torch.clamp(1 - prob + self.clip, max=1)
            ) * (1 - targets)

        loss = pos_loss + neg_loss

        pt = prob * targets + (1 - prob) * (1 - targets)
        gamma = self.gamma_pos * targets + self.gamma_neg * (1 - targets)

        loss *= (1 - pt) ** gamma
        loss = -loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class AsymmetricLossSampleWise(nn.Module):
    """
    Sample-wise Asymmetric Loss (for multi-label classification)

    Returns:
        loss_per_sample: Tensor [N]
    """

    def __init__(
            self,
            gamma_pos=0.0,
            gamma_neg=4.0,
            clip=0.05,
            eps=1e-8
    ):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.eps = eps

    def forward(self, logits, targets):
        """
        logits:  [N, C]
        targets: [N, C] (0/1)
        """
        targets = targets.float()
        probs = torch.sigmoid(logits)
        probs_neg = 1 - probs
        # ---- asymmetric clipping (only for negatives) ----
        if self.clip is not None and self.clip > 0:
            probs_neg = (probs_neg + float(self.clip)).clamp(max=1.0)
        # else:
        #     probs_neg = probs

        # ---- positive loss ----
        pos_loss = targets * torch.log(probs.clamp(min=self.eps))
        if self.gamma_pos > 0:
            pos_loss *= (1 - probs) ** self.gamma_pos

        # ---- negative loss ----
        neg_loss = (1 - targets) * torch.log(probs_neg.clamp(min=self.eps))
        if self.gamma_neg > 0:
            neg_loss *= probs ** self.gamma_neg

        # ---- label-wise loss ----
        loss = -(pos_loss + neg_loss)  # [N, C]

        # ---- sample-wise aggregation ----
        loss_per_sample = loss.sum(dim=1)  # [N]
        return loss_per_sample



class ASLWithCardinalityAdaptive(nn.Module):
    """
    ASL + adaptive cardinality weighting.

    Modes for adaptive_max_mode:
      - 'fixed': use provided max_cardinality (original behavior)
      - 'batch_max': max over label_count in current batch
      - 'batch_percentile': percentile (e.g. 0.95) of label_count in batch
      - 'ema': exponential moving average of batch_max (momentum)
      - 'soft_log': use soft transform w(k) = 1 + alpha * log1p(k)  (no hard cap)
    Note: for 'ema', the buffer `ema_max` is updated only in training mode.
    """

    def __init__(self,
                 gamma_neg=4.0,
                 gamma_pos=0.0,
                 clip=0.05,
                 cardinality_alpha=0.1,
                 max_cardinality=3.0,
                 adaptive_max_mode='soft_log',  # 'fixed'|'batch_max'|'batch_percentile'|'ema'|'soft_log'
                 percentile=0.95,
                 ema_momentum=0.9,
                 ddp_sync_ema=False,
                 normalize='by_num_positives',
                 reduction='mean'):
        super().__init__()
        from math import isfinite
        self.asl = AsymmetricLossSampleWise(gamma_pos=gamma_pos,
                                            gamma_neg=gamma_neg,
                                            clip=clip)
        self.alpha = float(cardinality_alpha)
        self.max_card = float(max_cardinality)
        assert adaptive_max_mode in (None, 'fixed', 'batch_max', 'batch_percentile', 'ema', 'soft_log')
        self.adaptive_max_mode = adaptive_max_mode
        self.percentile = float(percentile)
        self.ema_momentum = float(ema_momentum)
        self.ddp_sync_ema = bool(ddp_sync_ema)
        self.normalize = normalize
        assert normalize in (None, 'by_num_classes', 'by_num_positives')
        assert reduction in ('none', 'mean', 'sum')
        self.reduction = reduction

        # buffer to keep EMA of max cardinality
        self.register_buffer('ema_max', torch.tensor(float(self.max_card), dtype=torch.float32))

    def _compute_batch_cap(self, label_count):
        """
        label_count: tensor [N] float on proper device
        returns: scalar float cap (already clamped >=1)
        """
        device = label_count.device
        if self.adaptive_max_mode == 'fixed':
            cap = float(self.max_card)
        elif self.adaptive_max_mode == 'batch_max':
            cap = float(label_count.max().item()) if label_count.numel() > 0 else float(self.max_card)
        elif self.adaptive_max_mode == 'batch_percentile':
            # convert to cpu numpy for percentile if small overhead acceptable
            # arr = label_count.detach().cpu().numpy()
            if label_count.numel() == 0:
                cap = float(self.max_card)
            else:
                with torch.no_grad():
                    # torch.quantile's q is in [0,1]
                    q = float(self.percentile)
                    cap_t = torch.quantile(label_count, q)
                    cap = float(cap_t.item())
                # cap = float(np.percentile(arr, 100.0 * self.percentile))
        elif self.adaptive_max_mode == 'ema':
            # use batch max but update EMA if training
            batch_max = float(label_count.max().item()) if label_count.numel() > 0 else float(self.max_card)
            if self.training:
                # optionally synchronize across processes for ddp consistency
                new_val = batch_max
                if self.ddp_sync_ema and torch.distributed.is_initialized():
                    # create tensor and all_reduce mean to sync across ranks
                    t = torch.tensor([batch_max], device=device, dtype=torch.float32)
                    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
                    t = t / torch.distributed.get_world_size()
                    new_val = float(t.item())
                # EMA update on buffer (no grad)
                momentum = float(self.ema_momentum)
                self.ema_max = (momentum * self.ema_max + (1.0 - momentum) * new_val).to(self.ema_max.device)
            cap = float(self.ema_max.item())
        elif self.adaptive_max_mode == 'soft_log':
            # not a cap; returns large number so downstream uses soft transform
            cap = float(self.max_card)
        else:
            cap = float(self.max_card)
        # ensure minimum 1.0 to avoid negative effects
        cap = max(1.0, float(cap))
        return cap

    def forward(self, logits, targets):
        device = logits.device
        dtype = logits.dtype
        N, C = logits.shape

        loss_per_sample = self.asl(logits, targets)  # [N]

        label_count = targets.to(device=device, dtype=torch.float32).sum(dim=1)  # [N]
        # compute adaptive cap/stat
        cap = self._compute_batch_cap(label_count)

        # optionally normalize per-sample loss
        if self.normalize == 'by_num_classes':
            denom = float(C)
            loss_per_sample = loss_per_sample / denom
        elif self.normalize == 'by_num_positives':
            denom = label_count.clamp(min=1.0).to(dtype)  # avoid div0
            loss_per_sample = loss_per_sample / denom

        # compute cardinality weight
        if self.adaptive_max_mode == 'soft_log':
            # use soft transform instead of hard clamp:
            # w(k) = 1 + alpha * log1p(k)
            kc = label_count.to(dtype)
            cardinality_weight = 1.0 + self.alpha * torch.log1p(kc)
        else:
            # hard clamp to cap and then linear rule: w(k)=1 + alpha * max(k-1,0)
            kc = label_count.clamp(max=cap)
            cardinality_weight = 1.0 + self.alpha * (kc - 1.0).clamp(min=0.0)

        cardinality_weight = cardinality_weight.to(device=device, dtype=dtype)
        weighted = loss_per_sample * cardinality_weight

        if self.reduction == 'none':
            return weighted
        elif self.reduction == 'mean':
            return weighted.mean()
        else:
            return weighted.sum()


# --------------------------- Alignment losses (InfoNCE multi-label) ---------------------------

def multi_label_info_nce(node_proj, label_proj, Y, tau=0.07, eps=1e-8):
    # node_proj: [N, D], label_proj: [M, D], Y: [N, M] (0/1)
    # assume node_proj and label_proj already L2-normalized (optional)
    S = torch.matmul(node_proj, label_proj.t()) / tau  # [N, M]
    expS = torch.exp(S)
    denom = expS.sum(dim=1, keepdim=True) + eps  # [N,1]

    pos_mask = (Y > 0).float()  # [N, M]
    pos_counts = pos_mask.sum(dim=1)  # [N]
    pos_counts = torch.clamp(pos_counts, min=1.0)  # avoid div0

    # probability per label per node
    prob = expS / denom  # [N, M]
    # loss per positive pair
    loss_pos = -torch.log(torch.clamp(prob, min=1e-12)) * pos_mask  # [N, M]
    loss_per_node = loss_pos.sum(dim=1) / pos_counts  # [N]
    return loss_per_node.mean()


def multi_pos_infonce_loss(H, L, Y, logit_scale=None, tau=None, already_normalized=False, eps=1e-8, ignore_no_pos=True):
    """
    H: [B, D] node proj (float tensor)
    L: [M, D] label proj (float tensor)
    Y: [B, M] 0/1 binary labels
    logit_scale: scalar tensor or float to multiply dot-product (preferred if model has learnable scale)
    tau: alternative scalar temperature (if provided, uses S = (H@L.T)/tau)
    already_normalized: True if H and L are already L2-normalized by model
    """
    # ensure same device
    device = H.device
    if not already_normalized:
        H = F.normalize(H, p=2, dim=1)
        L = F.normalize(L, p=2, dim=1)
    else:
        # still make local copies to avoid unexpected in-place ops
        H = H
        L = L

    # compute similarity / logits
    S = torch.matmul(H, L.t())  # [B, M]
    if logit_scale is not None:
        # logit_scale may be a torch.Parameter or float; ensure float tensor on device
        if isinstance(logit_scale, torch.Tensor):
            scale = logit_scale.to(device)
        else:
            scale = torch.tensor(float(logit_scale), device=device, dtype=S.dtype)
        S = S * scale
    elif tau is not None:
        S = S / float(tau)
    else:
        # default small scaling to avoid very small logits if desired (optional)
        pass

    # stable log-softmax
    logsumexp = torch.logsumexp(S, dim=1, keepdim=True)  # [B,1]
    log_prob = S - logsumexp  # [B, M]

    pos_mask = (Y > 0).to(S.dtype)  # [B, M]
    pos_counts = pos_mask.sum(dim=1)  # [B]

    if ignore_no_pos:
        has_pos = pos_counts > 0
    else:
        has_pos = torch.ones_like(pos_counts, dtype=torch.bool)
        pos_counts = pos_counts.clamp(min=1.0)

    # loss per sample
    loss_per_sample = -(log_prob * pos_mask).sum(dim=1) / (pos_counts + eps)  # [B]

    if has_pos.any():
        loss = loss_per_sample[has_pos].mean()
    else:
        loss = torch.tensor(0.0, device=device, dtype=H.dtype)

    return loss


class MultiLabelDistillLoss(nn.Module):
    """
    Multi-label distillation / label-smoothing loss (memory-friendly).
    - student_logits: Tensor [N, C] (raw logits from student)
    - target: either
        * Tensor [N, C] of teacher logits (real-valued)  OR
        * Tensor [N, C] of teacher probabilities in [0,1]
      The code auto-detects and applies sigmoid when needed.
    - smoothing: eps for label smoothing toward `prior`.
    - prior: scalar in [0,1] (default 0.5) to smooth towards.
    - temperature: T >= 1.0, applied to logits (both teacher logits and student logits).
    - reduction: 'mean' or 'sum' across classes when returning per-sample loss.
    Returns: Tensor [N] per-sample loss (same shape semantics as your single-label class)
    """

    def __init__(self, size, smoothing=0.0, prior=0.5, temperature=1.0, reduction='mean'):
        super().__init__()
        self.size = int(size)
        self.smoothing = float(smoothing)
        self.prior = float(prior)
        assert 0.0 <= self.prior <= 1.0
        self.temperature = float(temperature)
        self.reduction = reduction

    def forward(self, student_logits, target):
        """
        student_logits: [N, C] raw logits (student)
        target: [N, C] teacher logits or probabilities
        returns: [N] per-sample loss
        """
        assert student_logits.dim() == 2 and student_logits.size(1) == self.size
        N, C = student_logits.size()
        assert target.size(0) == N and target.size(1) == C

        # Detect whether target are probs in [0,1] or raw logits (likely outside [0,1])
        t = target
        if t.min() < 0.0 or t.max() > 1.0:
            # treat as logits -> convert to probabilities with temperature
            t = torch.sigmoid(t / self.temperature)
        else:
            # already probabilities in [0,1]
            if self.temperature != 1.0:
                # If user provided probs but still wants temperature, we apply a crude
                # "soften" via logit -> sigmoid(logit/T) trick:
                # compute logits = logit(p) then resigmoid with temperature
                eps = 1e-7
                logits = torch.log(t.clamp(eps, 1 - eps) / (1 - t.clamp(eps, 1 - eps)))
                t = torch.sigmoid(logits / self.temperature)

        # label smoothing toward prior (elementwise)
        if self.smoothing > 0.0:
            t = (1.0 - self.smoothing) * t + self.smoothing * self.prior

        # BCE with logits: numerically stable; pass student logits scaled by temperature
        # reduction='none' to keep per-element losses
        loss_per_element = F.binary_cross_entropy_with_logits(student_logits / self.temperature, t, reduction='none')

        if self.reduction == 'mean':
            loss_per_sample = loss_per_element.mean(dim=1)  # average over classes
        elif self.reduction == 'sum':
            loss_per_sample = loss_per_element.sum(dim=1)
        else:
            raise ValueError("reduction must be 'mean' or 'sum'")
        # print(loss_per_sample.shape)
        return loss_per_sample


# --- Specialized loss function (important!) ---
def gating_loss_function(pred, label, weights, lambda_entropy=0.1):
    """
    lambda_entropy: controls penalty for 'uncertainty'.
                    Larger values encourage selecting a single modality (0 or 1); smaller values allow fusion (~0.5).
    """
    # 1. Task loss (Cross Entropy)
    task_loss = F.cross_entropy(pred, label)

    # 2. Entropy regularization
    # We want weights close to [1,0] or [0,1] (low entropy), not [0.5, 0.5] (high entropy)
    # H(p) = - sum(p * log(p))
    entropy = -torch.sum(weights * torch.log(weights + 1e-8), dim=1).mean()

    # Note: we prefer lower entropy, hence + lambda * entropy
    total_loss = task_loss + lambda_entropy * entropy

    return total_loss, task_loss, entropy


def beta_evidential_loss(y, e_pos, e_neg, reduction='mean', annealing_coef=1.0):
    """
    y: (batch, labels)  labels in {0,1} (float)
    e_pos, e_neg: evidences >=0 for positive and negative, shape (batch, labels)
    annealing_coef: multiply the KL term (can ramp from 0->1 during training)
    returns scalar loss (or per-sample/per-label if reduction=None)
    """
    # Beta params
    a = e_pos + 1.0
    b = e_neg + 1.0
    S = a + b

    # ====== Beta KL to uniform Beta(1,1) and predictive stats ======
    def _beta_kl_to_uniform(a, b, eps=1e-8, max_val=100.0):
        """
        Stable implementation of KL(Beta(a,b) || Beta(1,1)).

        All special functions:
          - lgamma
          - digamma
        are computed on CPU in double precision to avoid CUDA/AMP issues.
        """

        # ---- 1. detach + move to CPU once ----
        a_cpu = a.detach().double().cpu().clamp(min=eps, max=max_val)
        b_cpu = b.detach().double().cpu().clamp(min=eps, max=max_val)

        ab_cpu = a_cpu + b_cpu

        # ---- 2. special functions on CPU ----
        lnB_ab = (
                torch.lgamma(a_cpu)
                + torch.lgamma(b_cpu)
                - torch.lgamma(ab_cpu)
        )

        dg_a = torch.digamma(a_cpu)
        dg_b = torch.digamma(b_cpu)
        dg_ab = torch.digamma(ab_cpu)

        kl_cpu = (
                -lnB_ab
                + (a_cpu - 1.0) * (dg_a - dg_ab)
                + (b_cpu - 1.0) * (dg_b - dg_ab)
        )

        # ---- 3. move back once ----
        return kl_cpu.to(device=a.device, dtype=a.dtype)

    # predictive mean and variance
    m = a / S  # (batch, labels)
    var = (a * b) / (S * S * (S + 1.0) + 1e-8)

    # A: squared error between label and mean
    A = (y - m) ** 2  # (batch, labels)

    # B: predictive variance term (uncertainty)
    B = var

    # C: KL regularizer with "protected" a_hat,b_hat trick:
    # a_hat = y + (1-y)*a   (if y==1 -> a_hat=1; if y==0 -> a_hat=a)
    # b_hat = (1-y) + y*b   (if y==0 -> b_hat=1; if y==1 -> b_hat=b)
    a_hat = y + (1.0 - y) * a
    b_hat = (1.0 - y) + y * b
    KL = _beta_kl_to_uniform(a_hat, b_hat)  # (batch, labels)

    # combine per-label loss
    per_label_loss = A + B + annealing_coef * KL  # (batch, labels)

    if reduction == 'mean':
        return per_label_loss.mean()
    elif reduction == 'sum':
        return per_label_loss.sum()
    else:
        return per_label_loss  # (batch, labels)

# ----------------- Loss composition helpers (used during training) -----------------

# class ASLWithCardinality(nn.Module):
#     """
#     ASL + Cardinality-aware weighting (sample-wise)
#     """
#
#     def __init__(
#             self,
#             gamma_neg=4.0,
#             gamma_pos=0.0,
#             clip=0.05,
#             cardinality_alpha=0.3,
#             max_cardinality=5
#     ):
#         super().__init__()
#         self.asl = AsymmetricLossSampleWise(
#             gamma_pos=gamma_pos,
#             gamma_neg=gamma_neg,
#             clip=clip
#         )
#         self.alpha = cardinality_alpha
#         self.max_card = max_cardinality
#
#     def forward(self, logits, targets):
#         """
#         logits:  [N, C]
#         targets: [N, C]
#         """
#         # ---- ASL sample-wise loss ----
#         loss_per_sample = self.asl(logits, targets)  # [N]
#
#         # ---- cardinality ----
#         label_count = targets.sum(dim=1)  # [N]
#         label_count = torch.clamp(label_count, max=self.max_card)
#
#         # ---- cardinality weight ----
#         # w(k) = 1 + α (k - 1)
#         cardinality_weight = 1.0 + self.alpha * (label_count - 1).clamp(min=0)
#
#         # ---- final loss ----
#         loss = (loss_per_sample * cardinality_weight).mean()
#         return loss


