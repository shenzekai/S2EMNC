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



