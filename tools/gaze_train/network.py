"""gated-repair-v2 dual-head residual network, composition and loss.

Importing this module requires ``torch``; callers must validate the XPU device
first and keep all network, loss, gradient and optimizer work on that device.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import MODEL_VERSION, PREPROCESS_VERSION, GazeTrainError, network_config_from_config

__all__ = [
    "GatedRepairNet",
    "build_model",
    "compose_candidate",
    "soft_composite",
    "hard_composite",
    "compute_loss",
    "network_config_from_config",
    "sample_layer_shapes",
]


def sample_layer_shapes() -> dict[str, Any]:
    return {"source": "N×3×H×W", "candidate": "N×3×H×W", "target": "N×3×H×W", "mask": "N×1×H×W"}


class GatedRepairNet(nn.Module):
    """Shared-weight per-eye network with a gate logit and RGB residual head."""

    def __init__(
        self,
        *,
        stem_channels: int = 16,
        encoder_channels: tuple[int, int] = (32, 64),
        residual_scale: float = 0.25,
    ) -> None:
        super().__init__()
        enc1, enc2 = int(encoder_channels[0]), int(encoder_channels[1])
        stem = int(stem_channels)
        self.stem = nn.Sequential(
            nn.Conv2d(7, stem, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.enc1 = nn.Sequential(
            nn.Conv2d(stem, enc1, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(enc1, enc2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        # v1 只对 enc2 做全局均值池化再接线性层，空间位置被平均掉；在合成留出身份
        # 上容易退化成身份偏置。v2 用 1×1 投影保留通道选择，再在 4×8 空间网格上
        # 池化，让门控看到虹膜相对眼框的位置与候选移动方向。
        self.gate_proj = nn.Sequential(
            nn.Conv2d(enc2, 16, kernel_size=1),
            nn.ReLU(),
        )
        self.gate_head = nn.Linear(16 * 4 * 8, 1)
        self.dec1 = nn.Sequential(
            nn.Conv2d(enc2 + enc1, enc1, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.1),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(enc1 + stem, stem, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.1),
        )
        self.image_head = nn.Conv2d(stem, 3, kernel_size=3, padding=1)
        self.residual_scale = float(residual_scale)
        with torch.no_grad():
            self.image_head.weight.zero_()
            self.image_head.bias.zero_()

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        if inputs.ndim != 4 or inputs.shape[1] != 7:
            raise ValueError(f"输入必须为 N×7×H×W，实际 {tuple(inputs.shape)}")
        stem = self.stem(inputs)
        enc1 = self.enc1(stem)
        enc2 = self.enc2(enc1)
        gate_map = self.gate_proj(enc2)
        gate_grid = F.adaptive_avg_pool2d(gate_map, (4, 8)).flatten(1)
        logit = self.gate_head(gate_grid).squeeze(-1)
        up1 = F.interpolate(enc2, scale_factor=2.0, mode="nearest")
        dec1 = self.dec1(torch.cat([up1, enc1], dim=1))
        up2 = F.interpolate(dec1, scale_factor=2.0, mode="nearest")
        dec2 = self.dec2(torch.cat([up2, stem], dim=1))
        residual = self.image_head(dec2)
        if residual.shape[-2:] != inputs.shape[-2:] or residual.shape[1] != 3:
            raise ValueError(
                f"输出形状应为 N×3×H×W，实际 {tuple(residual.shape)}"
            )
        return {"logit": logit, "residual": residual}


def build_model(config: dict[str, Any]) -> GatedRepairNet:
    model_cfg = config["model"]
    return GatedRepairNet(
        stem_channels=int(model_cfg["stem_channels"]),
        encoder_channels=(
            int(model_cfg["encoder_channels"][0]),
            int(model_cfg["encoder_channels"][1]),
        ),
        residual_scale=float(model_cfg["residual_scale"]),
    )


def compose_candidate(
    candidate_roi: torch.Tensor, residual: torch.Tensor, residual_scale: float
) -> torch.Tensor:
    return torch.clamp(candidate_roi + residual_scale * torch.tanh(residual), 0.0, 1.0)


def soft_composite(
    source: torch.Tensor,
    candidate: torch.Tensor,
    mask: torch.Tensor,
    logit: torch.Tensor,
) -> torch.Tensor:
    gate = torch.sigmoid(logit).view(-1, 1, 1, 1)
    return source + mask * gate * (candidate - source)


def hard_composite(
    source: torch.Tensor,
    candidate: torch.Tensor,
    mask: torch.Tensor,
    logit: torch.Tensor,
    moved: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hard refusal gate: reject or unmoved eyes copy ``S`` bit-identically."""
    if moved.dtype != torch.bool:
        moved = moved.to(dtype=torch.bool)
    pass_gate = (torch.sigmoid(logit) >= threshold) & moved
    fused = source + mask * (candidate - source)
    selector = pass_gate.view(-1, 1, 1, 1)
    output = torch.where(selector, fused, source)
    return output, pass_gate


def _masked_pointwise_mean(
    values: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    total_weight = weights.sum()
    if float(total_weight.detach().item()) <= 0.0:
        raise GazeTrainError("空有效掩膜：无法计算归一化损失")
    per_element = values * weights
    return per_element.sum() / (3.0 * total_weight), total_weight


def compute_loss(
    model_output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Start loss: L = L_roi + 0.2*L_edge + 0.2*BCE(z,edit) + 0.5*L_keep."""
    logit = model_output["logit"]
    residual = model_output["residual"]
    source = batch["source"]
    candidate_roi = batch["candidate"]
    target = batch["target"]
    mask = batch["mask"]
    edit = batch["edit"]
    if source.ndim != 4 or source.shape[1] != 3:
        raise GazeTrainError("source 批次形状应为 N×3×H×W")
    if mask.shape[0] != source.shape[0] or mask.shape[1] != 1:
        raise GazeTrainError("mask 批次形状应为 N×1×H×W")
    if mask.shape[-2:] != source.shape[-2:]:
        raise GazeTrainError("mask 空间尺寸必须与输入一致")
    if logit.ndim != 1 or logit.shape[0] != source.shape[0]:
        raise GazeTrainError("每只眼必须输出一个编辑 logit")
    weights = config["loss"]
    scale = float(config["model"]["residual_scale"])
    candidate = compose_candidate(candidate_roi, residual, scale)
    soft = soft_composite(source, candidate, mask, logit)
    if float(mask.sum().detach().item()) <= 0.0:
        raise GazeTrainError("空有效掩膜：拒绝计算损失")
    roi_abs = torch.abs(soft - target)
    loss_roi = (roi_abs * mask).sum() / (3.0 * mask.sum())
    diff_soft_x = soft[..., :, 1:] - soft[..., :, :-1]
    diff_target_x = target[..., :, 1:] - target[..., :, :-1]
    diff_soft_y = soft[..., 1:, :] - soft[..., :-1, :]
    diff_target_y = target[..., 1:, :] - target[..., :-1, :]
    mask_x = mask[..., :, 1:] * mask[..., :, :-1]
    mask_y = mask[..., 1:, :] * mask[..., :-1, :]
    edge_denom = mask_x.sum() + mask_y.sum()
    if float(edge_denom.detach().item()) <= 0.0:
        raise GazeTrainError("空有效掩膜：没有相邻像素对可计算边缘损失")
    edge_abs_x = torch.abs(diff_soft_x - diff_target_x)
    edge_abs_y = torch.abs(diff_soft_y - diff_target_y)
    loss_edge = (edge_abs_x * mask_x).sum() + (edge_abs_y * mask_y).sum()
    loss_edge = loss_edge / (3.0 * edge_denom)
    edit_float = edit.to(dtype=source.dtype)
    loss_gate = F.binary_cross_entropy_with_logits(logit, edit_float)
    negative = edit == 0
    if bool(torch.any(negative).item()):
        neg_source = source[negative]
        neg_soft = soft[negative]
        neg_mask = mask[negative]
        neg_total = neg_mask.sum()
        if float(neg_total.detach().item()) <= 0.0:
            loss_keep = torch.zeros((), dtype=source.dtype, device=source.device)
        else:
            loss_keep = torch.abs(neg_soft - neg_source).sum() / (3.0 * neg_total)
    else:
        loss_keep = torch.zeros((), dtype=source.dtype, device=source.device)
    total = (
        float(weights["roi_weight"]) * loss_roi
        + float(weights["edge_weight"]) * loss_edge
        + float(weights["gate_weight"]) * loss_gate
        + float(weights["keep_weight"]) * loss_keep
    )
    terms = {
        "loss_roi": loss_roi,
        "loss_edge": loss_edge,
        "loss_gate": loss_gate,
        "loss_keep": loss_keep,
    }
    if not bool(torch.isfinite(total).item()):
        raise GazeTrainError("损失出现非有限值，拒绝继续训练")
    return total, terms
