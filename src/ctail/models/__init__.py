"""Model zoo. `build_model(cfg.model)` is the only entry point training code uses."""

from __future__ import annotations

from torch import nn

from ctail.models.resnet18_cifar import ResNet18CIFAR
from ctail.models.vit_small import ViTSmall


def build_model(model_cfg) -> nn.Module:
    if model_cfg.name == "resnet18_cifar":
        return ResNet18CIFAR(num_classes=int(model_cfg.num_classes))
    if model_cfg.name == "vit_small":
        return ViTSmall(num_classes=int(model_cfg.num_classes), image_size=int(model_cfg.image_size),
                        patch=int(model_cfg.patch), dim=int(model_cfg.dim), depth=int(model_cfg.depth),
                        heads=int(model_cfg.heads), mlp_ratio=float(model_cfg.mlp_ratio))
    raise NotImplementedError(f"model {model_cfg.name!r} not built yet")


__all__ = ["ResNet18CIFAR", "ViTSmall", "build_model"]
