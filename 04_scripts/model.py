import os
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNet18Segmentation(nn.Module):
    def __init__(self, num_classes: int = 7, freeze_backbone: bool = True, weights_dir: str = "./03_pretrained_weights"):
        super().__init__()
        os.makedirs(weights_dir, exist_ok=True)
        torch.hub.set_dir(weights_dir)

        base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # Giữ nguyên phần thân ResNet-18, chỉ bỏ avgpool và fc
        self.backbone = nn.Sequential(*list(base.children())[:-2])
        self.freeze_backbone = freeze_backbone

        # Head decoder upsample 32x: (B, 512, H/32, W/32) -> (B, num_classes, H, W)
        self.head = nn.Sequential(
            self._up_block(512, 256),  # x2
            self._up_block(256, 128),  # x4
            self._up_block(128, 64),   # x8
            self._up_block(64, 32),    # x16
            nn.ConvTranspose2d(32, num_classes, kernel_size=4, stride=2, padding=1),  # x32
        )

        for p in self.backbone.parameters():
            p.requires_grad = not freeze_backbone

    def _up_block(self, in_c: int, out_c: int):
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # Khi freeze backbone, ép BatchNorm của backbone ở eval() để giữ nguyên thống kê ImageNet
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x):
        return self.head(self.backbone(x))