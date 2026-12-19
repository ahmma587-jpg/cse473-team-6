import torch
import torch.nn as nn


# ==============================================================================
# 1. Residual Network (SmallResNet, adapted for 64x64, ~2.80M params)
# ==============================================================================
class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + self.shortcut(x))
        return out


class SmallResNet(nn.Module):
    """64x64 ResNet-18 style: 32 -> 64 -> 128 -> 256 channels, 2 BasicBlocks/stage."""
    def __init__(self, num_classes: int = 10, dropout: float = 0.0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = self._make_stage(32, 32, stride=1)   # 64x64
        self.stage2 = self._make_stage(32, 64, stride=2)   # 32x32
        self.stage3 = self._make_stage(64, 128, stride=2)  # 16x16
        self.stage4 = self._make_stage(128, 256, stride=2) # 8x8
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(256, num_classes)

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, stride: int):
        return nn.Sequential(
            BasicBlock(in_ch, out_ch, stride=stride),
            BasicBlock(out_ch, out_ch, stride=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.drop(x))


# ==============================================================================
# 2. Efficient Network (SmallEfficientNet / MBConv, adapted for 64x64, ~1.07M params)
# ==============================================================================
class MBConvBlock(nn.Module):
    """Inverted residual block: 1x1 expand -> 3x3 depthwise -> 1x1 linear project (+ skip)."""
    def __init__(self, in_ch: int, out_ch: int, expand_ratio: int, stride: int):
        super().__init__()
        mid_ch = in_ch * expand_ratio
        self.use_skip = (stride == 1 and in_ch == out_ch)

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU6(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_skip else out


class SmallEfficientNet(nn.Module):
    """MobileNetV2 / MBConv efficient classifier adapted to 64x64 RGB."""
    def __init__(self, num_classes: int = 10, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU6(inplace=True),
        )
        # (expand_ratio, out_channels, num_blocks, first_stride)
        cfg = [
            (1, 16, 1, 1),   # 64x64
            (6, 24, 2, 2),   # 32x32
            (6, 40, 2, 2),   # 16x16
            (6, 80, 3, 2),   # 8x8
            (6, 112, 2, 1),  # 8x8
            (6, 160, 2, 2),  # 4x4
        ]
        blocks = []
        in_ch = 24
        for t, c, n, s in cfg:
            for i in range(n):
                blocks.append(MBConvBlock(in_ch, c, expand_ratio=t, stride=s if i == 0 else 1))
                in_ch = c
        self.blocks = nn.Sequential(*blocks)
        self.head_conv = nn.Sequential(
            nn.Conv2d(in_ch, 320, kernel_size=1, bias=False),
            nn.BatchNorm2d(320),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(320, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head_conv(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.drop(x))


# ==============================================================================
# 3. Vision Transformer (SmallViT, patch 8x8 -> 64 patches, 6 layers, ~2.28M params)
# ==============================================================================
class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim: int = 192, num_heads: int = 6, mlp_ratio: int = 3, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(embed_dim)
        mlp_dim = embed_dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.mlp(self.ln2(x))
        return x


class SmallViT(nn.Module):
    """64x64 Vision Transformer: 8x8 patches (64 tokens) + [CLS] token + 6 encoder blocks."""
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: int = 3,
        dropout: float = 0.1,
        num_classes: int = 10,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(
            *[TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, 64, embed_dim)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.pos_drop(x)
        x = self.blocks(x)
        cls_out = self.norm(x[:, 0])
        return self.head(cls_out)


def build_m2_classifier(arch: str, num_classes: int = 10, dropout: float = None) -> nn.Module:
    if arch == "resnet_small":
        return SmallResNet(num_classes=num_classes, dropout=0.0 if dropout is None else dropout)
    elif arch == "efficient_mbconv":
        return SmallEfficientNet(num_classes=num_classes, dropout=0.2 if dropout is None else dropout)
    elif arch == "vit_small":
        return SmallViT(num_classes=num_classes, dropout=0.1 if dropout is None else dropout)
    else:
        raise ValueError(f"Unknown M2 architecture: {arch}")
