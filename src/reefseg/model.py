"""GroupNorm U-Net ve checkpoint yükleme.

Katman ve modül adları 12. notebook ile birebir aynıdır; böylece
`best_groupnorm_full.pth` strict=True ile yüklenebilir.
"""

import hashlib
from pathlib import Path

import torch
import torch.nn as nn

from . import config


def make_group_norm(channels, groups=config.GROUPS):
    if channels % groups != 0:
        raise ValueError(f"{channels} kanal, {groups} gruba bölünemiyor.")
    return nn.GroupNorm(num_groups=groups, num_channels=channels)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            make_group_norm(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            make_group_norm(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.enc1 = DoubleConv(3, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))
        return x1, x2, x3, x4


class Bottleneck(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv = DoubleConv(256, 512)

    def forward(self, x):
        return self.conv(self.pool(x))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up4 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.dec4 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec1 = DoubleConv(64, 32)

    def forward(self, x, features):
        x1, x2, x3, x4 = features
        x = self.dec4(torch.cat([self.up4(x), x4], dim=1))
        x = self.dec3(torch.cat([self.up3(x), x3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), x2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), x1], dim=1))
        return x


class OutputLayer(nn.Module):
    def __init__(self, in_channels=32, num_classes=config.NUM_CLASSES):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class GroupNormUNet(nn.Module):
    """32-64-128-256 kodlayıcı, 512 bottleneck, 40 çıkış kanalı (kanal 0 kullanılmaz)."""

    def __init__(self, num_classes=config.NUM_CLASSES):
        super().__init__()
        self.encoder = Encoder()
        self.bottleneck = Bottleneck()
        self.decoder = Decoder()
        self.output_layer = OutputLayer(32, num_classes)

    def forward(self, x):
        features = self.encoder(x)
        bottleneck_output = self.bottleneck(features[-1])
        decoder_output = self.decoder(bottleneck_output, features)
        return self.output_layer(decoder_output)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def file_sha256(path, chunk_size=8 * 1024 * 1024):
    """Dosyanın SHA-256 özetini hesaplar (checkpoint'in değişmediğini kanıtlamak için)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_model_from_checkpoint(path=config.BEST_CHECKPOINT_PATH, device="cpu"):
    """Checkpoint'i yalnızca OKUR, modeli strict=True ile yükler ve eval moduna alır.

    Dönüş: (model, info). info: epoch, best_miou, best_epoch, config.
    Checkpoint dosyasına hiçbir şey yazılmaz.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint bulunamadı: {path}")

    # Checkpoint projenin kendi eğitiminden üretildi; history/config gibi
    # Python nesneleri içerdiği için weights_only=False gerekiyor.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    model = GroupNormUNet(num_classes=config.NUM_CLASSES)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    bn_count = sum(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    if bn_count != 0:
        raise RuntimeError("Model BatchNorm içeriyor; GroupNorm U-Net bekleniyordu.")

    info = {
        "path": str(path),
        "epoch": checkpoint.get("epoch"),
        "best_miou": checkpoint.get("best_miou"),
        "best_epoch": checkpoint.get("best_epoch"),
        "config": checkpoint.get("config", {}),
        "parameters": count_parameters(model),
    }
    del checkpoint, state_dict
    return model, info
