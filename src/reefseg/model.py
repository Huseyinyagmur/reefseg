"""GroupNorm U-Net ve checkpoint yükleme.

Katman ve modül adları 12. notebook ile birebir aynıdır; böylece
`best_groupnorm_full.pth` strict=True ile yüklenebilir.
"""

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config

# 19. deney: normalizasyon tipi. "gn" (varsayılan) önceki modelle birebir aynıdır.
NORMALIZATIONS = ("gn", "ibn")
# "ibn" modunda ShallowIBNorm olan normlar: (encoder seviyesi, DoubleConv içindeki norm: "first"/"second").
# İlk deney (IBN-a, sınırlı): yalnızca enc1'in ilk normu. Diğer tüm normlar GroupNorm kalır.
IBN_POSITIONS = (("enc1", "first"),)


def make_group_norm(channels, groups=config.GROUPS):
    if channels % groups != 0:
        raise ValueError(f"{channels} kanal, {groups} gruba bölünemiyor.")
    return nn.GroupNorm(num_groups=groups, num_channels=channels)


class ShallowIBNorm(nn.Module):
    """IBN-a tarzı normalizasyon (Pan ve ark., 2018), BatchNorm yerine GroupNorm ile.

    - İlk C/2 kanal: instance normalization (görüntü ve kanal başına; GroupNorm(groups=kanal)
      ile matematiksel olarak aynıdır). Renk/kontrast gibi görüntüye özgü "stil" istatistiklerini siler.
    - Son C/2 kanal: orijinal GroupNorm(8, C) ile AYNI gruplar (grup genişliği C/8 korunur);
      bu kanalların çıktısı orijinal katmanla birebir aynıdır.
    - Affine: kanal başına `weight`/`bias` (C,). Anahtar adları ve şekiller nn.GroupNorm ile aynıdır,
      tampon (buffer) yoktur; GN checkpoint'i strict=True ile yüklenir.
    - Batch istatistiği kullanmaz; her örnek bağımsız normalize edilir (batch size 1 güvenli).
    """

    def __init__(self, channels, groups=config.GROUPS, eps=1e-5):
        super().__init__()
        if channels % groups != 0:
            raise ValueError(f"{channels} kanal, {groups} gruba bölünemiyor.")
        group_width = channels // groups
        instance_channels = channels // 2
        if instance_channels % group_width != 0:
            raise ValueError(f"{channels} kanalın yarısı {group_width} genişlikli gruplara bölünemiyor.")
        self.num_channels = channels
        self.instance_channels = instance_channels
        self.gn_groups = (channels - instance_channels) // group_width
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        h = self.instance_channels
        instance = F.group_norm(x[:, :h], h, self.weight[:h], self.bias[:h], self.eps)
        grouped = F.group_norm(x[:, h:], self.gn_groups, self.weight[h:], self.bias[h:], self.eps)
        return torch.cat([instance, grouped], dim=1)

    def extra_repr(self):
        return (f"{self.num_channels}, instance={self.instance_channels}, "
                f"gn_groups={self.gn_groups}, eps={self.eps}")


def make_norm(channels, normalization="gn"):
    if normalization == "gn":
        return make_group_norm(channels)
    if normalization == "ibn":
        return ShallowIBNorm(channels)
    raise ValueError(f"Bilinmeyen normalizasyon: {normalization} (seçenekler: {NORMALIZATIONS})")


class DoubleConv(nn.Module):
    """conv-norm-ReLU-conv-norm-ReLU. first_norm/second_norm: "gn" (varsayılan) veya "ibn"."""

    def __init__(self, in_channels, out_channels, first_norm="gn", second_norm="gn"):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            make_norm(out_channels, first_norm),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            make_norm(out_channels, second_norm),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Encoder(nn.Module):
    def __init__(self, normalization="gn"):
        super().__init__()
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"Bilinmeyen normalizasyon: {normalization} (seçenekler: {NORMALIZATIONS})")

        def norms_for(level):
            return tuple(normalization if (level, position) in IBN_POSITIONS else "gn"
                         for position in ("first", "second"))

        self.pool = nn.MaxPool2d(2, 2)
        self.enc1 = DoubleConv(3, 32, *norms_for("enc1"))
        self.enc2 = DoubleConv(32, 64, *norms_for("enc2"))
        self.enc3 = DoubleConv(64, 128, *norms_for("enc3"))
        self.enc4 = DoubleConv(128, 256, *norms_for("enc4"))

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
    """32-64-128-256 kodlayıcı, 512 bottleneck, 40 çıkış kanalı (kanal 0 kullanılmaz).

    normalization="ibn": yalnızca IBN_POSITIONS (enc1 ilk norm) ShallowIBNorm olur; topoloji, kanal sayıları,
    parametre adları ve şekilleri aynı kalır.
    """

    def __init__(self, num_classes=config.NUM_CLASSES, normalization="gn"):
        super().__init__()
        self.normalization = normalization
        self.encoder = Encoder(normalization)
        self.bottleneck = Bottleneck()
        self.decoder = Decoder()
        self.output_layer = OutputLayer(32, num_classes)

    def forward(self, x):
        features = self.encoder(x)
        bottleneck_output = self.bottleneck(features[-1])
        decoder_output = self.decoder(bottleneck_output, features)
        return self.output_layer(decoder_output)


# ---------------------------------------------------------------------------
# 17. deney: Residual ASPP (bottleneck çıkışında, decoder'dan önce)
# ---------------------------------------------------------------------------

ASPP_BRANCH_CHANNELS = 128
ASPP_RATES = (3, 6, 12)  # 512 crop -> 32x32 bottleneck; 12'den büyük oranlar çoğunlukla dolguya düşer
ASPP_PREFIX = "aspp."    # yeni modülün state_dict anahtarlarının öneki


class ResidualASPP(nn.Module):
    """y = x + P(concat[B_1x1(x), B_r1(x), B_r2(x), B_r3(x)])

    - Dallar: 1x1 conv ve 3x3 dilated conv'lar (dilation = padding = oran), her biri GroupNorm + ReLU.
      Uzamsal boyut korunur; global image-pooling dalı bilinçli olarak yok (sliding-window
      çıkarımında pencereye bağlı küresel bağlam üretirdi).
    - P: 1x1 projeksiyon (bias'lı), ağırlığı ve bias'ı SIFIR başlatılır. Başlangıçta P(.) = 0
      olduğundan y = x birebir sağlanır: model, ASPP'siz modelle aynı çıktıyı verir.
    - Projeksiyondan sonra normalizasyon yok: sıfır girdi üzerinde GroupNorm'un gradyanı
      sqrt(eps) ile ölçeklenip patlardı; artık dalı sade bir toplama olarak kalır.
    """

    def __init__(self, channels=512, branch_channels=ASPP_BRANCH_CHANNELS, rates=ASPP_RATES):
        super().__init__()

        def branch(kernel_size, dilation):
            padding = 0 if kernel_size == 1 else dilation
            return nn.Sequential(
                nn.Conv2d(channels, branch_channels, kernel_size, padding=padding, dilation=dilation, bias=False),
                make_group_norm(branch_channels),
                nn.ReLU(inplace=True),
            )

        self.branches = nn.ModuleList([branch(1, 1)] + [branch(3, rate) for rate in rates])
        self.project = nn.Conv2d(branch_channels * (1 + len(rates)), channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, x):
        context = torch.cat([branch(x) for branch in self.branches], dim=1)
        return x + self.project(context)


class GroupNormUNetASPP(GroupNormUNet):
    """GroupNormUNet + bottleneck çıkışında ResidualASPP.

    Taban modülün adları değişmez; E15 checkpoint'i, eksik yalnızca `aspp.*` anahtarlarıyla
    yüklenebilir. `aspp` en son kaydedildiği için model.parameters() önce taban parametreleri
    (GroupNormUNet ile aynı sırada), sonra ASPP parametrelerini verir.
    """

    def __init__(self, num_classes=config.NUM_CLASSES, normalization="gn"):
        super().__init__(num_classes=num_classes, normalization=normalization)
        self.aspp = ResidualASPP(channels=512)

    def forward(self, x):
        features = self.encoder(x)
        bottleneck_output = self.aspp(self.bottleneck(features[-1]))
        decoder_output = self.decoder(bottleneck_output, features)
        return self.output_layer(decoder_output)


ARCHITECTURES = {"unet": GroupNormUNet, "unet_aspp": GroupNormUNetASPP}


def build_model(architecture="unet", num_classes=config.NUM_CLASSES, normalization="gn"):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Bilinmeyen mimari: {architecture} (seçenekler: {sorted(ARCHITECTURES)})")
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"Bilinmeyen normalizasyon: {normalization} (seçenekler: {NORMALIZATIONS})")
    return ARCHITECTURES[architecture](num_classes=num_classes, normalization=normalization)


def split_new_parameters(model):
    """(taban parametreleri, yeni ASPP parametreleri); her liste model.parameters() sırasını korur."""
    base, new = [], []
    for name, param in model.named_parameters():
        (new if name.startswith(ASPP_PREFIX) else base).append(param)
    return base, new


def aspp_diagnostics(model):
    """ASPP projeksiyonunun L2 (Frobenius) normları; ASPP'siz modelde boş sözlük.

    Başlangıçta ikisi de 0'dır (y = x). Normun büyümesi, ASPP dalının modele ne ölçüde
    katkı vermeye başladığını gösterir.
    """
    aspp = getattr(model, "aspp", None)
    if not isinstance(aspp, ResidualASPP):
        return {}
    with torch.no_grad():
        return {"aspp_project_weight_norm": float(aspp.project.weight.float().norm()),
                "aspp_project_bias_norm": float(aspp.project.bias.float().norm())}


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

    # Mimari checkpoint konfigürasyonundan okunur; alanı olmayan eski checkpoint'ler "unet"tir.
    architecture = (checkpoint.get("config") or {}).get("architecture", "unet")
    # Normalizasyon da config'ten okunur; alanı olmayan (19. deneyden önceki) checkpoint'ler "gn"dir.
    normalization = (checkpoint.get("config") or {}).get("normalization", "gn")
    model = build_model(architecture, num_classes=config.NUM_CLASSES, normalization=normalization)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    bn_count = sum(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    if bn_count != 0:
        raise RuntimeError("Model BatchNorm içeriyor; GroupNorm U-Net bekleniyordu.")

    info = {
        "path": str(path),
        "architecture": architecture,
        "normalization": normalization,
        "epoch": checkpoint.get("epoch"),
        "best_miou": checkpoint.get("best_miou"),
        "best_epoch": checkpoint.get("best_epoch"),
        "config": checkpoint.get("config", {}),
        "parameters": count_parameters(model),
    }
    del checkpoint, state_dict
    return model, info
