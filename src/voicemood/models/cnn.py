"""2D CNN: Log-mel spektrogramı bir resim gibi işleyen evrişimli sinir ağı.

Fikir: Spektrogramda duyguya ait ipuçları küçük, yerel desenler hâlinde görünür
(harmonik çizgiler, enerji patlamaları, frekans geçişleri). 3×3'lük filtreler bu desenleri
hem zaman hem frekans ekseninde arar. Her bloktaki havuzlama (MaxPool) resmi yarıya
küçültür; böylece sonraki bloklar daha geniş bir alana bakar.

    Girdi                                         [B, 64, 301]
    → kanal boyutu ekle                           [B, 1, 64, 301]
    → Blok 1: Conv 3×3 (32)  → BN → ReLU → Pool   [B, 32, 32, 150]
    → Blok 2: Conv 3×3 (64)  → BN → ReLU → Pool   [B, 64, 16, 75]
    → Blok 3: Conv 3×3 (128) → BN → ReLU → Pool   [B, 128, 8, 37]
    → Blok 4: Conv 3×3 (256) → BN → ReLU → Pool   [B, 256, 4, 18]
    → yalnızca ZAMAN boyunca ortalama             [B, 256, 4]
    → düzleştir                                   [B, 1024]
    → Dropout → Linear                            [B, 8]

Neden yalnızca zaman boyunca ortalama? Fotoğraflarda bir nesnenin resmin neresinde
olduğu önemsizdir; bu yüzden resim CNN'leri genelde tüm resmin ortalamasını alır.
Spektrogramda ise dikey konum FREKANS demektir: 200 Hz'deki bir desenle 4 kHz'deki
bir desen farklı şeyler anlatır. Frekans eksenini koruyup yalnızca zamanın ortalamasını
alıyoruz. (İlk denemede tüm resmin ortalamasını aldık; doğruluk ~%50'de kaldı.)
"""

from torch import nn


def conv_block(in_channels, out_channels):
    """Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2: zaman ve frekans boyutunu yarıya indirir."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CNN2D(nn.Module):
    def __init__(self, n_mels=64, n_classes=8, channels=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        blocks, in_channels = [], 1
        for out_channels in channels:
            blocks.append(conv_block(in_channels, out_channels))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        freq_after_cnn = n_mels // 2 ** len(channels)         # 64 → 4
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_channels * freq_after_cnn, n_classes))

    def forward(self, x):
        x = x.unsqueeze(1)                       # [B, 64, 301]      → [B, 1, 64, 301]
        x = self.features(x)                     # → [B, 256, 4, 18]
        x = x.mean(dim=3)                        # → [B, 256, 4]     (zaman boyunca ortalama)
        x = x.flatten(1)                         # → [B, 1024]
        return self.classifier(x)                # → [B, 8]
