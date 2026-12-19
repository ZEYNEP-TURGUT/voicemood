"""CNN-LSTM: Önce CNN yerel desenleri çıkarır, sonra BiLSTM bu desenlerin zaman içindeki sırasını okur.

İki modelin güçlü yanlarını birleştirir:
    CNN   → "Bu 40 ms'lik parçada hangi ses desenleri var?"       (yerel, zaman-frekans)
    LSTM  → "Bu desenler cümle boyunca hangi sırayla geliyor?"    (uzun vadeli, zaman)

    Girdi                                         [B, 64, 301]
    → kanal ekle                                  [B, 1, 64, 301]
    → 3 CNN bloğu (32, 64, 128 filtre)            [B, 128, 8, 37]   (frekans 64→8, zaman 301→37)
    → eksenleri düzenle: zaman öne                [B, 37, 128, 8]
    → her zaman adımının kanal × frekansını birleştir   [B, 37, 1024]
    → BiLSTM (128 + 128)                          [B, 37, 256]
    → zaman boyunca ortalama                      [B, 256]
    → Dropout → Linear                            [B, 8]

Co-LSTM'den farkı: Co-LSTM'de LSTM, ortalaması alınmış 40 MFCC katsayısını "zaman" gibi
okuyordu. Burada LSTM gerçek zaman adımlarını (her biri ~80 ms) okuyor.
"""

from torch import nn

from voicemood.models.cnn import conv_block


class CNNLSTM(nn.Module):
    def __init__(self, n_mels=64, n_classes=8, channels=(32, 64, 128), hidden=128, dropout=0.3):
        super().__init__()
        blocks, in_channels = [], 1
        for out_channels in channels:
            blocks.append(conv_block(in_channels, out_channels))
            in_channels = out_channels
        self.cnn = nn.Sequential(*blocks)

        freq_after_cnn = n_mels // 2 ** len(channels)          # 64 → 8
        self.lstm = nn.LSTM(in_channels * freq_after_cnn, hidden, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        x = self.cnn(x.unsqueeze(1))         # [B, 64, 301]       → [B, 128, 8, 37]
        x = x.permute(0, 3, 1, 2)            # → [B, 37, 128, 8]   (zaman ekseni öne)
        x = x.flatten(2)                     # → [B, 37, 1024]
        x, _ = self.lstm(x)                  # → [B, 37, 256]
        x = x.mean(dim=1)                    # → [B, 256]
        return self.classifier(x)            # → [B, 8]
