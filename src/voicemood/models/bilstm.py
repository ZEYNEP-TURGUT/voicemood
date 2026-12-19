"""BiLSTM: Spektrogramı soldan sağa (ve sağdan sola) bir zaman dizisi olarak okuyan model.

Fikir: Duygu yalnızca "hangi frekanslar var" sorusunda değil, sesin zaman içinde NASIL
değiştiğinde de saklıdır (tonlama, hızlanma, vurgu). LSTM her 10 ms'lik çerçeveyi sırayla
okur ve gördüklerini hafızasında (hücre durumu) taşır.

Çift yönlü (bidirectional): Bir LSTM cümleyi baştan sona, diğeri sondan başa okur.
Böylece her an için hem öncesi hem sonrası bilinir. Çıktılar yan yana eklenir (2 × 128).

    Girdi                                         [B, 64, 301]
    → eksenleri çevir: her zaman adımı 64 sayı    [B, 301, 64]
    → 2 katmanlı BiLSTM (128 + 128)               [B, 301, 256]
    → zaman boyunca ortalama                      [B, 256]      (tüm cümlenin özeti)
    → Dropout → Linear                            [B, 8]

Not: Makaledeki ortalama, MFCC'nin ham değerleri üzerinde alınıyordu ve zaman bilgisi
modele hiç ulaşmıyordu. Burada ortalama, LSTM'in zamanı okuyup işledikten SONRAKİ
çıktıları üzerinde alınıyor.
"""

from torch import nn


class BiLSTM(nn.Module):
    def __init__(self, n_mels=64, n_classes=8, hidden=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_mels,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,          # iki LSTM katmanı arasında uygulanır
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        x = x.transpose(1, 2)        # [B, 64, 301]  → [B, 301, 64]
        x, _ = self.lstm(x)          # → [B, 301, 256]
        x = x.mean(dim=1)            # → [B, 256]
        return self.classifier(x)    # → [B, 8]
