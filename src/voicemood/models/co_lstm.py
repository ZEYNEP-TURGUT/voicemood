"""Co-LSTM: Referans makalenin modeli (Öztürk & Pashaei, 2021).

Mimari (makale, "Gerçekleştirim" bölümü):

    Girdi: 40 MFCC ortalaması                                   [B, 40]
    → kanal boyutu ekle                                         [B, 1, 40]
    → Conv1d(128, k=3) → ReLU → BatchNorm                       [B, 128, 40]
    → Conv1d(256, k=3) → ReLU → BatchNorm                       [B, 256, 40]
    → Conv1d(256, k=3) → ReLU → BatchNorm                       [B, 256, 40]
    → Conv1d(512, k=3) → ReLU → BatchNorm                       [B, 512, 40]
      (havuzlama/pooling yok: 40 sayı zaten az, makale bilerek kullanmamış)
    → boyutları yer değiştir: LSTM [B, zaman, öznitelik] ister   [B, 40, 512]
    → LSTM(256) → Dropout(0.1)                                  [B, 40, 256]
    → LSTM(256) → Dropout(0.1)                                  [B, 40, 256]
    → düzleştir (flatten)                                       [B, 40 * 256 = 10240]
    → Linear(8)                                                 [B, 8]

B = batch boyutu (bir seferde işlenen örnek sayısı).
Softmax'ı modele koymuyoruz: nn.CrossEntropyLoss onu kendi içinde uyguluyor.
"""

from torch import nn

CONV_CHANNELS = [128, 256, 256, 512]  # makaledeki filtre sayıları
LSTM_UNITS = 256


class CoLSTM(nn.Module):
    def __init__(self, n_features=40, n_classes=8, dropout=0.1):
        super().__init__()

        # 1) CNN bloğu: 4 × (Conv1d → ReLU → BatchNorm1d)
        #    Conv1d, 40 sayılık dizide 3'lü pencereyle kayarak yerel desenler arar.
        #    padding=1: dizinin iki ucuna birer sıfır eklenir, uzunluk 40'ta kalır.
        layers = []
        in_channels = 1
        for out_channels in CONV_CHANNELS:
            layers += [
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm1d(out_channels),
            ]
            in_channels = out_channels
        self.cnn = nn.Sequential(*layers)

        # 2) İki LSTM katmanı. batch_first=True: girdi [B, zaman, öznitelik] biçiminde.
        #    Her LSTM'den sonra dropout geldiği için iki ayrı LSTM tanımlıyoruz.
        self.lstm1 = nn.LSTM(CONV_CHANNELS[-1], LSTM_UNITS, batch_first=True)
        self.lstm2 = nn.LSTM(LSTM_UNITS, LSTM_UNITS, batch_first=True)
        self.dropout = nn.Dropout(dropout)

        # 3) Sınıflandırıcı: 40 adımın tüm LSTM çıktıları düzleştirilip 8 sınıfa bağlanır.
        self.classifier = nn.Linear(n_features * LSTM_UNITS, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)          # [B, 40]        → [B, 1, 40]   (1 kanallı dizi)
        x = self.cnn(x)             # [B, 1, 40]     → [B, 512, 40]
        x = x.transpose(1, 2)       # [B, 512, 40]   → [B, 40, 512] (LSTM'in beklediği sıra)
        x, _ = self.lstm1(x)        # [B, 40, 512]   → [B, 40, 256] (h ve c durumlarını kullanmıyoruz)
        x = self.dropout(x)
        x, _ = self.lstm2(x)        # [B, 40, 256]   → [B, 40, 256]
        x = self.dropout(x)
        x = x.flatten(1)            # [B, 40, 256]   → [B, 10240]
        return self.classifier(x)   # [B, 10240]     → [B, 8]       (her sınıf için bir skor)
