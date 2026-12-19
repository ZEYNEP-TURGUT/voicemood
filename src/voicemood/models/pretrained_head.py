"""WavLM temsillerinin üzerine eğitilen küçük duygu sınıflandırıcısı (Adım 5d).

WavLM'in 13 katmanı farklı bilgiler taşır: alt katmanlar sesin akustik ayrıntılarını
(perde, enerji), üst katmanlar daha soyut bilgileri (heceler, kelimeler) temsil eder.
Duygu için hangi katmanın en faydalı olduğunu önceden bilmiyoruz; bu yüzden model her
katmana öğrenilebilir bir ağırlık verir ve katmanların ağırlıklı toplamını kullanır.

    Girdi                                      [B, 13, 768]
    → katman ağırlıkları (softmax, toplamı 1)  [13]
    → ağırlıklı toplam                         [B, 768]
    → Dropout → Linear(256) → ReLU → Dropout → Linear(8)   [B, 8]
"""

import torch
from torch import nn


class PretrainedHead(nn.Module):
    def __init__(self, n_layers=13, dim=768, n_classes=8, hidden=256, dropout=0.3):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))   # başlangıçta tüm katmanlar eşit
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        weights = torch.softmax(self.layer_weights, dim=0)          # [13]
        x = (x * weights.view(1, -1, 1)).sum(dim=1)                  # [B, 13, 768] → [B, 768]
        return self.classifier(x)
