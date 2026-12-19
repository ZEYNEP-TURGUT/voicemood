"""Veri artırma (data augmentation): Eğitim verisini yapay olarak çeşitlendirmek.

RAVDESS'te eğitim için yalnızca ~1000 kayıt var. Model bu kadar az örneği kolayca ezberler
(Adım 3'te eğitim doğruluğu %100'e ulaştı). Veri artırma, her epoch'ta aynı kaydın biraz
farklı bir hâlini göstererek modeli ezber yerine genel desenleri öğrenmeye zorlar.
Yalnızca EĞİTİM sırasında uygulanır; doğrulama ve test verisi hiç değiştirilmez.
"""

import torch


def spec_augment(x, freq_mask=8, time_mask=30, n_masks=2):
    """SpecAugment (Park vd., 2019): Spektrogramın rastgele bantlarını ve zaman aralıklarını siler.

    Her örnekte n_masks kez:
        - genişliği 0..freq_mask arasında rastgele bir FREKANS bandı sıfırlanır
        - genişliği 0..time_mask arasında rastgele bir ZAMAN aralığı sıfırlanır (30 çerçeve = 0.3 sn)

    Böylece model tek bir frekans bandına veya cümlenin tek bir anına güvenemez.
    Veri standardize edildiği için 0, "ortalama değer" anlamına gelir.

    x: [B, n_mels, frames]
    """
    batch, n_mels, frames = x.shape
    x = x.clone()
    freqs = torch.arange(n_mels, device=x.device).view(1, -1, 1)    # [1, 64, 1]
    times = torch.arange(frames, device=x.device).view(1, 1, -1)    # [1, 1, 301]
    for _ in range(n_masks):
        for size, axis, total in ((freq_mask, freqs, n_mels), (time_mask, times, frames)):
            width = torch.randint(0, size + 1, (batch, 1, 1), device=x.device)
            start = (torch.rand(batch, 1, 1, device=x.device) * (total - width)).long()
            mask = (axis >= start) & (axis < start + width)            # her örnek için ayrı maske
            x = x.masked_fill(mask, 0.0)
    return x
