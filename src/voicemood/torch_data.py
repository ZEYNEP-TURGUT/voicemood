"""NumPy dizilerini PyTorch'un anlayacağı biçime getirmek: Dataset ve DataLoader.

    Dataset     "i. örneği ver" sorusuna cevap veren nesne: (öznitelik, etiket) döndürür.
    DataLoader  Dataset'ten örnekleri alıp karıştırır ve mini-batch'ler (ör. 32'şerli) hâlinde verir.

Eğitim döngüsü yalnızca DataLoader'ı görür. Böylece aynı döngü hem 40 sayılık MFCC
vektörleriyle (Adım 3) hem de [64, 301] boyutlu spektrogramlarla (Adım 4) çalışır.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from voicemood.config import EMOTION_NAMES, SEED


def encode_labels(emotions):
    """Duygu adlarını sayılara çevirir: 'neutral' → 0, 'calm' → 1, ... 'surprised' → 7.

    Kayıp fonksiyonu (CrossEntropyLoss) etiketleri metin değil, sınıf numarası olarak ister.
    """
    lookup = {name: i for i, name in enumerate(EMOTION_NAMES)}
    return np.array([lookup[e] for e in emotions], dtype=np.int64)


class Standardizer:
    """Her özniteliği ortalaması 0, standart sapması 1 olacak şekilde ölçekler.

    Ortalama ve standart sapma YALNIZCA eğitim verisinden hesaplanır (fit), sonra aynı
    değerler test verisine de uygulanır (transform). Test verisinin istatistiklerini
    kullanmak, modelin testten "bilgi sızdırması" (data leakage) olurdu.

    axis: İstatistiğin hangi eksenler boyunca hesaplanacağı.
        [N, 40] MFCC vektörleri için axis=0        → her katsayının kendi ortalaması
        [N, 64, 301] spektrogramlar için axis=(0, 2) → her mel bandının kendi ortalaması
                                                       (tüm kayıtlar ve tüm zaman boyunca)
    """

    def __init__(self, axis=0):
        self.axis = axis

    def fit(self, X):
        self.mean = X.mean(axis=self.axis, keepdims=True)
        self.std = X.std(axis=self.axis, keepdims=True) + 1e-8  # sıfıra bölmeyi önle
        return self

    def transform(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)


class FeatureDataset(Dataset):
    """Öznitelik dizisini ve etiketleri tutan PyTorch Dataset'i."""

    def __init__(self, features, labels):
        self.features = torch.from_numpy(np.asarray(features, dtype=np.float32))
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))

    def __len__(self):
        # DataLoader kaç örnek olduğunu buradan öğrenir
        return len(self.labels)

    def __getitem__(self, i):
        # DataLoader her örnek için bunu çağırır, sonra örnekleri batch'e yığar
        return self.features[i], self.labels[i]


def make_loader(features, labels, batch_size=32, shuffle=False, seed=SEED):
    """Dataset'i DataLoader'a sarar. Eğitimde shuffle=True: her epoch'ta sıra değişir."""
    generator = torch.Generator().manual_seed(seed)  # karıştırma da tekrarlanabilir olsun
    return DataLoader(
        FeatureDataset(features, labels), batch_size=batch_size, shuffle=shuffle, generator=generator
    )


class MultiViewDataset(Dataset):
    """Her kaydın birden fazla "görünümü" olan Dataset (gürültüyle veri artırma, Adım 6).

    views: [V, N, ...] → aynı N kaydın V farklı hâli (ör. temiz + 2 gürültülü kopya).
    Her çağrıda görünümlerden biri rastgele seçilir. Böylece model her epoch'ta bir kaydı
    bazen temiz, bazen farklı gürültü türü ve seviyesiyle görür; epoch uzunluğu değişmez.
    """

    def __init__(self, views, labels):
        self.views = torch.from_numpy(np.asarray(views, dtype=np.float32))
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        v = torch.randint(len(self.views), (1,)).item()
        return self.views[v, i], self.labels[i]


def make_multiview_loader(views, labels, batch_size=32, seed=SEED):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(MultiViewDataset(views, labels), batch_size=batch_size, shuffle=True, generator=generator)
