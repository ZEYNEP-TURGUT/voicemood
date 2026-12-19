"""Veriyi eğitim ve test kümelerine bölme yöntemleri.

Bölme yöntemi sonucu doğrudan etkiler. Projede iki protokolü karşılaştıracağız:

    random_split   Kayıtlar rastgele bölünür (referans makalenin yöntemi). Aynı konuşmacının
                   kayıtları hem eğitimde hem testte bulunabilir → model sesi "tanıyabilir".
    speaker_split  Konuşmacılar bölünür (Adım 5). Testteki konuşmacıları model hiç duymamıştır.
"""

import numpy as np
from sklearn.model_selection import train_test_split

from voicemood.config import SEED


def random_split(labels, test_size=0.2, seed=SEED):
    """Kayıtları rastgele %80 eğitim / %20 test olarak böler ve indeksleri döndürür.

    stratify=labels: Her duygunun oranı eğitim ve testte aynı kalır.
    Örneğin nötr verinin %5'iyse, test kümesinin de yaklaşık %5'i nötr olur.
    """
    indices = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        indices, test_size=test_size, stratify=labels, random_state=seed
    )
    return train_idx, test_idx
