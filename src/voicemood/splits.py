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


def random_split_with_val(labels, test_size=0.2, val_size=0.1, seed=SEED):
    """Rastgele eğitim / doğrulama / test bölmesi (Adım 4).

    Önce %20 test ayrılır. Kalan %80'in içinden toplam verinin %10'u kadarı doğrulama
    kümesi olur (eğitim %70, doğrulama %10, test %20). Doğrulama kümesi en iyi epoch'u
    seçmek için kullanılır; böylece test kümesine yalnızca en sonda bir kez bakılır.
    """
    labels = np.asarray(labels)
    train_val_idx, test_idx = random_split(labels, test_size=test_size, seed=seed)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size / (1 - test_size),
        stratify=labels[train_val_idx],
        random_state=seed,
    )
    return train_idx, val_idx, test_idx


def speaker_folds(actors, n_folds=6, seed=SEED):
    """Konuşmacıdan bağımsız çapraz doğrulama (Adım 5): Test konuşmacılarını model hiç duymaz.

    RAVDESS'teki 24 oyuncu (12 erkek, 12 kadın) 6 gruba ayrılır. Her grupta 2 erkek ve
    2 kadın vardır. Her turda (fold):
        test       → bir grubun 4 oyuncusu         (1440'ın ~240 kaydı)
        doğrulama  → sonraki gruptan 1 erkek + 1 kadın  (~120 kayıt)
        eğitim     → kalan 18 oyuncu               (~1080 kayıt)
    6 tur sonunda her oyuncu tam bir kez test kümesinde yer almış olur.

    Cinsiyet dengesi neden önemli? Erkek ve kadın sesleri frekans bakımından farklıdır.
    Test grubunda yalnızca kadınlar olsaydı, sonuç "yeni konuşmacı" etkisiyle
    "cinsiyet" etkisini birbirine karıştırırdı.

    actors: her kaydın oyuncu numarası (1..24; tek sayılar erkek, çift sayılar kadın)
    Döndürür: [(train_idx, val_idx, test_idx), ...] uzunluğu n_folds
    """
    actors = np.asarray(actors)
    rng = np.random.default_rng(seed)
    males = rng.permutation(sorted(a for a in set(actors) if a % 2 == 1))
    females = rng.permutation(sorted(a for a in set(actors) if a % 2 == 0))
    per_fold = len(males) // n_folds                       # her gruptan 2 erkek, 2 kadın

    folds = []
    for k in range(n_folds):
        test_actors = [*males[k * per_fold:(k + 1) * per_fold], *females[k * per_fold:(k + 1) * per_fold]]
        nxt = (k + 1) % n_folds
        val_actors = [males[nxt * per_fold], females[nxt * per_fold]]
        test_idx = np.flatnonzero(np.isin(actors, test_actors))
        val_idx = np.flatnonzero(np.isin(actors, val_actors))
        train_idx = np.flatnonzero(~np.isin(actors, test_actors + val_actors))
        folds.append((train_idx, val_idx, test_idx))
    return folds
