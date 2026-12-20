"""Farklı veri setinde (TESS) değerlendirme yardımcıları (Adım 8b, 9).

TESS'te 7 duygu var; "sakin" (calm) yok. Model 8 duygudan birini seçtiği için iki yol var:
    maskesiz   Model "sakin" derse bu tahmin "nötr" sayılır (iki duygu birbirine çok yakın).
    maskeli    "Sakin"in olasılığı 0 yapılır ve kalan 7 olasılık toplamı 1 olacak şekilde
               yeniden ölçeklenir. Yani model, TESS'te var olan 7 duygu arasından seçim yapar.
Kalibrasyonlu modelde her konuşmacının 3 rastgele nötr kaydı kalibrasyon için kullanılır ve
değerlendirmeden çıkarılır; seçim 10 kez tekrarlanır ve sonuçların ortalaması alınır.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
from tqdm import tqdm

from voicemood.config import PROCESSED_DIR, RAW_DIR, SEED
from voicemood.features import load_audio, normalize_loudness, trim_silence

N_REPEATS = 10
N_CALIBRATION = 3


def tess_metadata():
    meta = pd.read_csv(PROCESSED_DIR / "paper_metadata.csv")
    return meta[meta["corpus"] == "tess"].reset_index(drop=True)


def tess_features(recognizer, tess, loudness):
    """TESS kayıtlarının WavLM temsilleri [2800, 13, 768]. Ön işlemeye göre ayrı önbellek dosyası."""
    path = PROCESSED_DIR / ("tess_wavlm_loudness_features.npz" if loudness else "tess_wavlm_features.npz")
    if path.exists():
        return np.load(path)["X"]
    X = []
    for p in tqdm(tess["path"], desc=f"TESS (ses seviyesi normalizasyonu: {'var' if loudness else 'yok'})"):
        y = trim_silence(load_audio(RAW_DIR / p))
        X.append(recognizer.embed(normalize_loudness(y) if loudness else y))
    X = np.stack(X)
    np.savez_compressed(path, X=X)
    return X


def mask_calm(probs, emotions):
    """"Sakin"in olasılığını sıfırla ve kalan 7 duyguyu toplamı 1 olacak şekilde yeniden ölçekle."""
    probs = probs.copy()
    probs[:, emotions.index("calm")] = 0.0
    return probs / probs.sum(axis=1, keepdims=True)


def scores(y_true, probs, emotions, masked):
    """Doğruluk (sakin = nötr), 7 duygu üzerinden UAR ve "iğrenmiş" tahmin oranı."""
    if masked:
        probs = mask_calm(probs, emotions)
    y_pred = np.array([emotions[i] for i in probs.argmax(axis=1)])
    y_pred = np.where(y_pred == "calm", "neutral", y_pred)
    labels = sorted(set(y_true))
    return {"accuracy": (y_pred == y_true).mean(),
            "uar": recall_score(y_true, y_pred, labels=labels, average="macro"),
            "disgust_rate": (y_pred == "disgust").mean()}, y_pred


def evaluate_tess(recognizer, X, tess, masked):
    """Kalibrasyonsuz ve kalibrasyonlu (3 nötr kayıt, 10 tekrar) sonuçlar.

    Döndürür: (özet satırları, kayıt bazında tahmin satırları)
    """
    emotions = recognizer.emotions
    y_true = tess["emotion"].to_numpy()
    rows, pred_rows = [], []

    m, y_pred = scores(y_true, recognizer.predict(X), emotions, masked)
    rows.append({"calibration": "yok", **m})
    pred_rows += [{"calibration": "yok", "path": p, "speaker": s, "y_true": t, "y_pred": q}
                  for p, s, t, q in zip(tess["path"], tess["speaker"], y_true, y_pred)]

    rng = np.random.default_rng(SEED)
    repeats = []
    for repeat in range(N_REPEATS):
        probs = np.full((len(tess), len(emotions)), np.nan)
        evaluated = np.zeros(len(tess), dtype=bool)
        for speaker in tess["speaker"].unique():
            rows_speaker = np.flatnonzero(tess["speaker"] == speaker)
            neutral_rows = rows_speaker[y_true[rows_speaker] == "neutral"]
            reference = rng.choice(neutral_rows, size=N_CALIBRATION, replace=False)
            keep = np.setdiff1d(rows_speaker, reference)
            probs[keep] = recognizer.predict(X[keep], X[reference].mean(axis=0))
            evaluated[keep] = True
        m, y_pred = scores(y_true[evaluated], probs[evaluated], emotions, masked)
        repeats.append(m)
        if repeat == 0:
            pred_rows += [{"calibration": f"{N_CALIBRATION} nötr kayıt", "path": p, "speaker": s, "y_true": t,
                           "y_pred": q}
                          for p, s, t, q in zip(tess["path"][evaluated], tess["speaker"][evaluated],
                                                y_true[evaluated], y_pred)]
    rows.append({"calibration": f"{N_CALIBRATION} nötr kayıt", **pd.DataFrame(repeats).mean().to_dict()})
    return rows, pred_rows
