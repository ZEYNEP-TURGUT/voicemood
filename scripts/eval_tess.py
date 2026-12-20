"""Farklı bir veri setinde test: Son modeller TESS'te (Adım 8b).

Kullanım:
    python scripts/eval_tess.py              (ilk çalıştırmada WavLM temsilleri çıkarılır, ~1 dk)
    python scripts/eval_tess.py --diagnose   (Adım 9: "sakin" maskesi × ses seviyesi normalizasyonu,
                                              4 kombinasyon → results/metrics/step9_tess_diagnosis.csv)

Son modeller (models/final/) yalnızca RAVDESS konuşma kayıtlarıyla eğitildi. TESS (Toronto
Emotional Speech Set) ise farklı bir stüdyoda, farklı iki konuşmacıyla (26 ve 64 yaşında iki
kadın) kaydedildi. Her kayıt "Say the word ___" cümlesinden oluşur. Modelin bu kayıtları
hiç duymadığı için bu test, yeni bir ortama ve yeni insanlara genellemeyi ölçer
(cross-corpus).

TESS'te 7 duygu var; "sakin" (calm) yok. Model 8 duygudan birini seçer:
    katı doğruluk       "sakin" tahminleri yanlış sayılır
    sakin = nötr        "sakin" tahminleri "nötr" kabul edilir (iki duygu birbirine çok yakın)
Kalibrasyonlu modelde her konuşmacının 3 rastgele nötr kaydı kalibrasyon için kullanılır ve
değerlendirmeden çıkarılır; seçim 10 kez tekrarlanır.

Çıktılar: results/metrics/step8_tess.csv (özet), step8_tess_predictions.csv (kayıt bazında)
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
from tqdm import tqdm

from voicemood.config import METRICS_DIR, PROCESSED_DIR, RAW_DIR, SEED
from voicemood.crosscorpus import evaluate_tess, tess_features, tess_metadata
from voicemood.features import load_audio, trim_silence
from voicemood.inference import EmotionRecognizer

FEATURES_PATH = PROCESSED_DIR / "tess_wavlm_features.npz"
N_REPEATS = 10
N_CALIBRATION = 3


def scores(y_true, probs, emotions):
    """Katı doğruluk, sakin = nötr doğruluğu ve 7 duygu üzerinden UAR."""
    y_pred = np.array([emotions[i] for i in probs.argmax(axis=1)])
    merged = np.where(y_pred == "calm", "neutral", y_pred)
    labels = sorted(set(y_true))
    return {"accuracy": (y_pred == y_true).mean(), "accuracy_calm_as_neutral": (merged == y_true).mean(),
            "uar": recall_score(y_true, merged, labels=labels, average="macro")}, y_pred


def diagnose():
    """Yeniden eğitim olmadan hızlı teşhis: Son modeller (Adım 8a) aynı kalır, yalnızca
    değerlendirme ("sakin" maskesi) ve ön işleme (ses seviyesi normalizasyonu) değişir."""
    tess = tess_metadata()
    recognizer = EmotionRecognizer()
    rows = []
    for loudness in (False, True):
        X = tess_features(recognizer, tess, loudness)
        for masked in (False, True):
            summary, _ = evaluate_tess(recognizer, X, tess, masked)
            rows += [{"loudness_norm": loudness, "calm_mask": masked, **r} for r in summary]
    result = pd.DataFrame(rows)
    result.to_csv(METRICS_DIR / "step9_tess_diagnosis.csv", index=False)
    print(result.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnose", action="store_true")
    if parser.parse_args().diagnose:
        return diagnose()
    meta = pd.read_csv(PROCESSED_DIR / "paper_metadata.csv")
    tess = meta[meta["corpus"] == "tess"].reset_index(drop=True)
    recognizer = EmotionRecognizer()
    emotions = recognizer.emotions

    if FEATURES_PATH.exists():
        X = np.load(FEATURES_PATH)["X"]
    else:
        X = np.stack([recognizer.embed(trim_silence(load_audio(RAW_DIR / p))) for p in tqdm(tess["path"], desc="TESS")])
        np.savez_compressed(FEATURES_PATH, X=X)
    y_true = tess["emotion"].to_numpy()

    rows, pred_rows = [], []
    probs = recognizer.predict(X)                                         # kalibrasyonsuz
    m, y_pred = scores(y_true, probs, emotions)
    rows.append({"model": recognizer.plain_name, "calibration": "yok", **m})
    pred_rows += [{"model": recognizer.plain_name, "path": p, "speaker": s, "y_true": t, "y_pred": q}
                  for p, s, t, q in zip(tess["path"], tess["speaker"], y_true, y_pred)]

    rng = np.random.default_rng(SEED)
    repeats = []
    for repeat in range(N_REPEATS):                                       # 3 nötr kayıtla kalibrasyon
        probs = np.full((len(tess), len(emotions)), np.nan)
        evaluated = np.zeros(len(tess), dtype=bool)
        for speaker in tess["speaker"].unique():
            rows_speaker = np.flatnonzero(tess["speaker"] == speaker)
            neutral_rows = rows_speaker[y_true[rows_speaker] == "neutral"]
            reference = rng.choice(neutral_rows, size=N_CALIBRATION, replace=False)
            keep = np.setdiff1d(rows_speaker, reference)
            probs[keep] = recognizer.predict(X[keep], X[reference].mean(axis=0))
            evaluated[keep] = True
        m, y_pred = scores(y_true[evaluated], probs[evaluated], emotions)
        repeats.append(m)
        if repeat == 0:
            pred_rows += [{"model": recognizer.calibrated_name, "path": p, "speaker": s, "y_true": t, "y_pred": q}
                          for p, s, t, q in zip(tess["path"][evaluated], tess["speaker"][evaluated],
                                                y_true[evaluated], y_pred)]
    rows.append({"model": recognizer.calibrated_name, "calibration": f"{N_CALIBRATION} nötr kayıt",
                 **pd.DataFrame(repeats).mean().to_dict()})

    summary = pd.DataFrame(rows)
    summary.to_csv(METRICS_DIR / "step8_tess.csv", index=False)
    predictions = pd.DataFrame(pred_rows)
    predictions.to_csv(METRICS_DIR / "step8_tess_predictions.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print("\nDuygu bazında recall (kalibrasyonsuz model):")
    p = predictions[predictions["model"] == recognizer.plain_name]
    print(p.assign(correct=p.y_true == p.y_pred).groupby("y_true")["correct"].mean().round(3).to_string())
    print("\nEn sık tahminler (kalibrasyonsuz):", p["y_pred"].value_counts().to_dict())


if __name__ == "__main__":
    main()
