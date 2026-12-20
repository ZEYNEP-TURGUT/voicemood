"""Nötr kalibrasyon için kaç kayıt gerekir? (Adım 8a)

Kullanım:
    python scripts/eval_calibration_size.py

Çapraz doğrulamada (Adım 5d) her test konuşmacısı kendi 3–4 nötr kaydıyla kalibre edildi.
Arayüzde ise kullanıcı büyük olasılıkla yalnızca 1–2 nötr cümle okuyacak. Bu betik, kaydedilmiş
WavLM+NK-A5+GA modellerini (6 tur) test konuşmacısının yalnızca k rastgele nötr kaydıyla
kalibre ederek değerlendirir. Kalibrasyonda kullanılan kayıtların kendisi değerlendirmeye
katılmaz (arayüzde de kalibrasyon cümlesi sınıflandırılmaz). Rastgele seçim 10 kez tekrarlanır.

Çıktı: results/metrics/step8_calibration_size.csv
"""

import numpy as np
import pandas as pd

from voicemood.config import METRICS_DIR, MODELS_DIR, SEED, get_device
from voicemood.experiment import load_predictor, load_ravdess_features
from voicemood.splits import speaker_folds
from voicemood.torch_data import encode_labels

MODEL = "WavLM+NK-A5+GA"
N_REPEATS = 10


def main():
    meta, features = load_ravdess_features()
    y = encode_labels(meta["emotion"])
    X = features["wavlm"].astype(np.float32)
    actors, neutral = features["actor"], features["neutral"]
    device = get_device()
    rng = np.random.default_rng(SEED)

    rows = []
    for run, (_, _, test_idx) in enumerate(speaker_folds(meta["actor"])):
        predict = load_predictor(MODEL, MODELS_DIR / "step5_speaker" / f"{MODEL}_run{run}", device)
        for k in [1, 2, 3]:
            for repeat in range(N_REPEATS):
                correct, total = 0, 0
                for actor in np.unique(actors[test_idx]):
                    rows_actor = test_idx[actors[test_idx] == actor]
                    reference = rng.choice(rows_actor[neutral[rows_actor]], size=k, replace=False)
                    evaluated = np.setdiff1d(rows_actor, reference)
                    X_cal = X[evaluated] - X[reference].mean(axis=0)       # kişinin nötr ortalamasına göre
                    correct += (predict(X_cal) == y[evaluated]).sum()
                    total += len(evaluated)
                rows.append({"run": run, "k": k, "repeat": repeat, "accuracy": correct / total})
        print(f"tur {run} tamam")

    results = pd.DataFrame(rows)
    out = METRICS_DIR / "step8_calibration_size.csv"
    results.to_csv(out, index=False)
    per_k = results.groupby(["k", "repeat"])["accuracy"].mean().groupby("k").agg(["mean", "std"])
    print("\nKalibrasyon kaydı sayısına göre doğruluk (6 turun ortalaması; std: rastgele seçimler arası):")
    print(per_k.round(4).to_string())
    print(f"\nKaydedildi: {out}")


if __name__ == "__main__":
    main()
