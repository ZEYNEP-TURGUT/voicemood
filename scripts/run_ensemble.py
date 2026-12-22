"""Topluluk (ensemble) modelleri (Adım 5d): Birden fazla modelin olasılıklarının ortalaması.

Kullanım:
    python scripts/run_ensemble.py

Farklı modeller farklı hatalar yapar: CNN-LSTM spektrogramdaki desenlere, WavLM önceden
öğrendiği konuşma temsillerine bakar. Olasılıkların ortalaması alındığında bir modelin
emin olmadığı yerde diğeri karar verebilir. Yeni bir eğitim gerekmez: Adım 5'te kaydedilen
modeller kullanılır. Değerlendirme aynı 6 konuşmacıdan bağımsız turda yapılır.

Sonuçlar step5_speaker_{metrics,predictions}.csv dosyalarına "A + B" adıyla eklenir.
"""

import numpy as np
import pandas as pd

from voicemood.config import METRICS_DIR, MODELS_DIR, get_device
from voicemood.experiment import artifact_exists, load_predictor, load_ravdess_features, model_inputs
from voicemood.splits import speaker_folds
from voicemood.torch_data import encode_labels
from voicemood.train import compute_metrics

ENSEMBLES = [
    ["CNN", "CNN-LSTM"],
    ["WavLM", "CNN-LSTM"],
    ["WavLM+KN", "CNN-LSTM+KN"],
]
NAME = "step5_speaker"


def main():
    meta, features = load_ravdess_features()
    y = encode_labels(meta["emotion"])
    folds = speaker_folds(meta["actor"])
    device = get_device()
    model_dir = MODELS_DIR / NAME

    metrics = pd.read_csv(METRICS_DIR / f"{NAME}_metrics.csv")
    predictions = pd.read_csv(METRICS_DIR / f"{NAME}_predictions.csv")
    new_metrics, new_predictions = [], []

    for members in ENSEMBLES:
        name = " + ".join(members)
        if not all(artifact_exists(model_dir / f"{m}_run{run}") for m in members for run in range(len(folds))):
            print(f"Atlanıyor (model eksik): {name}")
            continue
        inputs = {m: model_inputs(m, features) for m in members}
        for run, (_, _, test_idx) in enumerate(folds):
            probs = np.mean([load_predictor(m, model_dir / f"{m}_run{run}", device, proba=True)(inputs[m][test_idx])
                             for m in members], axis=0)
            y_pred = probs.argmax(axis=1)
            new_metrics.append({"model": name, "run": run, **compute_metrics(y[test_idx], y_pred)})
            new_predictions += [{"model": name, "run": run, "index": i, "y_true": t, "y_pred": p}
                                for i, t, p in zip(test_idx, y[test_idx], y_pred)]
        acc = pd.DataFrame([r for r in new_metrics if r["model"] == name])["accuracy"]
        print(f"{name:25s} doğruluk {acc.mean():.4f} ± {acc.std():.4f}")

    names = {r["model"] for r in new_metrics}
    metrics = pd.concat([metrics[~metrics.model.isin(names)], pd.DataFrame(new_metrics)])
    predictions = pd.concat([predictions[~predictions.model.isin(names)], pd.DataFrame(new_predictions)])
    metrics.to_csv(METRICS_DIR / f"{NAME}_metrics.csv", index=False)
    predictions.to_csv(METRICS_DIR / f"{NAME}_predictions.csv", index=False)


if __name__ == "__main__":
    main()
