"""Son modelin makale tarzı rastgele bölmede ölçümü (Adım 4 ile karşılaştırma).

Kullanım (önce: scripts/extract_multicorpus_features.py):
    python scripts/run_random_final.py
    python scripts/run_random_final.py --models WavLM2-RC+NK

Amaç: Son model (WavLM2-RC, WavLM2-RC+NK) konuşmacı sızıntısı olan rastgele bölmede ne kadar
başarılı? Adım 4'teki modellerle (CNN-LSTM %82.0, Co-LSTM %57.2) aynı koşulda karşılaştırmak.

Bölme: Adım 4 ile birebir aynı. metadata.csv sırasındaki RAVDESS konuşma kayıtları
random_split_with_val ile %70 / %10 / %20 bölünür (tohum 42-46); test kayıtları aynıdır.
Eğitim: run_multicorpus.py ile aynı. CREMA-D'nin 82 konuşmacısı eğitime, 9 konuşmacısı
doğrulamaya eklenir; maskeli kayıp, veri seti × sınıf dengeli örnekleme, artırılmış görünümler
ve 5 tohum topluluğu kullanılır. Test yalnızca RAVDESS kayıtlarıdır.

Not: Bu protokolde aynı oyuncu hem eğitimde hem testte bulunur; sonuç konuşmacı sızıntısı
içerir ve gerçek kullanımı göstermez. Gerçekçi sonuç 6 katlı konuşmacıdan bağımsız testtir.

Sonuç: results/metrics/step4_random_final_metrics.csv
"""

import argparse
import time

import numpy as np
import pandas as pd

from voicemood.config import METRICS_DIR, PROCESSED_DIR, SEED, get_device
from voicemood.experiment import MODELS
from voicemood.multicorpus import N_CREMAD_VAL, predict_proba_heads, prepare, sample_weights, train_head
from voicemood.splits import random_split_with_val
from voicemood.torch_data import encode_labels
from voicemood.train import compute_metrics

FINAL_MODELS = ["WavLM2-RC+NK", "WavLM2-RC"]
SEEDS = [42, 43, 44, 45, 46]   # Adım 4 ile aynı tohumlar
PATH = METRICS_DIR / "step4_random_final_metrics.csv"


def cremad_split(meta):
    """CREMA-D'nin sabit doğrulama konuşmacıları (multicorpus.splits ile aynı seçim)."""
    cre = np.flatnonzero(meta["corpus"] == "cremad")
    speakers = np.random.default_rng(SEED).permutation(sorted(meta["speaker"].iloc[cre].unique()))
    val = cre[np.isin(meta["speaker"].iloc[cre], speakers[:N_CREMAD_VAL])]
    return np.setdiff1d(cre, val), val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=FINAL_MODELS, choices=FINAL_MODELS)
    args = parser.parse_args()
    device = get_device()

    old = pd.read_csv(PROCESSED_DIR / "metadata.csv")   # Adım 4'teki kayıt sırası
    y_old = encode_labels(old["emotion"])
    rows = []
    for name in args.models:
        meta, views, y, allowed = prepare(name)
        position = {p: i for i, p in enumerate(meta["path"])}
        rav = np.array([position[p] for p in old["path"]])   # Adım 4 sırası → çok kaynaklı tablo indeksi
        assert (y[rav] == y_old).all()
        cre_train, cre_val = cremad_split(meta)
        groups = meta["corpus"].to_numpy()
        for seed in SEEDS:
            start = time.time()
            tr, va, te = random_split_with_val(y_old, seed=seed)
            train_idx = np.concatenate([rav[tr], cre_train])
            val_idx = np.concatenate([rav[va], cre_val])
            test_idx = rav[te]
            weights = sample_weights(meta, train_idx)
            models = []
            for k in range(MODELS[name]["n_seeds"]):
                model, scaler, _ = train_head(name, views, y, allowed, weights, train_idx, val_idx,
                                              groups[val_idx], seed + 1000 * k, device)
                models.append(model)
            probs = predict_proba_heads(models, scaler, views[0][test_idx], device)
            metrics = compute_metrics(y[test_idx], probs.argmax(axis=1))
            rows.append({"model": name, "run": seed, "seed": seed, **metrics, "seconds": time.time() - start})
            print(f"{name:13s} | tohum {seed} | doğruluk {metrics['accuracy']:.4f} | UAR {metrics['uar']:.4f} "
                  f"| {time.time() - start:.0f} sn", flush=True)
            pd.DataFrame(rows).to_csv(PATH, index=False)

    summary = pd.DataFrame(rows).groupby("model")[["accuracy", "f1", "uar"]].agg(["mean", "std"])
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
