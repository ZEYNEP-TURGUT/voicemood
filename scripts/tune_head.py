"""WavLM sınıflandırıcısının ayarlarını (hiperparametre) DOĞRULAMA kümesinde seçer (Adım 5d).

Kullanım:
    python scripts/tune_head.py                       # WavLM+NK
    python scripts/tune_head.py --model WavLM-L+NK

Denenen ayarlar:
    hidden   gizli katmandaki nöron sayısı (sınıflandırıcının büyüklüğü)
    dropout  eğitimde rastgele kapatılan nöron oranı (ezberlemeye karşı)
    lr       öğrenme hızı (her adımda ağırlıkların ne kadar değiştiği)

Test kümesine hiç bakılmaz. Her ayar 6 konuşmacıdan bağımsız turun her birinde eğitim
oyuncularıyla eğitilir ve o turun 2 DOĞRULAMA oyuncusunda ölçülür. 6 turun doğrulama
oyuncuları birlikte 12 farklı kişidir (720 kayıt). En yüksek ortalama doğrulama UAR'ını
veren ayar seçilir. Testte ayar seçmek, test sonucunu iyimser gösterirdi.

Çıktı: results/metrics/step5_tuning_{model}.csv
"""

import argparse
import itertools
from functools import partial

import pandas as pd

from voicemood.config import METRICS_DIR, SEED, get_device
from voicemood.experiment import MODELS, load_ravdess_features, model_inputs, train_torch_model
from voicemood.splits import speaker_folds
from voicemood.torch_data import encode_labels, make_loader
from voicemood.train import compute_metrics, predict

GRID = {"hidden": [128, 256, 512], "dropout": [0.2, 0.3, 0.5], "lr": [1e-3, 3e-4]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="WavLM+NK", choices=[m for m in MODELS if m.startswith("WavLM")])
    args = parser.parse_args()

    meta, features = load_ravdess_features()
    y = encode_labels(meta["emotion"])
    folds = speaker_folds(meta["actor"])
    device = get_device()
    base = MODELS[args.model]
    X = model_inputs(args.model, features)

    rows = []
    for hidden, dropout, lr in itertools.product(*GRID.values()):
        spec = dict(base, lr=lr, build=partial(base["build"], hidden=hidden, dropout=dropout))
        for k, (train_idx, val_idx, test_idx) in enumerate(folds):
            model, scaler, _ = train_torch_model(spec, X, y, train_idx, val_idx, test_idx, SEED + k, device)
            val_pred, _ = predict(model, make_loader(scaler.transform(X[val_idx]), y[val_idx], 64), device)
            m = compute_metrics(y[val_idx], val_pred)
            rows.append({"hidden": hidden, "dropout": dropout, "lr": lr, "run": k,
                         "val_accuracy": m["accuracy"], "val_uar": m["uar"]})
        last = pd.DataFrame(rows[-len(folds):])
        print(f"hidden {hidden:3d} | dropout {dropout:.1f} | lr {lr:.0e} | "
              f"doğrulama UAR {last['val_uar'].mean():.4f} | doğruluk {last['val_accuracy'].mean():.4f}")

    results = pd.DataFrame(rows)
    out = METRICS_DIR / f"step5_tuning_{args.model}.csv"
    results.to_csv(out, index=False)
    summary = results.groupby(list(GRID))[["val_uar", "val_accuracy"]].mean().sort_values("val_uar", ascending=False)
    print("\nEn iyi 5 ayar (doğrulama):\n" + summary.head().round(4).to_string())
    print(f"\nKaydedildi: {out}")


if __name__ == "__main__":
    main()
