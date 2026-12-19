"""Deney 0b: Referans makalenin Co-LSTM modelini PyTorch ile yeniden üretmek.

Kullanım:
    python scripts/train_co_lstm.py                 # 5 tohum, 50 epoch
    python scripts/train_co_lstm.py --seeds 42 --epochs 5    # hızlı deneme

Makaledeki ayarlar: 40 MFCC ortalaması, rastgele %80/%20 bölme, AdaBound,
50 epoch, varsayılan batch boyutu (Keras'ta 32), sparse categorical cross-entropy.

Çıktılar:
    results/metrics/paper_co_lstm.csv            her tohum için test metrikleri
    results/metrics/paper_co_lstm_history.csv    her epoch'un kayıp/doğruluk değerleri
    results/metrics/paper_co_lstm_predictions.csv  test örneklerinin tahminleri (hata analizi için)
    models/co_lstm_seed{N}.pt                    eğitilmiş ağırlıklar
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch

from voicemood.config import METRICS_DIR, MODELS_DIR, PROCESSED_DIR, get_device
from voicemood.models.co_lstm import CoLSTM
from voicemood.optim import AdaBound
from voicemood.splits import random_split
from voicemood.torch_data import Standardizer, encode_labels, make_loader
from voicemood.train import compute_metrics, fit, predict, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    df = pd.read_csv(PROCESSED_DIR / "paper_metadata.csv")
    X = np.load(PROCESSED_DIR / "paper_features.npz")["X"]
    y = encode_labels(df["emotion"])
    device = get_device()
    print(f"Cihaz: {device} | {len(y)} örnek | {args.epochs} epoch | tohumlar {args.seeds}\n")

    metric_rows, history_rows, prediction_rows = [], [], []
    for seed in args.seeds:
        set_seed(seed)
        train_idx, test_idx = random_split(y, seed=seed)
        scaler = Standardizer().fit(X[train_idx])
        train_loader = make_loader(scaler.transform(X[train_idx]), y[train_idx], args.batch_size, shuffle=True, seed=seed)
        test_loader = make_loader(scaler.transform(X[test_idx]), y[test_idx], args.batch_size)

        model = CoLSTM()
        optimizer = AdaBound(model.parameters(), lr=1e-3, final_lr=0.1)

        print(f"--- seed {seed} ---")
        start = time.time()
        history = fit(model, train_loader, test_loader, optimizer, args.epochs, device)
        y_pred, y_true = predict(model, test_loader, device)
        metrics = compute_metrics(y_true, y_pred)
        print(f"  test doğruluğu {metrics['accuracy']:.4f} | UAR {metrics['uar']:.4f} | {time.time() - start:.0f} sn\n")

        metric_rows.append({"model": "Co-LSTM", "seed": seed, **metrics})
        # select_best=False olduğu için eval_loss burada test kaybıdır
        for h in history:
            h["test_loss"] = h.pop("eval_loss")
            history_rows.append({"seed": seed, **h})
        prediction_rows += [{"seed": seed, "index": i, "y_true": t, "y_pred": p}
                            for i, t, p in zip(test_idx, y_true, y_pred)]
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), MODELS_DIR / f"co_lstm_seed{seed}.pt")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(metric_rows)
    results.to_csv(METRICS_DIR / "paper_co_lstm.csv", index=False)
    pd.DataFrame(history_rows).to_csv(METRICS_DIR / "paper_co_lstm_history.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(METRICS_DIR / "paper_co_lstm_predictions.csv", index=False)

    summary = results[["accuracy", "precision", "recall", "f1", "uar"]].agg(["mean", "std"])
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
