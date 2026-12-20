"""Adım 9: Yeni ön işleme + ortam artırması (+ CREMA-D) ile eğitim, son modeller ve karşılaştırma.

Kullanım (önce: scripts/extract_multicorpus_features.py):
    python scripts/run_multicorpus.py                 # hepsi: cv → final → report
    python scripts/run_multicorpus.py --phase cv      # yalnızca 6 katlı konuşmacı testi
    python scripts/run_multicorpus.py --models WavLM2-R WavLM2-R+NK

Aşamalar:
    cv      RAVDESS'in 6 konuşmacı turu (Adım 5 ile aynı oyuncular), her model 5 tohum.
            → results/metrics/step9_multicorpus_{metrics,predictions,history}.csv
            → models/step9_multicorpus/{model}_run{tur}.pt   (arayüzdeki RAVDESS örnekleri için)
    final   Tüm veriyle son modeller; epoch sayısı = CV'deki en iyi epoch'ların ortancası (Adım 8a gibi)
            → models/final_v2_{R,RC}/   (kalibrasyonlu + kalibrasyonsuz, config.json)
    report  (a) mevcut model, (b) yalnızca RAVDESS, (c) RAVDESS + CREMA-D: RAVDESS 6 kat ve TESS
            → results/metrics/step9_tess.csv (ayrıntılı), step9_summary.csv (özet tablo)
"""

import argparse
import json
import math
import time
from datetime import date

import numpy as np
import pandas as pd

from voicemood.config import EMOTION_NAMES, METRICS_DIR, MODELS_DIR, SEED, get_device
from voicemood.crosscorpus import evaluate_tess, tess_features, tess_metadata
from voicemood.experiment import MODELS, artifact_exists, drop_run, save_artifact
from voicemood.features import TARGET_DBFS
from voicemood.inference import EmotionRecognizer
from voicemood.multicorpus import CV_NAME, predict_proba_heads, prepare, sample_weights, splits, train_head
from voicemood.pretrained import WAVLM_NAME
from voicemood.train import compute_metrics

V2_MODELS = ["WavLM2-R+NK", "WavLM2-R", "WavLM2-RC+NK", "WavLM2-RC"]
PATHS = {kind: METRICS_DIR / f"{CV_NAME}_{kind}.csv" for kind in ("metrics", "predictions", "history")}
CONFIDENCE_THRESHOLD = 0.5


def run_cv(names, device):
    rows = {k: pd.read_csv(p).to_dict("records") if p.exists() else [] for k, p in PATHS.items()}
    done = {(r["model"], r["run"]) for r in rows["metrics"]}
    for name in names:
        def complete(run):   # sonuç CSV'de var ve model dosyası diskte (GitHub'dan yeni indirilen repoda yok)
            return (name, run) in done and artifact_exists(MODELS_DIR / CV_NAME / f"{name}_run{run}")
        if all(complete(k) for k in range(6)):
            continue
        meta, views, y, allowed = prepare(name)
        groups = meta["corpus"].to_numpy()
        for run, (train_idx, val_idx, test_idx) in enumerate(splits(meta)):
            if complete(run):
                continue
            if (name, run) in done:
                print(f"{name} | tur {run}: sonuç CSV'de var ama model dosyası yok, yeniden eğitiliyor", flush=True)
                rows = drop_run(rows, name, run)
            start = time.time()
            weights = sample_weights(meta, train_idx)
            models, history = [], []
            for k in range(MODELS[name]["n_seeds"]):
                model, scaler, h = train_head(name, views, y, allowed, weights, train_idx, val_idx,
                                              groups[val_idx], SEED + run + 1000 * k, device)
                models.append(model)
                history += [dict(r, seed_index=k) for r in h]
            probs = predict_proba_heads(models, scaler, views[0][test_idx], device)
            y_pred = probs.argmax(axis=1)
            metrics = compute_metrics(y[test_idx], y_pred)
            save_artifact({"state_dicts": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models],
                           "scaler": scaler}, MODELS_DIR / CV_NAME / f"{name}_run{run}")
            print(f"{name:13s} | tur {run} | doğruluk {metrics['accuracy']:.4f} | UAR {metrics['uar']:.4f} "
                  f"| {time.time() - start:.0f} sn", flush=True)
            rows["metrics"].append({"model": name, "run": run, **metrics, "seconds": time.time() - start})
            rows["predictions"] += [{"model": name, "run": run, "path": meta["path"][i], "y_true": t, "y_pred": p}
                                    for i, t, p in zip(test_idx, y[test_idx], y_pred)]
            rows["history"] += [{"model": name, "run": run, **h} for h in history]
            for kind, path in PATHS.items():
                pd.DataFrame(rows[kind]).to_csv(path, index=False)


def best_epoch(name):
    h = pd.read_csv(PATHS["history"])
    h = h[h["model"] == name]
    return int(math.ceil(h.loc[h.groupby(["run", "seed_index"])["eval_loss"].idxmin(), "epoch"].median()))


def run_final(device):
    metrics = pd.read_csv(PATHS["metrics"])
    for tag in ["R", "RC"]:
        out = MODELS_DIR / f"final_v2_{tag}"
        config = {"created": date.today().isoformat(), "wavlm": WAVLM_NAME, "emotions": EMOTION_NAMES,
                  "confidence_threshold": CONFIDENCE_THRESHOLD, "loudness_dbfs": TARGET_DBFS,
                  "cv_dir": CV_NAME, "models": {}}
        for name in [f"WavLM2-{tag}+NK", f"WavLM2-{tag}"]:
            meta, views, y, allowed = prepare(name)
            all_idx = np.arange(len(y))
            n_epochs = best_epoch(name)
            models = []
            for k in range(MODELS[name]["n_seeds"]):
                model, scaler, _ = train_head(name, views, y, allowed, sample_weights(meta, all_idx), all_idx,
                                              None, None, SEED + 1000 * k, device, epochs=n_epochs)
                models.append(model)
            save_artifact({"state_dicts": [{k: v.cpu() for k, v in m.state_dict().items()} for m in models],
                           "scaler": scaler}, out / name)
            cv = metrics[metrics["model"] == name]
            config["models"][name] = {
                "file": f"{name}.pt", "epochs": n_epochs, "n_seeds": MODELS[name]["n_seeds"],
                "calibration": "neutral" if MODELS[name]["speaker_norm"] == "neutral" else None,
                "corpora": list(MODELS[name]["corpora"]),
                "cv_accuracy": round(cv["accuracy"].mean(), 4), "cv_uar": round(cv["uar"].mean(), 4)}
            print(f"Son model: {name} | {n_epochs} epoch", flush=True)
        (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))


def run_report():
    tess = tess_metadata()
    variants = {"(a) mevcut model (Adım 8)": MODELS_DIR / "final",
                "(b) RAVDESS + normalizasyon + artırma": MODELS_DIR / "final_v2_R",
                "(c) RAVDESS + CREMA-D + normalizasyon + artırma": MODELS_DIR / "final_v2_RC"}
    cv_old = pd.read_csv(METRICS_DIR / "step5_speaker_metrics.csv")
    cv_new = pd.read_csv(PATHS["metrics"])
    tess_rows, summary = [], []
    for label, model_dir in variants.items():
        recognizer = EmotionRecognizer(model_dir)
        X = tess_features(recognizer, tess, loudness=recognizer.loudness_dbfs is not None)
        row = {"model": label}
        for name, kind in [(recognizer.plain_name, "kalibrasyonsuz"), (recognizer.calibrated_name, "kalibrasyonlu")]:
            cv = (cv_old if model_dir.name == "final" else cv_new)
            cv = cv[cv["model"] == name]
            row[f"ravdess_{kind}_acc"] = cv["accuracy"].mean()
            row[f"ravdess_{kind}_uar"] = cv["uar"].mean()
        for masked in (False, True):
            rows, _ = evaluate_tess(recognizer, X, tess, masked)
            tess_rows += [{"model": label, "calm_mask": masked, **r} for r in rows]
            if masked:
                for r in rows:
                    kind = "kalibrasyonsuz" if r["calibration"] == "yok" else "kalibrasyonlu"
                    row[f"tess_{kind}_acc"], row[f"tess_{kind}_uar"] = r["accuracy"], r["uar"]
                    row[f"tess_{kind}_disgust_rate"] = r["disgust_rate"]
        summary.append(row)
    pd.DataFrame(tess_rows).to_csv(METRICS_DIR / "step9_tess.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(METRICS_DIR / "step9_summary.csv", index=False)
    print(pd.DataFrame(tess_rows).round(4).to_string(index=False))
    print("\n" + summary.round(4).T.to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["cv", "final", "report", "all"], default="all")
    parser.add_argument("--models", nargs="+", default=V2_MODELS, choices=V2_MODELS)
    args = parser.parse_args()
    device = get_device()
    if args.phase in ("cv", "all"):
        run_cv(args.models, device)
    if args.phase in ("final", "all"):
        run_final(device)
    if args.phase in ("report", "all"):
        run_report()


if __name__ == "__main__":
    main()
