"""Adım 10b: Aşırı öğrenme ve aşırı güven analizi (yeni model eğitilmez, yalnızca ölçülür).

Sorular:
    1. Aşırı öğrenme var mı?  Eğitimde görülen ve görülmeyen konuşmacılarda doğruluk farkı
       (Adım 9'un 6 turundaki modeller) ve öğrenme eğrileri (eğitim / doğrulama kaybı).
    2. Model nerede fazla emin?  Tahmin edilen her duygu için: kaç kez tahmin edildi, bu
       tahminlerin kaçı doğru (kesinlik) ve ortalama güven. Güven > kesinlik ise fazla emin.
    3. Neden?  Kayıtların eğitim verisine uzaklığı (Mahalanobis). Sınır, görülmemiş RAVDESS
       oyuncularının %95'ini kapsayacak şekilde seçilir; TESS kayıtlarının kaçının bu sınırın
       dışında kaldığı ölçülür. TESS hiçbir seçimde kullanılmaz.

Tüm olasılıklar arayüzdeki gibidir: son modelin sıcaklığı (Adım 10) uygulanmış, RAVDESS'te nötr +
sakin birleşik, TESS'te sakin maskeli (7 duygu). Kalibrasyonlu TESS: konuşmacı başına 3 rastgele
nötr kayıt referans (scripts/fit_temperature.py ile aynı seçim).

Kullanım (önce: scripts/run_multicorpus.py, scripts/fit_temperature.py):
    python scripts/analyze_confidence.py
Çıktılar (results/metrics/):
    step10_generalization_gap.csv    eğitimde görülen / görülmeyen konuşmacılarda doğruluk ve güven
    step10_learning_curve.csv        epoch başına ortalama eğitim / doğrulama kaybı
    step10_best_epochs.csv           her tur ve tohumda en düşük doğrulama kaybının epoch'u
    step10_confidence_by_class.csv   tahmin edilen duyguya göre kesinlik ve ortalama güven
    step10_ood_distance.csv          eğitim verisine uzaklık: RAVDESS (görülmemiş) ve TESS
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fit_temperature import CV_NAME, oof_probs, ravdess_display, tess_probs
from voicemood.config import EMOTION_NAMES, METRICS_DIR, MODELS_DIR, get_device
from voicemood.crosscorpus import mask_calm, tess_features, tess_metadata
from voicemood.experiment import load_predictor
from voicemood.inference import EmotionRecognizer
from voicemood.multicorpus import prepare, splits

MODEL_DIR = MODELS_DIR / "final_v2_RC"          # arayüzdeki model
DISPLAY_EMOTIONS = [e for e in EMOTION_NAMES if e != "calm"]
COVERAGE = 0.95                                  # uzaklık sınırı: görülmemiş RAVDESS kayıtlarının %95'i içeride


def generalization_gap(recognizer, device):
    """Adım 9'un 6 turu: aynı model, eğitimde gördüğü ve görmediği konuşmacılarda."""
    rows = []
    for name in recognizer.predictors:
        meta, views, y, _ = prepare(name)
        corpus = meta["corpus"].to_numpy()
        for run, (train_idx, val_idx, test_idx) in enumerate(splits(meta)):
            predict = load_predictor(name, MODELS_DIR / CV_NAME / f"{name}_run{run}", device, proba=True)
            parts = {"RAVDESS, eğitimde görülen oyuncular": train_idx[corpus[train_idx] == "ravdess"],
                     "RAVDESS, görülmemiş oyuncular": test_idx,
                     "CREMA-D, eğitimde görülen oyuncular": train_idx[corpus[train_idx] == "cremad"],
                     "CREMA-D, görülmemiş oyuncular (doğrulama)": val_idx[corpus[val_idx] == "cremad"]}
            for part, idx in parts.items():
                probs = recognizer.calibrate_confidence(predict(views[0][idx]), name)
                rows.append({"model": name, "run": run, "part": part, "n": len(idx),
                             "accuracy": (probs.argmax(axis=1) == y[idx]).mean(),
                             "mean_confidence": probs.max(axis=1).mean()})
    return (pd.DataFrame(rows).groupby(["model", "part"], sort=False)
            .agg(n=("n", "mean"), accuracy=("accuracy", "mean"), mean_confidence=("mean_confidence", "mean"))
            .reset_index())


def learning_curves(names):
    """Epoch başına ortalama kayıp. n_runs: o epoch'ta hâlâ eğitilen (tur × tohum) sayısı; erken
    durdurulanlar sonraki epoch'lara katılmaz, bu yüzden ileri epoch'ların ortalaması az örneğe dayanır."""
    h = pd.read_csv(METRICS_DIR / f"{CV_NAME}_history.csv")
    h = h[h["model"].isin(names)]
    curve = (h.groupby(["model", "epoch"])
             .agg(train_loss=("train_loss", "mean"), eval_loss=("eval_loss", "mean"), n_runs=("eval_loss", "size"))
             .reset_index())
    best = h.loc[h.groupby(["model", "run", "seed_index"])["eval_loss"].idxmin(),
                 ["model", "run", "seed_index", "epoch", "train_loss", "eval_loss"]]
    return curve, best


def by_predicted_class(probs, truth, data, setting, model):
    """Tahmin edilen her duygu: sayı, kesinlik (doğru oranı), ortalama güven."""
    pred, conf = probs.argmax(axis=1), probs.max(axis=1)
    rows = []
    for k, emotion in enumerate(DISPLAY_EMOTIONS):
        m = pred == k
        if m.any():
            rows.append({"model": model, "data": data, "setting": setting, "predicted": emotion, "n": int(m.sum()),
                         "precision": (truth[m] == k).mean(), "mean_confidence": conf[m].mean(),
                         "overconfidence": conf[m].mean() - (truth[m] == k).mean()})
    wrong = pred != truth
    rows.append({"model": model, "data": data, "setting": setting, "predicted": "TÜMÜ", "n": len(truth),
                 "precision": 1 - wrong.mean(), "mean_confidence": conf.mean(),
                 "overconfidence": conf.mean() - (1 - wrong.mean()),
                 "wrong_mean_confidence": conf[wrong].mean(), "wrong_share_conf_80": (conf[wrong] >= 0.8).mean()})
    return rows


def tess_display(probs, emotions):
    """TESS: sakin maskeli 7 duygu ve gerçek etiketlerin bu listedeki sırası."""
    probs = np.delete(mask_calm(probs, EMOTION_NAMES), EMOTION_NAMES.index("calm"), axis=1)
    return probs, np.array([DISPLAY_EMOTIONS.index(e) for e in emotions])


def confidence_by_class(recognizer, device, tess, X_tess):
    rows = []
    for name in recognizer.predictors:
        probs, y, _ = oof_probs(name, device)
        p, truth = ravdess_display(recognizer.calibrate_confidence(probs, name), y)
        setting = "kalibrasyonlu" if name == recognizer.calibrated_name else "kalibrasyonsuz"
        rows += by_predicted_class(p, truth, "RAVDESS (görülmemiş oyuncu)", setting, name)
        probs, keep = tess_probs(recognizer, name, X_tess, tess)
        p, truth = tess_display(recognizer.calibrate_confidence(probs[keep], name), tess["emotion"].to_numpy()[keep])
        rows += by_predicted_class(p, truth, "TESS", setting, name)
    return pd.DataFrame(rows)


def neutral_reference(X, speakers, neutral):
    """Kalibrasyonlu uzaklık için: her konuşmacının tüm nötr kayıtlarının ortalaması çıkarılır."""
    X = X.copy()
    for s in np.unique(speakers):
        m = speakers == s
        X[m] -= X[m & neutral].mean(axis=0)
    return X


def ood_distance(recognizer, tess, X_tess):
    """Katman ortalaması [768] üzerinde Mahalanobis uzaklığı (kareli). Ortalama ve kovaryans her turun
    eğitim kayıtlarından (RAVDESS eğitim oyuncuları + CREMA-D) hesaplanır."""
    rows = []
    tess_speakers, tess_neutral = tess["speaker"].to_numpy(), (tess["emotion"] == "neutral").to_numpy()
    for name in recognizer.predictors:
        calibrated = name == recognizer.calibrated_name
        meta, (X, _), _, _ = prepare(name)
        T = neutral_reference(X_tess, tess_speakers, tess_neutral) if calibrated else X_tess
        for run, (train_idx, _, test_idx) in enumerate(splits(meta)):
            F = X[train_idx].mean(axis=1).astype(np.float64)
            mu = F.mean(axis=0)
            precision = np.linalg.inv(np.cov(F - mu, rowvar=False) + 1e-3 * np.eye(F.shape[1]))

            def distance(Z):
                D = Z.mean(axis=1).astype(np.float64) - mu
                return np.einsum("ij,jk,ik->i", D, precision, D)

            d_in, d_tess = distance(X[test_idx]), distance(T)
            limit = np.quantile(d_in, COVERAGE)
            rows.append({"model": name, "setting": "kalibrasyonlu" if calibrated else "kalibrasyonsuz", "run": run,
                         "ravdess_unseen_median": np.median(d_in), "limit_95": limit,
                         "tess_median": np.median(d_tess), "tess_outside_share": (d_tess > limit).mean(),
                         "auc_ravdess_vs_tess": roc_auc_score(np.r_[np.zeros(len(d_in)), np.ones(len(d_tess))],
                                                              np.r_[d_in, d_tess])})
    return pd.DataFrame(rows)


def main():
    device = get_device()
    recognizer = EmotionRecognizer(MODEL_DIR, device)
    tess = tess_metadata()
    X_tess = tess_features(recognizer, tess, loudness=True).astype(np.float32)
    outputs = {}

    outputs["generalization_gap"] = generalization_gap(recognizer, device)
    outputs["learning_curve"], outputs["best_epochs"] = learning_curves(list(recognizer.predictors))
    outputs["confidence_by_class"] = confidence_by_class(recognizer, device, tess, X_tess)
    outputs["ood_distance"] = ood_distance(recognizer, tess, X_tess)
    for key, table in outputs.items():
        table.to_csv(METRICS_DIR / f"step10_{key}.csv", index=False)

    pd.set_option("display.width", 200)
    print("1) Eğitimde görülen / görülmeyen konuşmacılar\n", outputs["generalization_gap"].round(3).to_string(index=False))
    best = outputs["best_epochs"].groupby("model")["epoch"].describe()[["min", "50%", "max"]]
    print("\nEn düşük doğrulama kaybının epoch'u (tur × tohum)\n", best.to_string())
    cbc = outputs["confidence_by_class"]
    print("\n2) Tahmin edilen duyguya göre (güven − kesinlik > 0: fazla emin)\n",
          cbc[["model", "data", "predicted", "n", "precision", "mean_confidence", "overconfidence"]]
          .round(3).to_string(index=False))
    ood = outputs["ood_distance"].drop(columns="run").groupby(["model", "setting"]).mean()
    print("\n3) Eğitim verisine uzaklık (6 tur ortalaması)\n", ood.round(3).to_string())


if __name__ == "__main__":
    main()
