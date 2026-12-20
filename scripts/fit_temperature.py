"""Adım 10: Güven kalibrasyonu (temperature scaling, Guo vd. 2017).

Sorun: Model doğru sınıfı çoğu zaman bulsa da gösterdiği güven gerçekçi değil (ör. yanlış
tahminlerde de %99). Çözüm: Olasılıkları tek bir sayıyla (sıcaklık T) yumuşatmak:
p_i^(1/T) / Σ_j p_j^(1/T). En olası duygu değişmez, yani doğruluk aynı kalır; yalnızca
gösterilen yüzdeler değişir.

T nasıl seçilir: Adım 9'un 6 katlı çapraz doğrulamasında her oyuncu, onu hiç duymamış modelle
tahmin edildi. Bu "görülmemiş oyuncu" olasılıklarında negatif log-olabilirlik (NLL) en küçük
olacak şekilde T seçilir. Test verisi (TESS) T seçiminde kullanılmaz.

Ölçütler:
    ECE (expected calibration error): Tahminler güvenlerine göre 15 kutuya ayrılır; her kutuda
        |ortalama güven − doğruluk| farkı, kutudaki örnek oranıyla ağırlıklandırılıp toplanır.
        0 = mükemmel: "%80 eminim" dediği tahminlerin %80'i doğru.
    RAVDESS ECE iki şekilde verilir: "aynı veri" (T, ölçülen verinin kendisiyle seçildi) ve
        "çapraz" (her tur için T, diğer 5 turla seçildi; dürüst tahmin).
    Arayüzde gösterilen olasılıklar ölçülür: RAVDESS'te nötr + sakin birleşik (7 duygu),
        TESS'te sakin maskeli (7 duygu).

Kullanım:
    python scripts/fit_temperature.py
Çıktılar:
    models/final_v2_{R,RC}/config.json   "temperature": {model: T}
    results/metrics/step10_temperature.csv
"""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from voicemood.config import EMOTION_NAMES, METRICS_DIR, MODELS_DIR, SEED, get_device
from voicemood.crosscorpus import N_CALIBRATION, mask_calm, tess_features, tess_metadata
from voicemood.experiment import load_predictor
from voicemood.inference import EmotionRecognizer, apply_temperature, merge_calm
from voicemood.multicorpus import prepare, splits

CV_NAME = "step9_multicorpus"
N_BINS = 15


def nll(probs, y):
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None))))


def fit_temperature(probs, y):
    """NLL'yi en küçük yapan T (log T üzerinde sınırlı arama, T ∈ [0.1, 20])."""
    result = minimize_scalar(lambda log_t: nll(apply_temperature(probs, np.exp(log_t)), y),
                             bounds=(np.log(0.1), np.log(20.0)), method="bounded")
    return float(np.exp(result.x))


def ece(probs, y, n_bins=N_BINS):
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum((bins == b).mean() * abs((pred[bins == b] == y[bins == b]).mean() - conf[bins == b].mean())
                     for b in range(n_bins) if (bins == b).any()))


def summary(probs, y):
    """Gösterilen olasılıkların ölçütleri: doğruluk, ortalama güven, ECE, %99+ güven oranı."""
    conf = probs.max(axis=1)
    return {"accuracy": float((probs.argmax(axis=1) == y).mean()), "mean_confidence": float(conf.mean()),
            "ece": ece(probs, y), "share_conf_99": float((conf >= 0.995).mean())}


def ravdess_display(probs, y):
    """8 duygu → arayüzdeki 7 duygu (nötr + sakin birleşik)."""
    merged, names = merge_calm(probs, EMOTION_NAMES)
    truth = np.array([names.index("neutral" if EMOTION_NAMES[t] == "calm" else EMOTION_NAMES[t]) for t in y])
    return merged, truth


def oof_probs(name, device):
    """Adım 9 çapraz doğrulaması: her RAVDESS kaydı, onu hiç duymamış modelle (ham olasılık)."""
    meta, views, y, _ = prepare(name)
    rav = np.flatnonzero(meta["corpus"] == "ravdess")
    probs, run_of = np.zeros((len(meta), len(EMOTION_NAMES))), np.full(len(meta), -1)
    for run, (_, _, test_idx) in enumerate(splits(meta)):
        predict = load_predictor(name, MODELS_DIR / CV_NAME / f"{name}_run{run}", device, proba=True)
        probs[test_idx], run_of[test_idx] = predict(views[0][test_idx]), run
    return probs[rav], y[rav], run_of[rav]


def tess_probs(recognizer, name, X, tess):
    """TESS'te ham olasılıklar. Kalibrasyonlu modelde konuşmacı başına 3 rastgele nötr kayıt
    referans olur ve değerlendirmeden çıkarılır (Adım 9'daki 10 tekrarın ilki ile aynı seçim)."""
    predict = recognizer.predictors[name]
    if name == recognizer.plain_name:
        return predict(X), np.ones(len(tess), dtype=bool)
    rng = np.random.default_rng(SEED)
    y_true = tess["emotion"].to_numpy()
    probs, keep_all = np.zeros((len(tess), len(EMOTION_NAMES))), np.zeros(len(tess), dtype=bool)
    for speaker in tess["speaker"].unique():
        rows = np.flatnonzero(tess["speaker"] == speaker)
        reference = rng.choice(rows[y_true[rows] == "neutral"], size=N_CALIBRATION, replace=False)
        keep = np.setdiff1d(rows, reference)
        probs[keep], keep_all[keep] = predict(X[keep] - X[reference].mean(axis=0)), True
    return probs, keep_all


def main():
    device = get_device()
    tess = tess_metadata()
    tess_y = np.array([EMOTION_NAMES.index(e) for e in tess["emotion"]])
    rows = []
    for tag in ["R", "RC"]:
        model_dir = MODELS_DIR / f"final_v2_{tag}"
        recognizer = EmotionRecognizer(model_dir, device)
        X_tess = tess_features(recognizer, tess, loudness=True)
        temperatures = {}
        for name in [recognizer.calibrated_name, recognizer.plain_name]:
            probs, y, run_of = oof_probs(name, device)
            T = fit_temperature(probs, y)
            temperatures[name] = round(T, 4)

            # Çapraz: her tur için T diğer 5 turla seçilir
            crossed = np.zeros_like(probs)
            for run in np.unique(run_of):
                other = run_of != run
                crossed[~other] = apply_temperature(probs[~other], fit_temperature(probs[other], y[other]))

            p_tess, keep = tess_probs(recognizer, name, X_tess, tess)
            p_tess, y_tess = p_tess[keep], tess_y[keep]
            variants = [("RAVDESS (görülmemiş oyuncu)", "T=1 (önce)", probs, y),
                        ("RAVDESS (görülmemiş oyuncu)", "T (aynı veri)", apply_temperature(probs, T), y),
                        ("RAVDESS (görülmemiş oyuncu)", "T (çapraz)", crossed, y),
                        ("TESS", "T=1 (önce)", p_tess, y_tess),
                        ("TESS", "T", apply_temperature(p_tess, T), y_tess)]
            for data, setting, p, truth in variants:
                if data == "TESS":
                    p = mask_calm(p, EMOTION_NAMES)
                    p, truth = np.delete(p, EMOTION_NAMES.index("calm"), axis=1), \
                        np.array([t - (t > EMOTION_NAMES.index("calm")) for t in truth])
                else:
                    p, truth = ravdess_display(p, truth)
                rows.append({"model": name, "temperature": T, "data": data, "setting": setting,
                             "nll": nll(p, truth), **summary(p, truth)})
            # Kontrol: 8 duygu doğruluğu Adım 9'daki CV sonucuyla aynı olmalı
            print(f"{name:13s} T = {T:.3f} | CV doğruluk (8 duygu) {(probs.argmax(1) == y).mean():.4f}", flush=True)

        config_path = model_dir / "config.json"
        config = json.loads(config_path.read_text())
        config["temperature"] = temperatures
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))

    table = pd.DataFrame(rows)
    table.to_csv(METRICS_DIR / "step10_temperature.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
