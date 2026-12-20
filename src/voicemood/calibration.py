"""Güven kalibrasyonu ve güven analizi yardımcıları (Adım 10).

Temperature scaling (Guo vd., 2017): Olasılıklar tek bir sayıyla (sıcaklık T) yumuşatılır,
p_i^(1/T) / Σ_j p_j^(1/T) (inference.apply_temperature). En olası duygu değişmez.

Ölçütler:
    NLL  negatif log-olabilirlik: doğru sınıfa verilen olasılığın −log ortalaması. T bununla seçilir.
    ECE  beklenen kalibrasyon hatası: tahminler güvenlerine göre 15 kutuya ayrılır; her kutuda
         |ortalama güven − doğruluk|, kutudaki örnek oranıyla ağırlıklandırılıp toplanır.

Olasılık kaynakları (hepsi "görülmemiş" veri):
    oof_probs   Adım 9'un 6 turu: her RAVDESS kaydı, onu hiç duymamış modelle tahmin edilir.
    tess_probs  TESS (eğitimde hiç kullanılmadı); kalibrasyonlu modelde konuşmacı başına
                3 rastgele nötr kayıt referans olur ve değerlendirmeden çıkarılır.
    tess_eval_probs  Kalibrasyonlu modelde Adım 9'daki 10 tekrarın (10 farklı seçim) hepsi.
Gösterim: Arayüzdeki gibi 7 duygu (RAVDESS'te nötr + sakin birleşik, TESS'te sakin maskeli).
"""

import numpy as np
from scipy.optimize import minimize_scalar

from voicemood.config import EMOTION_NAMES, MODELS_DIR, SEED
from voicemood.crosscorpus import N_CALIBRATION, N_REPEATS, mask_calm
from voicemood.experiment import load_predictor
from voicemood.inference import apply_temperature, merge_calm
from voicemood.multicorpus import CV_NAME, prepare, splits

N_BINS = 15
DISPLAY_EMOTIONS = [e for e in EMOTION_NAMES if e != "calm"]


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


def confidence_summary(probs, y):
    """Doğruluk, ortalama güven, ECE ve ekranda %100 görünen (≥ %99.5) tahmin oranı."""
    conf = probs.max(axis=1)
    return {"accuracy": float((probs.argmax(axis=1) == y).mean()), "mean_confidence": float(conf.mean()),
            "ece": ece(probs, y), "share_conf_99": float((conf >= 0.995).mean())}


def ravdess_display(probs, y):
    """8 duygu → arayüzdeki 7 duygu (nötr + sakin birleşik); etiketler de aynı listeye çevrilir."""
    merged, names = merge_calm(probs, EMOTION_NAMES)
    truth = np.array([names.index("neutral" if EMOTION_NAMES[t] == "calm" else EMOTION_NAMES[t]) for t in y])
    return merged, truth


def tess_display(probs, y):
    """8 duygu → 7 duygu (sakin maskeli). y: 8 duyguluk etiket indeksleri (TESS'te sakin yok)."""
    probs = np.delete(mask_calm(probs, EMOTION_NAMES), EMOTION_NAMES.index("calm"), axis=1)
    return probs, np.array([DISPLAY_EMOTIONS.index(EMOTION_NAMES[t]) for t in y])


def oof_probs(name, device):
    """Adım 9 çapraz doğrulaması: her RAVDESS kaydı, onu hiç duymamış modelle (ham olasılık).
    Döndürür: (olasılıklar [1440, 8], etiketler, tur numaraları)."""
    meta, views, y, _ = prepare(name)
    rav = np.flatnonzero(meta["corpus"] == "ravdess")
    probs, run_of = np.zeros((len(meta), len(EMOTION_NAMES))), np.full(len(meta), -1)
    for run, (_, _, test_idx) in enumerate(splits(meta)):
        predict = load_predictor(name, MODELS_DIR / CV_NAME / f"{name}_run{run}", device, proba=True)
        probs[test_idx], run_of[test_idx] = predict(views[0][test_idx]), run
    return probs[rav], y[rav], run_of[rav]


def tess_probs(recognizer, name, X, tess, repeat=0):
    """TESS'te ham olasılıklar ve değerlendirilen kayıtlar. Kalibrasyonlu modelde konuşmacı başına
    3 rastgele nötr kayıt referans olur ve çıkarılır. Seçimler crosscorpus.evaluate_tess ile aynıdır:
    repeat=k, Adım 9'daki 10 tekrarın k'ıncısı (0'dan başlar)."""
    predict = recognizer.predictors[name]
    if name == recognizer.plain_name:
        return predict(X), np.ones(len(tess), dtype=bool)
    rng = np.random.default_rng(SEED)
    y_true = tess["emotion"].to_numpy()
    for _ in range(repeat + 1):                  # önceki tekrarların seçimleri atlanır
        references = {}
        for speaker in tess["speaker"].unique():
            rows = np.flatnonzero(tess["speaker"] == speaker)
            references[speaker] = rng.choice(rows[y_true[rows] == "neutral"], size=N_CALIBRATION, replace=False)
    probs, keep_all = np.zeros((len(tess), len(EMOTION_NAMES))), np.zeros(len(tess), dtype=bool)
    for speaker, reference in references.items():
        keep = np.setdiff1d(np.flatnonzero(tess["speaker"] == speaker), reference)
        probs[keep], keep_all[keep] = predict(X[keep] - X[reference].mean(axis=0)), True
    return probs, keep_all


def distance_to_training(X_train):
    """Eğitim verisine uzaklık (kareli Mahalanobis, katman ortalaması [768] üzerinde).

    Ortalama ve kovaryans yalnızca eğitim kayıtlarından hesaplanır. Döndürür: Z [N, 13, 768] → [N]
    uzaklık fonksiyonu. Büyük uzaklık: kayıt, modelin eğitimde gördüğü seslerden farklı.
    """
    F = X_train.mean(axis=1).astype(np.float64)
    mu = F.mean(axis=0)
    precision = np.linalg.inv(np.cov(F - mu, rowvar=False) + 1e-3 * np.eye(F.shape[1]))

    def distance(Z):
        D = Z.mean(axis=1).astype(np.float64) - mu
        return np.einsum("ij,jk,ik->i", D, precision, D)
    return distance


def subtract_speaker_neutral(X, speakers, neutral):
    """Kalibrasyonlu uzaklık için: her konuşmacının tüm nötr kayıtlarının ortalaması çıkarılır."""
    X = X.copy()
    for s in np.unique(speakers):
        m = speakers == s
        X[m] -= X[m & neutral].mean(axis=0)
    return X


def tess_eval_probs(recognizer, name, X, tess):
    """TESS değerlendirmesinin bütün tahminleri: (ham olasılıklar, 8 duyguluk etiketler).

    Kalibrasyonsuz model: 2800 kayıt bir kez. Kalibrasyonlu model: Adım 9'daki 10 tekrarın
    (her tekrarda farklı 3 nötr referans) tahminleri alt alta; doğruluk bu yüzden Adım 9'daki
    10 tekrar ortalamasıyla aynıdır.
    """
    y = np.array([EMOTION_NAMES.index(e) for e in tess["emotion"]])
    repeats = 1 if name == recognizer.plain_name else N_REPEATS
    parts = [tess_probs(recognizer, name, X, tess, repeat=k) for k in range(repeats)]
    return np.concatenate([p[keep] for p, keep in parts]), np.concatenate([y[keep] for _, keep in parts])
