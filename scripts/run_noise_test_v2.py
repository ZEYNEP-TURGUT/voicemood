"""Adım 9c: Son modellerin (Adım 9) gürültü dayanıklılığı — Adım 6 ile aynı test.

Adım 6 ile aynı olanlar: Gürültü türleri (beyaz, pembe), SNR seviyeleri (20, 10, 5, 0 dB), her kaydın
gürültü tohumu ([kayıt sırası, tür, SNR]), 6 konuşmacı turu ve her turun test oyuncuları.
Tek fark yeni ön işleme: Gürültü eklendikten sonra ses seviyesi −36 dBFS'e getirilir (arayüzde
de böyle). Nötr kalibrasyonlu (+NK) modellerde kalibrasyon aynı gürültü koşulundaki nötr
kayıtlarla yapılır (kişi kalibrasyon cümlesini aynı ortamda okur), Adım 6'daki gibi.

Kullanım (önce: scripts/run_multicorpus.py --phase cv):
    python scripts/run_noise_test_v2.py          (~5 dk; WavLM temsilleri önbelleğe alınır)
Çıktılar:
    data/processed/v2/noisy/wavlm_{tür}_{snr}.npz     gürültülü RAVDESS temsilleri [1440, 13, 768]
    results/metrics/step9_noise.csv                   model × tur × koşul (Adım 6 ile aynı sütunlar)
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

from voicemood.config import METRICS_DIR, MODELS_DIR, RAW_DIR, get_device
from voicemood.experiment import load_predictor, neutral_calibrate
from voicemood.features import load_audio, normalize_loudness, trim_silence
from voicemood.multicorpus import CV_NAME, V2_DIR, load_corpora, prepare, splits
from voicemood.noise import NOISE_TYPES, SNR_LEVELS, add_noise
from voicemood.pretrained import load_wavlm, wavlm_embedding
from voicemood.torch_data import encode_labels
from voicemood.train import compute_metrics

MODEL_NAMES = ["WavLM2-R", "WavLM2-R+NK", "WavLM2-RC", "WavLM2-RC+NK"]
NOISY_DIR = V2_DIR / "noisy"


def noisy_features(device):
    """Her koşul için gürültülü RAVDESS temsilleri (önbellekten veya yeniden çıkarılarak)."""
    conditions = [(k, kind, snr) for k, kind in enumerate(NOISE_TYPES) for snr in SNR_LEVELS]
    paths = {(kind, snr): NOISY_DIR / f"wavlm_{kind}_{snr}.npz" for _, kind, snr in conditions}
    if not all(p.exists() for p in paths.values()):
        meta = pd.read_csv(V2_DIR / "ravdess_metadata.csv")      # sıra Adım 6 ile aynı (metadata.csv)
        model = load_wavlm(device)
        out = {c: [] for c in paths}
        for i, path in enumerate(tqdm(meta["path"], desc="WavLM (gürültülü, yeni ön işleme)")):
            clean = trim_silence(load_audio(RAW_DIR / path))
            for k, kind, snr in conditions:
                rng = np.random.default_rng([i, k, snr])           # Adım 6 ile aynı tohum
                noisy = normalize_loudness(add_noise(clean, snr, kind, rng))
                out[(kind, snr)].append(wavlm_embedding(model, noisy, device)[0])
        NOISY_DIR.mkdir(parents=True, exist_ok=True)
        for condition, X in out.items():
            np.savez_compressed(paths[condition], X=np.stack(X).astype(np.float16))
    return {c: np.load(p)["X"].astype(np.float32) for c, p in paths.items()}


def main():
    device = get_device()
    noisy = noisy_features(device)
    rav_meta, rav_clean, _ = load_corpora(("ravdess",))
    speakers, neutral = rav_meta["speaker"].to_numpy(), (rav_meta["emotion"] == "neutral").to_numpy()
    y = encode_labels(rav_meta["emotion"])

    rows = []
    for name in MODEL_NAMES:
        meta, _, _, _ = prepare(name)          # RAVDESS her zaman ilk 1440 satır: turlar aynı indekslerle
        assert (meta["path"].to_numpy()[:len(rav_meta)] == rav_meta["path"].to_numpy()).all()
        calibrated = name.endswith("+NK")
        conditions = {("clean", np.inf): rav_clean, **noisy}
        if calibrated:
            conditions = {c: neutral_calibrate(X, speakers, neutral) for c, X in conditions.items()}
        for run, (_, _, test_idx) in enumerate(splits(meta)):
            predict = load_predictor(name, MODELS_DIR / CV_NAME / f"{name}_run{run}", device, proba=True)
            for (kind, snr), X in conditions.items():
                y_pred = predict(X[test_idx]).argmax(axis=1)
                rows.append({"model": name, "run": run, "noise": kind, "snr": snr,
                             **compute_metrics(y[test_idx], y_pred)})
        df = pd.DataFrame([r for r in rows if r["model"] == name])
        print(f"{name:13s} temiz {df[df.noise == 'clean'].accuracy.mean():.3f} | "
              f"beyaz 0 dB {df[(df.noise == 'white') & (df.snr == 0)].accuracy.mean():.3f} | "
              f"pembe 0 dB {df[(df.noise == 'pink') & (df.snr == 0)].accuracy.mean():.3f}", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(METRICS_DIR / "step9_noise.csv", index=False)
    print(results.groupby(["model", "noise", "snr"])["accuracy"].mean().unstack(["noise", "snr"]).round(3).to_string())


if __name__ == "__main__":
    main()
