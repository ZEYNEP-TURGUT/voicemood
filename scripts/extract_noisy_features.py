"""Gürültülü öznitelikler üretir (Adım 6).

Kullanım:
    python scripts/extract_noisy_features.py

1) Test için: Her gürültü türü (beyaz, pembe) ve SNR seviyesi (20, 10, 5, 0 dB) için
   1440 RAVDESS kaydının tamamına gürültü eklenir ve öznitelikleri yeniden çıkarılır.
   Gürültü, ön işlemeden SONRA eklenir: kırpma ve 3 saniyeye getirme temiz sesle yapılır,
   böylece koşullar arasındaki tek fark gürültü olur.
       → data/processed/noisy/{tür}_{snr}.npz   log_mel [1440, 64, 301], paper_mfcc_mean [1440, 40]

2) Eğitimde veri artırma için: Her kaydın 2 gürültülü kopyası (tür ve SNR 0–20 dB arasında
   rastgele) üretilir.
       → data/processed/noisy/augment.npz      log_mel [2, 1440, 64, 301]

Her kayıt için gürültü, kaydın sırası ve koşuldan türetilen sabit bir tohumla üretilir:
betik tekrar çalıştırıldığında birebir aynı gürültü elde edilir.
Boyut tasarrufu için log-mel float16 olarak saklanır.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

from voicemood.config import PROCESSED_DIR, RAW_DIR
from voicemood.features import (PAPER_SAMPLE_RATE, TOP_DB, log_mel_spectrogram,
                                paper_mfcc_mean_from_audio, preprocess)
from voicemood.noise import NOISE_TYPES, SNR_LEVELS, add_noise

OUT_DIR = PROCESSED_DIR / "noisy"
N_AUGMENT_COPIES = 2


def noisy_test_features(job):
    """Bir kaydın tüm test koşullarındaki (tür × SNR) özniteliklerini hesaplar."""
    i, path = job
    clean = preprocess(RAW_DIR / path)                                # bizim hattımız (16 kHz, 3 sn)
    raw, _ = librosa.load(RAW_DIR / path, sr=PAPER_SAMPLE_RATE)       # makalenin hattı (22.05 kHz)
    speech, _ = librosa.effects.trim(raw, top_db=TOP_DB)              # makale sesi için SNR referansı
    out = {}
    for k, kind in enumerate(NOISE_TYPES):
        for snr in SNR_LEVELS:
            rng = np.random.default_rng([i, k, snr])
            out[f"{kind}_{snr}"] = (
                log_mel_spectrogram(add_noise(clean, snr, kind, rng)).astype(np.float16),
                paper_mfcc_mean_from_audio(add_noise(raw, snr, kind, rng, reference=speech)),
            )
    return out


def augment_features(job):
    """Bir kaydın eğitimde kullanılacak rastgele gürültülü kopyaları."""
    i, path = job
    clean = preprocess(RAW_DIR / path)
    rng = np.random.default_rng([i, 999])
    copies = []
    for _ in range(N_AUGMENT_COPIES):
        kind = NOISE_TYPES[rng.integers(len(NOISE_TYPES))]
        snr = rng.uniform(0, 20)
        copies.append(log_mel_spectrogram(add_noise(clean, snr, kind, rng)).astype(np.float16))
    return copies


def main():
    meta = pd.read_csv(PROCESSED_DIR / "metadata.csv")
    jobs = list(enumerate(meta["path"]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        results = list(tqdm(pool.map(noisy_test_features, jobs, chunksize=16), total=len(jobs), desc="Test koşulları"))
        for condition in results[0]:
            np.savez_compressed(
                OUT_DIR / f"{condition}.npz",
                log_mel=np.stack([r[condition][0] for r in results]),
                paper_mfcc_mean=np.stack([r[condition][1] for r in results]),
            )
        print(f"Kaydedildi: {len(results[0])} koşul → {OUT_DIR}")

        copies = list(tqdm(pool.map(augment_features, jobs, chunksize=16), total=len(jobs), desc="Artırma kopyaları"))
        np.savez_compressed(OUT_DIR / "augment.npz", log_mel=np.stack(copies, axis=1))
        print(f"Kaydedildi: {OUT_DIR / 'augment.npz'}  {np.stack(copies, axis=1).shape}")


if __name__ == "__main__":
    main()
