"""Tüm RAVDESS kayıtlarının özniteliklerini bir kez hesaplar ve diske kaydeder.

Kullanım:
    python scripts/extract_features.py

Neden önceden hesaplıyoruz? Öznitelik çıkarma (özellikle 48→16 kHz dönüşümü) yavaş.
Her eğitimde 1440 dosyayı yeniden işlemek yerine bir kez hesaplayıp .npz dosyasından
saniyeler içinde yüklüyoruz. Modeller her denemede aynı girdiyi görüyor.

Çıktı: data/processed/ravdess_features.npz
    log_mel   : [1440, 64, 301]  float32
    mfcc      : [1440, 40, 301]  float32
    mfcc_mean : [1440, 40]       float32
    Satır sırası metadata.csv ile birebir aynıdır (i. satır ↔ i. kayıt).
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

from voicemood.config import PROCESSED_DIR, RAW_DIR
from voicemood.features import log_mel_spectrogram, mfcc, mfcc_mean, preprocess

OUT_PATH = PROCESSED_DIR / "ravdess_features.npz"


def main():
    df = pd.read_csv(PROCESSED_DIR / "metadata.csv")

    log_mels, mfccs, mfcc_means = [], [], []
    for path in tqdm(df["path"], desc="Öznitelikler"):
        y = preprocess(RAW_DIR / path)
        log_mels.append(log_mel_spectrogram(y))
        mfccs.append(mfcc(y))
        mfcc_means.append(mfcc_mean(y))

    # Listeleri tek bir büyük diziye yığ (stack): 1440 tane [64, 301] → [1440, 64, 301]
    np.savez_compressed(
        OUT_PATH,
        log_mel=np.stack(log_mels),
        mfcc=np.stack(mfccs),
        mfcc_mean=np.stack(mfcc_means),
    )

    data = np.load(OUT_PATH)
    print(f"\nKaydedildi: {OUT_PATH}")
    for key in data.files:
        print(f"  {key:10s} {data[key].shape}")


if __name__ == "__main__":
    main()
