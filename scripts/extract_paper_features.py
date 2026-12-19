"""Referans makalenin veri setini (RAVDESS konuşma + şarkı + TESS) ve özniteliklerini hazırlar.

Kullanım:
    python scripts/download_data.py          # önce üç veri setini indir
    python scripts/extract_paper_features.py

Çıktılar:
    data/processed/paper_metadata.csv   5252 satır: corpus, speaker, gender, emotion, path
    data/processed/paper_features.npz   X: [5252, 40] (paper_mfcc_mean), satır sırası csv ile aynı
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from tqdm import tqdm

from voicemood.config import PROCESSED_DIR, RAW_DIR
from voicemood.data import build_paper_metadata
from voicemood.features import paper_mfcc_mean


def extract(path):
    return paper_mfcc_mean(RAW_DIR / path)


def main():
    df = build_paper_metadata()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "paper_metadata.csv", index=False)

    print(f"{len(df)} kayıt\n")
    print(df.groupby(["corpus", "emotion"]).size().unstack(fill_value=0).to_string(), "\n")

    # 5252 dosyayı işlemcinin tüm çekirdeklerine dağıt (her dosya birbirinden bağımsız)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        features = list(tqdm(pool.map(extract, df["path"], chunksize=32), total=len(df), desc="MFCC"))

    X = np.stack(features)
    np.savez_compressed(PROCESSED_DIR / "paper_features.npz", X=X)
    print(f"\nKaydedildi: {PROCESSED_DIR / 'paper_features.npz'}  X {X.shape}")


if __name__ == "__main__":
    main()
