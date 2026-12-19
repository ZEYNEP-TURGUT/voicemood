"""1440 RAVDESS kaydını WavLM'den geçirip temsillerini kaydeder (Adım 5d).

Kullanım:
    python scripts/extract_pretrained_features.py

Çıktı: data/processed/wavlm_features.npz   X: [1440, 13, 768] (satır sırası metadata.csv ile aynı)
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

from voicemood.config import PROCESSED_DIR, RAW_DIR, get_device
from voicemood.pretrained import load_wavlm, wavlm_embedding_from_file


def main():
    meta = pd.read_csv(PROCESSED_DIR / "metadata.csv")
    device = get_device()
    model = load_wavlm(device)
    X = np.stack([wavlm_embedding_from_file(model, RAW_DIR / p, device) for p in tqdm(meta["path"], desc="WavLM")])
    np.savez_compressed(PROCESSED_DIR / "wavlm_features.npz", X=X)
    print(f"Kaydedildi: {PROCESSED_DIR / 'wavlm_features.npz'}  X {X.shape}")


if __name__ == "__main__":
    main()
