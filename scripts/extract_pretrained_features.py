"""1440 RAVDESS kaydını önceden eğitilmiş modelden (WavLM) geçirip temsillerini kaydeder (Adım 5d).

Kullanım:
    python scripts/extract_pretrained_features.py                    # WavLM base (~1 dk)
    python scripts/extract_pretrained_features.py --model wavlm_large  # WavLM large (~5 dk + 1.2 GB indirme)

Çıktı: data/processed/{model}_features.npz (satır sırası metadata.csv ile aynı)
    X  her katmanın zaman ortalaması         base: [1440, 13, 768]   large: [1440, 25, 1024]
    S  her katmanın zaman standart sapması   (aynı boyut)
"""

import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm

from voicemood.config import PROCESSED_DIR, RAW_DIR, get_device
from voicemood.pretrained import PRETRAINED_MODELS, load_wavlm, wavlm_embedding_from_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(PRETRAINED_MODELS), default="wavlm")
    args = parser.parse_args()

    meta = pd.read_csv(PROCESSED_DIR / "metadata.csv")
    device = get_device()
    model = load_wavlm(device, PRETRAINED_MODELS[args.model])
    means, stds = zip(*[wavlm_embedding_from_file(model, RAW_DIR / p, device)
                        for p in tqdm(meta["path"], desc=args.model)])
    out = PROCESSED_DIR / f"{args.model}_features.npz"
    np.savez_compressed(out, X=np.stack(means), S=np.stack(stds))
    print(f"Kaydedildi: {out}  X {np.stack(means).shape}")


if __name__ == "__main__":
    main()
