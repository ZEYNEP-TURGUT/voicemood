"""Gürültülü kayıtların WavLM temsillerini çıkarır (Adım 6).

Kullanım:
    python scripts/extract_noisy_pretrained.py      (~6 dk)

scripts/extract_noisy_features.py'nin WavLM karşılığıdır; aynı koşullar ve aynı tohumlar:

1) Test için: Her gürültü türü (beyaz, pembe) ve SNR seviyesi (20, 10, 5, 0 dB) için
   1440 kaydın tamamına gürültü eklenir ve WavLM'den geçirilir.
       → data/processed/noisy/wavlm_{tür}_{snr}.npz     X [1440, 13, 768]
2) Eğitimde veri artırma için: Her kaydın 2 gürültülü kopyası (tür ve SNR 0–20 dB rastgele).
       → data/processed/noisy/wavlm_augment.npz         X [2, 1440, 13, 768]

WavLM'e ses, temiz WavLM özniteliklerinde olduğu gibi sessizliği kırpılmış ama 3 saniyeye
getirilmemiş hâliyle verilir; gürültü bu sese eklenir. SNR, konuşmanın gücüne göre ayarlanır.
Boyut tasarrufu için float16 saklanır. Yalnızca katman ortalamaları (X) saklanır: arayüz için
seçilen model (WavLM+NK-A5) yalnızca bunları kullanır.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

from voicemood.config import PROCESSED_DIR, RAW_DIR, get_device
from voicemood.features import load_audio, trim_silence
from voicemood.noise import NOISE_TYPES, SNR_LEVELS, add_noise
from voicemood.pretrained import load_wavlm, wavlm_embedding

OUT_DIR = PROCESSED_DIR / "noisy"
N_AUGMENT_COPIES = 2


def main():
    meta = pd.read_csv(PROCESSED_DIR / "metadata.csv")
    device = get_device()
    model = load_wavlm(device)
    conditions = [(k, kind, snr) for k, kind in enumerate(NOISE_TYPES) for snr in SNR_LEVELS]
    test = {f"{kind}_{snr}": [] for _, kind, snr in conditions}
    augment = []

    for i, path in enumerate(tqdm(meta["path"], desc="WavLM (gürültülü)")):
        clean = trim_silence(load_audio(RAW_DIR / path))
        for k, kind, snr in conditions:
            rng = np.random.default_rng([i, k, snr])                   # log-mel ile aynı tohum
            test[f"{kind}_{snr}"].append(wavlm_embedding(model, add_noise(clean, snr, kind, rng), device)[0])
        rng = np.random.default_rng([i, 999])
        copies = []
        for _ in range(N_AUGMENT_COPIES):
            kind = NOISE_TYPES[rng.integers(len(NOISE_TYPES))]
            snr = rng.uniform(0, 20)
            copies.append(wavlm_embedding(model, add_noise(clean, snr, kind, rng), device)[0])
        augment.append(copies)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for condition, X in test.items():
        np.savez_compressed(OUT_DIR / f"wavlm_{condition}.npz", X=np.stack(X).astype(np.float16))
    X_aug = np.stack(augment, axis=1).astype(np.float16)
    np.savez_compressed(OUT_DIR / "wavlm_augment.npz", X=X_aug)
    print(f"Kaydedildi: {len(test)} koşul + artırma kopyaları {X_aug.shape} → {OUT_DIR}")


if __name__ == "__main__":
    main()
