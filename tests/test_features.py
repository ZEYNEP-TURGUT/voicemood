"""features.py için testler. Çalıştırmak için: pytest tests/test_features.py -v"""

import numpy as np

from voicemood.features import (
    DURATION, N_MELS, N_MFCC, SAMPLE_RATE,
    fix_length, log_mel_spectrogram, mfcc, mfcc_mean,
)

TARGET = int(SAMPLE_RATE * DURATION)  # 48.000 örnek


def test_kisa_ses_ortalanarak_uzatilir():
    y = np.ones(1000, dtype=np.float32)
    out = fix_length(y)
    assert len(out) == TARGET
    # Konuşma ortada olmalı: baş ve son sıfır, orta 1
    assert out[0] == 0 and out[-1] == 0 and out[TARGET // 2] == 1


def test_uzun_ses_ortadan_kesilir():
    y = np.arange(TARGET + 1000, dtype=np.float32)
    out = fix_length(y)
    assert len(out) == TARGET
    assert out[0] == 500  # baştan 500 örnek atılmış


def test_oznitelik_boyutlari():
    y = np.random.default_rng(0).normal(size=TARGET).astype(np.float32) * 0.1
    frames = TARGET // 160 + 1  # 301
    assert log_mel_spectrogram(y).shape == (N_MELS, frames)
    assert mfcc(y).shape == (N_MFCC, frames)
    assert mfcc_mean(y).shape == (N_MFCC,)
