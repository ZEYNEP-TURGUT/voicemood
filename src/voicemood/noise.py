"""Gürültü ekleme: Modellerin gürültülü ortamlardaki dayanıklılığını ölçmek (Adım 6).

SNR (Signal-to-Noise Ratio, sinyal-gürültü oranı) sesin gürültüden ne kadar güçlü olduğunu
desibel (dB) cinsinden söyler:

    SNR = 10 · log10( P_sinyal / P_gürültü )        P = ortalama güç = mean(x²)

    20 dB → sinyal gürültüden 100 kat güçlü   (sessiz bir oda)
    10 dB → 10 kat                             (kalabalık bir kafe)
     5 dB → ~3 kat                             (gürültülü bir sokak)
     0 dB → eşit güçte                          (konuşma ile gürültü aynı yükseklikte)

İstenen SNR için gürültünün ne kadar ölçekleneceği formülden çekilir:

    P_gürültü_hedef = P_sinyal / 10^(SNR/10)
    ölçek = sqrt( P_gürültü_hedef / P_gürültü )

Gürültü türleri:
    white (beyaz)  Tüm frekanslarda eşit güç ("şşş" sesi, cızırtı). Yüksek frekansları bastırır.
    pink  (pembe)  Güç frekansla azalır (1/f). Doğadaki ve ortamdaki gürültülere daha yakındır
                   (yağmur, uğultu, kalabalık); konuşmanın önemli olduğu düşük frekansları örter.
"""

import numpy as np

NOISE_TYPES = ("white", "pink")
SNR_LEVELS = (20, 10, 5, 0)


def white_noise(n, rng):
    return rng.standard_normal(n)


def pink_noise(n, rng):
    """Beyaz gürültünün frekans spektrumunu 1/sqrt(f) ile şekillendirir → güç ∝ 1/f."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.arange(len(spectrum))
    freqs[0] = 1                                   # sıfıra bölmeyi önle (DC bileşeni)
    return np.fft.irfft(spectrum / np.sqrt(freqs), n)


def add_noise(y, snr_db, kind="white", rng=None, reference=None):
    """Sese, istenen SNR değerinde gürültü ekler. Gürültü kaydın tamamını kaplar.

    SNR, KONUŞMANIN gücüne göre tanımlanır (sessiz kısımlar hesaba katılmaz):
        reference verilirse  → sinyal gücü bu örneklerden hesaplanır (ör. sessizliği kırpılmış ses)
        verilmezse           → y'nin sıfır olmayan örneklerinden (3 saniyeye tamamlarken eklenen
                               sıfırlar gücü yapay olarak düşürmesin)
    """
    rng = rng if rng is not None else np.random.default_rng()
    noise = white_noise(len(y), rng) if kind == "white" else pink_noise(len(y), rng)
    speech = reference if reference is not None else y[np.abs(y) > 1e-6]
    signal_power = np.mean(speech ** 2) if len(speech) else np.mean(y ** 2)
    target_noise_power = signal_power / 10 ** (snr_db / 10)
    noise *= np.sqrt(target_noise_power / np.mean(noise ** 2))
    return (y + noise).astype(np.float32)
