"""Ham seste veri artırma (Adım 9): Kayıt ortamı ve mikrofon farklarını taklit etmek.

Adım 8b'de model, farklı bir stüdyoda kaydedilmiş TESS'te ve tarayıcı mikrofonunda belirgin
şekilde kötüleşti. RAVDESS'in bütün kayıtları aynı odada, aynı mikrofonla alındığı için model
bu koşulların dışındaki sesleri hiç görmedi. Burada her eğitim kaydının "farklı bir ortamda
kaydedilmiş gibi" kopyaları üretilir. WavLM dondurulmuş olduğu için artırma, öznitelik
çıkarmadan ÖNCE ham sese uygulanır (scripts/extract_multicorpus_features.py).

Zincir (her adım belirli bir olasılıkla uygulanır):
    1. Oda yankısı (RIR)   p=0.5  Sesin duvarlardan yansıması. Simüle edilmiş dürtü yanıtı:
                                  doğrudan ses + üstel sönümlenen rastgele yansımalar (RT60 0.2–0.8 sn)
    2. Bant geçiren / EQ   p=0.5  Mikrofonların frekans yanıtı: alçak ve yüksek frekansları kesme
                                  (ör. telefon ve dizüstü mikrofonları) + rastgele bir bandı ±6 dB
    3. Gürültü             p=0.6  Beyaz veya pembe gürültü, SNR 0–20 dB (Adım 6 ile aynı)
    4. MP3 sıkıştırması    p=0.3  Kayıpsız olmayan kodlama (tarayıcı, mesajlaşma uygulamaları)
    5. Seviye              her zaman  Ses yüksekliği normalizasyonundan sonra ±10 dB rastgele kazanç
"""

import io

import numpy as np
import scipy.signal
import soundfile as sf

from voicemood.features import SAMPLE_RATE, normalize_loudness
from voicemood.noise import NOISE_TYPES, add_noise


def simulated_rir(rng, sr=SAMPLE_RATE):
    """Simüle edilmiş oda dürtü yanıtı (room impulse response).

    RT60: Sesin 60 dB sönümlenmesi için geçen süre (küçük oda ~0.2 sn, salon ~0.8 sn).
    Genlik e^(−6.9·t/RT60) ile azalır (60 dB = 1000 kat). DRR (doğrudan/yankı enerji oranı)
    0–10 dB: mikrofon konuşmacıya ne kadar yakın.
    """
    rt60 = rng.uniform(0.2, 0.8)
    n = int(min(rt60, 0.6) * sr)
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    tail[:int(0.002 * sr)] = 0.0                              # ilk yansımalar ~2 ms sonra başlar
    drr_db = rng.uniform(0, 10)
    tail *= np.sqrt(1.0 / (np.sum(tail ** 2) * 10 ** (drr_db / 10)))
    tail[0] = 1.0                                             # doğrudan ses
    return tail


def reverb(y, rng):
    wet = scipy.signal.fftconvolve(y, simulated_rir(rng))[:len(y)]
    return wet.astype(np.float32)


def equalize(y, rng, sr=SAMPLE_RATE):
    """Bant geçiren filtre (alt kesim 80–400 Hz, üst kesim 2.5–7.5 kHz) + rastgele bir bandı ±6 dB."""
    low, high = rng.uniform(80, 400), rng.uniform(2500, 7500)
    sos = scipy.signal.butter(int(rng.integers(2, 5)), [low, high], btype="bandpass", fs=sr, output="sos")
    y = scipy.signal.sosfilt(sos, y)
    center = np.exp(rng.uniform(np.log(300), np.log(4000)))   # logaritmik ölçekte rastgele merkez
    band = scipy.signal.butter(2, [center / 1.4, center * 1.4], btype="bandpass", fs=sr, output="sos")
    gain = 10 ** (rng.uniform(-6, 6) / 20)
    return (y + (gain - 1) * scipy.signal.sosfilt(band, y)).astype(np.float32)


def mp3_roundtrip(y, rng, sr=SAMPLE_RATE):
    """Sesi MP3 olarak bellekte kodlayıp geri okur. compression_level: 0 (yüksek kalite) – 1 (düşük)."""
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(y, -1, 1), sr, format="MP3", compression_level=rng.uniform(0.3, 1.0))
    buffer.seek(0)
    decoded, _ = sf.read(buffer, dtype="float32")
    return decoded


def augment_audio(y, rng):
    """Sessizliği kırpılmış temiz sesin artırılmış bir kopyası (seviyesi normalize edilip ±10 dB)."""
    if rng.random() < 0.5:
        y = reverb(y, rng)
    if rng.random() < 0.5:
        y = equalize(y, rng)
    if rng.random() < 0.6:
        y = add_noise(y, rng.uniform(0, 20), NOISE_TYPES[rng.integers(len(NOISE_TYPES))], rng)
    y = normalize_loudness(y)
    if rng.random() < 0.3:
        y = mp3_roundtrip(y, rng)
    level = 10 ** (rng.uniform(-10, 10) / 20)
    return np.clip(y * level, -1, 1).astype(np.float32)
