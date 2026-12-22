"""Arayüzdeki son modelin (models/final_v2_RC) bir kaydı analiz etme süresi.

Ölçülen: dosyayı okuma + ön işleme (16 kHz, sessizlik kırpma, ses seviyesi) + WavLM + 5 tohumlu
topluluk + sıcaklık; yani arayüzde "kayıt bitti → sonuç" arasındaki hesaplama süresi. Arayüz
sesi kayıt bittikten sonra işler (akış hâlinde değil).

Rastgele (tohum 0) 60 RAVDESS konuşma kaydı; ilk 10'u ısınma olarak atılır. Ayrıca 10 kaydın
art arda eklenmesiyle oluşan uzun bir kayıt (pencereli analiz) 5 kez ölçülür.
Gerçek zaman oranı (RTF) = hesaplama süresi / kayıt süresi; 1'den küçükse kayıttan hızlıdır.

Kullanım:
    python scripts/measure_speed.py              # MPS (varsa) ve CPU
Çıktı:
    results/metrics/inference_speed.csv
"""

import glob
import platform
import time

import numpy as np
import pandas as pd
import torch

from voicemood.config import METRICS_DIR, MODELS_DIR, RAW_DIR
from voicemood.features import SAMPLE_RATE, load_audio
from voicemood.inference import EmotionRecognizer

N_CLIPS, N_WARMUP, N_LONG = 60, 10, 10


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def measure(device, paths):
    start = time.perf_counter()
    recognizer = EmotionRecognizer(MODELS_DIR / "final_v2_RC", device=device)
    load_seconds = time.perf_counter() - start

    times, durations = [], []
    for i, path in enumerate(paths):
        start = time.perf_counter()
        y = recognizer.prepare(load_audio(path), SAMPLE_RATE)
        recognizer.analyze(y)
        sync(device)
        if i >= N_WARMUP:
            times.append(time.perf_counter() - start)
            durations.append(len(y) / SAMPLE_RATE)
    times, durations = np.array(times), np.array(durations)

    long = np.concatenate([recognizer.prepare(load_audio(p), SAMPLE_RATE) for p in paths[:N_LONG]])
    long_times = []
    for _ in range(5):
        start = time.perf_counter()
        recognizer.analyze(long)
        sync(device)
        long_times.append(time.perf_counter() - start)

    return {"device": device.type, "machine": platform.machine(), "model_load_s": load_seconds,
            "n_clips": len(times), "clip_mean_s": durations.mean(),
            "clip_median_ms": 1000 * np.median(times), "clip_p90_ms": 1000 * np.percentile(times, 90),
            "rtf_median": np.median(times / durations),
            "long_clip_s": len(long) / SAMPLE_RATE, "long_median_ms": 1000 * np.median(long_times)}


def main():
    paths = sorted(glob.glob(str(RAW_DIR / "RAVDESS" / "**" / "03-01-*.wav"), recursive=True))
    paths = [paths[i] for i in np.random.default_rng(0).choice(len(paths), N_CLIPS, replace=False)]
    devices = ([torch.device("mps")] if torch.backends.mps.is_available() else []) + [torch.device("cpu")]
    rows = [measure(device, paths) for device in devices]
    results = pd.DataFrame(rows).round(4)
    results.to_csv(METRICS_DIR / "inference_speed.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
