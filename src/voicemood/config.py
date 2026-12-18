"""Projenin tüm sabitleri tek yerde: klasör yolları, duygu etiketleri, cihaz seçimi."""

from pathlib import Path

import torch

# --- Klasör yolları (bu dosyanın konumuna göre hesaplanır) ---
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"

# --- RAVDESS duygu kodları (dosya adındaki 3. alan) ---
EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
EMOTION_NAMES = list(EMOTIONS.values())

# --- Tekrarlanabilirlik için sabit tohum ---
SEED = 42


def get_device() -> torch.device:
    """Mümkünse GPU'yu kullan: Apple Silicon'da MPS, NVIDIA'da CUDA, yoksa CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
