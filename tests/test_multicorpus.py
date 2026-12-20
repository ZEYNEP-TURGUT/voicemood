"""Adım 9: ses seviyesi normalizasyonu, ham ses artırması, maskeli kayıp ve nötr/sakin birleştirme."""

import numpy as np
import pandas as pd
import torch

from voicemood.audio_augment import augment_audio
from voicemood.config import EMOTION_NAMES
from voicemood.crosscorpus import mask_calm
from voicemood.data import parse_cremad_filename
from voicemood.features import normalize_loudness
from voicemood.inference import merge_calm
from voicemood.multicorpus import allowed_mask, masked_loss, sample_weights


def test_normalize_loudness_reaches_target():
    y = 0.01 * np.random.default_rng(0).standard_normal(16000).astype(np.float32)
    z = normalize_loudness(y, -36.0)
    assert abs(20 * np.log10(np.sqrt(np.mean(z ** 2))) - (-36.0)) < 0.1
    assert np.all(normalize_loudness(np.zeros(100, dtype=np.float32)) == 0)    # sessiz kayda dokunma


def test_augment_audio_is_reproducible_and_finite():
    y = np.sin(np.linspace(0, 2000, 24000)).astype(np.float32) * 0.1
    a = augment_audio(y, np.random.default_rng([0, 1, 0]))
    b = augment_audio(y, np.random.default_rng([0, 1, 0]))
    assert np.array_equal(a, b) and np.isfinite(a).all() and np.abs(a).max() <= 1.0


def test_cremad_filename():
    info = parse_cremad_filename("1001_DFA_ANG_XX.wav")
    assert info == {"speaker": "CRE1001", "sentence": "DFA", "emotion": "angry", "intensity": "XX"}


def test_masked_loss_ignores_missing_classes():
    meta = pd.DataFrame({"corpus": ["ravdess", "cremad"], "emotion": ["calm", "sad"]})
    allowed = allowed_mask(meta)
    assert allowed[0].all() and not allowed[1, EMOTION_NAMES.index("calm")]
    logits = torch.zeros(1, 8)
    logits[0, EMOTION_NAMES.index("calm")] = 50.0          # yanlış ama CREMA-D'de olmayan sınıf
    y = torch.tensor([EMOTION_NAMES.index("sad")])
    masked = masked_loss(logits, y, torch.from_numpy(allowed[1:]))
    assert masked.item() < masked_loss(logits, y, torch.ones(1, 8, dtype=torch.bool)).item()
    assert abs(masked.item() - np.log(6)) < 1e-4           # 6 izinli sınıf arasında eşit


def test_sample_weights_balance_corpus_and_class():
    meta = pd.DataFrame({"corpus": ["ravdess"] * 2 + ["cremad"] * 6, "emotion": ["sad", "happy"] + ["sad"] * 6})
    w = sample_weights(meta, np.arange(8))
    assert np.isclose(w[:1].sum(), w[2:].sum()) and np.isclose(w[0], w[1])


def test_merge_calm_and_mask_calm():
    probs = np.array([[0.2, 0.3, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]])
    merged, names = merge_calm(probs, EMOTION_NAMES)
    assert "calm" not in names and np.isclose(merged[0, names.index("neutral")], 0.5) and np.isclose(merged.sum(), 1)
    masked = mask_calm(probs, EMOTION_NAMES)
    assert masked[0, EMOTION_NAMES.index("calm")] == 0 and np.isclose(masked.sum(), 1)
