import io

import numpy as np
import soundfile as sf

from voicemood.features import SAMPLE_RATE
from voicemood.inference import apply_temperature, decide, load_audio_bytes, prepare_audio, split_windows


def test_kisa_ses_tek_pencere():
    y = np.zeros(int(2.0 * SAMPLE_RATE))
    windows = split_windows(y)
    assert len(windows) == 1 and windows[0][0] == 0.0


def test_uzun_ses_pencereleri_sonu_kapsar():
    y = np.zeros(int(10.0 * SAMPLE_RATE))
    windows = split_windows(y)
    starts = [s for s, _ in windows]
    assert starts[:3] == [0.0, 1.5, 3.0]
    assert all(len(w) == 3 * SAMPLE_RATE for _, w in windows)
    assert starts[-1] + 3.0 == 10.0                      # son pencere kaydın sonuna hizalı


def test_belirsizlik_karari():
    emotions = ["a", "b", "c"]
    sure = decide(np.array([0.7, 0.2, 0.1]), emotions, 0.5)
    unsure = decide(np.array([0.4, 0.35, 0.25]), emotions, 0.5)
    assert sure["confident"] and sure["emotion"] == "a"
    assert not unsure["confident"] and [e for e, _ in unsure["top2"]] == ["a", "b"]


def test_stereo_ve_ornekleme_hizi_donusumu():
    sr = 44_100
    t = np.arange(sr) / sr
    tone = 0.5 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    y = prepare_audio(np.stack([tone, tone], axis=1), sr)
    assert y.ndim == 1 and abs(len(y) - SAMPLE_RATE) < 0.05 * SAMPLE_RATE


def test_wav_baytlarini_okuma():
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(8000, dtype=np.float32), 8000, format="WAV")
    y, sr = load_audio_bytes(buffer.getvalue())
    assert sr == 8000 and len(y) == 8000


def test_sicaklik_siralamayi_korur_guveni_dusurur():
    probs = np.array([[0.90, 0.05, 0.03, 0.02], [0.10, 0.60, 0.20, 0.10]])
    scaled = apply_temperature(probs, 1.5)
    np.testing.assert_allclose(scaled.sum(axis=1), 1.0)
    assert (scaled.argmax(axis=1) == probs.argmax(axis=1)).all()
    assert (scaled.max(axis=1) < probs.max(axis=1)).all()
    np.testing.assert_allclose(apply_temperature(probs, 1.0), probs)
