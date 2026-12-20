import numpy as np

from voicemood.calibration import distance_to_training, ece, fit_temperature, subtract_speaker_neutral
from voicemood.inference import apply_temperature


def _calibrated_sample(n=20000, k=8, seed=0):
    """Etiketleri kendi olasılıklarından çekilen (yani mükemmel kalibre) yapay tahminler."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 2, size=(n, k))
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(k, p=p) for p in probs])
    return probs, y


def test_kalibre_tahminde_ece_kucuk():
    probs, y = _calibrated_sample()
    assert ece(probs, y) < 0.02


def test_asiri_guven_sicaklikla_geri_bulunur():
    probs, y = _calibrated_sample()
    overconfident = apply_temperature(probs, 0.5)             # olasılıklar keskinleştirildi
    T = fit_temperature(overconfident, y)
    assert 1.8 < T < 2.2                                       # doğru cevap: 2
    assert ece(apply_temperature(overconfident, T), y) < ece(overconfident, y)


def test_uzaklik_egitim_disini_ayirir():
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, size=(2000, 2, 768)).astype(np.float32)
    same = rng.normal(0, 1, size=(200, 2, 768)).astype(np.float32)
    shifted = same + 0.5
    distance = distance_to_training(train)
    assert np.median(distance(shifted)) > np.median(distance(same))


def test_konusmaci_notr_ortalamasi_cikarilir():
    X = np.arange(12, dtype=np.float32).reshape(4, 1, 3)
    speakers = np.array(["a", "a", "b", "b"])
    neutral = np.array([True, False, True, False])
    out = subtract_speaker_neutral(X, speakers, neutral)
    np.testing.assert_allclose(out[0], 0)
    np.testing.assert_allclose(out[2], 0)
    np.testing.assert_allclose(out[1], X[1] - X[0])
