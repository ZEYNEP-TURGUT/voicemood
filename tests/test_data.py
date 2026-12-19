"""parse_filename için testler. Çalıştırmak için: pytest tests/test_data.py -v"""

import pytest

from voicemood.data import parse_filename, parse_tess_filename


def test_ornek_dosya():
    assert parse_filename("03-01-05-02-01-01-12.wav") == {
        "emotion": "angry",
        "intensity": "strong",
        "statement": 1,
        "repetition": 1,
        "actor": 12,
        "gender": "female",
    }


def test_erkek_oyuncu_ve_notr():
    info = parse_filename("03-01-01-01-02-02-07.wav")
    assert info["emotion"] == "neutral"
    assert info["intensity"] == "normal"
    assert info["statement"] == 2
    assert info["repetition"] == 2
    assert info["actor"] == 7
    assert info["gender"] == "male"


@pytest.mark.parametrize(
    "code, emotion",
    [("01", "neutral"), ("02", "calm"), ("03", "happy"), ("04", "sad"),
     ("05", "angry"), ("06", "fearful"), ("07", "disgust"), ("08", "surprised")],
)
def test_tum_duygular(code, emotion):
    assert parse_filename(f"03-01-{code}-01-01-01-01.wav")["emotion"] == emotion


def test_klasor_yolu_ile_de_calisir():
    info = parse_filename("data/raw/RAVDESS/Actor_24/03-01-08-02-02-01-24.wav")
    assert info["emotion"] == "surprised"
    assert info["actor"] == 24


def test_tess_dosya_adi():
    assert parse_tess_filename("OAF_back_angry.wav") == {
        "emotion": "angry", "speaker": "OAF", "word": "back", "gender": "female",
    }


@pytest.mark.parametrize(
    "name, emotion, speaker",
    [("YAF_dog_ps.wav", "surprised", "YAF"),
     ("OAF_late_fear.wav", "fearful", "OAF"),
     ("OA_bite_neutral.wav", "neutral", "OAF"),     # hatalı adlandırılmış dosya
     ("YAF_date_Neutral.wav", "neutral", "YAF")],   # büyük harfli duygu adı
)
def test_tess_eslemeleri(name, emotion, speaker):
    info = parse_tess_filename(name)
    assert info["emotion"] == emotion
    assert info["speaker"] == speaker
