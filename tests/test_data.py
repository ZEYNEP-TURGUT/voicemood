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


def test_dogrulama_bolmesi_ortusmez():
    import numpy as np
    from voicemood.splits import random_split_with_val

    labels = np.repeat(np.arange(8), 50)     # 8 sınıf × 50 örnek
    train, val, test = random_split_with_val(labels)
    assert len(train) + len(val) + len(test) == len(labels)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    assert len(test) == 80 and len(val) == 40


def test_konusmaci_bolmesi_sizinti_yok():
    """Hiçbir oyuncu aynı turda hem eğitimde hem testte (veya doğrulamada) bulunmamalı."""
    import numpy as np
    from voicemood.splits import speaker_folds

    actors = np.repeat(np.arange(1, 25), 60)   # RAVDESS: 24 oyuncu × 60 kayıt
    folds = speaker_folds(actors)
    assert len(folds) == 6

    tested = []
    for train, val, test in folds:
        train_a, val_a, test_a = set(actors[train]), set(actors[val]), set(actors[test])
        assert not (train_a & test_a or train_a & val_a or val_a & test_a)    # sızıntı yok
        assert len(test_a) == 4 and len(val_a) == 2 and len(train_a) == 18
        assert sum(a % 2 for a in test_a) == 2                                # 2 erkek + 2 kadın
        assert len(train) + len(val) + len(test) == len(actors)
        tested += list(test_a)
    assert sorted(tested) == list(range(1, 25))    # her oyuncu tam bir kez testte
