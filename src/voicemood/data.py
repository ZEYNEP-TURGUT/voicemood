"""RAVDESS dosyalarını okuma ve etiketleme.

RAVDESS dosya adı 7 alandan oluşur, örnek: 03-01-05-02-01-01-12.wav

    Alan  Anlamı        Kodlar
    1     Modalite      01 = ses+video, 02 = yalnızca video, 03 = yalnızca ses
    2     Kanal         01 = konuşma, 02 = şarkı
    3     Duygu         01 nötr, 02 sakin, 03 mutlu, 04 üzgün,
                        05 kızgın, 06 korkmuş, 07 iğrenmiş, 08 şaşırmış
    4     Yoğunluk      01 = normal, 02 = güçlü (nötrde güçlü yok)
    5     Cümle         01 = "Kids are talking by the door"
                        02 = "Dogs are sitting by the door"
    6     Tekrar        01 = 1. tekrar, 02 = 2. tekrar
    7     Oyuncu        01..24 (tek sayılar erkek, çift sayılar kadın)
"""

from pathlib import Path

import pandas as pd

from voicemood.config import EMOTIONS, RAW_DIR


def parse_filename(filename):
    """Bir RAVDESS dosya adını çözümler ve etiketlerini sözlük olarak döndürür.

    Örnek:
        >>> parse_filename("03-01-05-02-01-01-12.wav")
        {'emotion': 'angry', 'intensity': 'strong', 'statement': 1,
         'repetition': 1, 'actor': 12, 'gender': 'female'}

    İpuçları:
        - Path(filename).stem dosya adını uzantısız verir: "03-01-05-02-01-01-12"
        - str.split("-") metni tireden böler ve bir liste döndürür
        - Duygu adını config'teki EMOTIONS sözlüğünden alabilirsin
        - int("05") -> 5
        - Bir sayının tek mi çift mi olduğunu % (mod) operatörü söyler
    """
    # 1) Klasör yolunu ve ".wav" uzantısını at: "03-01-05-02-01-01-12"
    stem = Path(filename).stem

    # 2) Tirelerden böl ve 7 alanı ayrı değişkenlere aç (unpacking)
    modality, channel, emotion, intensity, statement, repetition, actor = stem.split("-")

    # 3) Kodları anlamlı değerlere çevir
    actor = int(actor)
    return {
        "emotion": EMOTIONS[emotion],                              # "05" -> "angry"
        "intensity": "normal" if intensity == "01" else "strong",
        "statement": int(statement),                               # "01" -> 1
        "repetition": int(repetition),
        "actor": actor,
        "gender": "male" if actor % 2 == 1 else "female",          # tek sayı -> erkek
    }


def build_metadata(data_dir=RAW_DIR / "RAVDESS"):
    """Tüm .wav dosyalarını tarar ve her dosya için bir satır içeren tablo oluşturur."""
    rows = []
    for path in sorted(Path(data_dir).rglob("*.wav")):
        info = parse_filename(path.name)
        info["path"] = str(path.relative_to(RAW_DIR))  # bilgisayardan bağımsız göreli yol
        rows.append(info)
    return pd.DataFrame(rows)
