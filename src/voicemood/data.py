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

TESS dosya adı 3 parçadan oluşur, örnek: OAF_back_angry.wav

    OAF / YAF   Konuşmacı: Older / Younger Adult Female (64 ve 26 yaşında iki kadın)
    back        Söylenen kelime ("Say the word back" cümlesindeki hedef kelime)
    angry       Duygu (TESS'te 'sakin' yok; 'ps' = pleasant surprise)
"""

from pathlib import Path

import pandas as pd

from voicemood.config import EMOTIONS, RAW_DIR

# TESS duygu adlarını RAVDESS'teki adlara eşle: iki veri seti aynı etiketleri kullansın
TESS_EMOTIONS = {
    "neutral": "neutral",
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "fear": "fearful",
    "disgust": "disgust",
    "ps": "surprised",
}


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


def parse_tess_filename(filename):
    """Bir TESS dosya adını çözümler.

    Örnek:
        >>> parse_tess_filename("OAF_back_angry.wav")
        {'emotion': 'angry', 'speaker': 'OAF', 'word': 'back', 'gender': 'female'}
    """
    speaker, word, emotion = Path(filename).stem.split("_")
    speaker = speaker.upper()
    if speaker == "OA":  # veri setindeki tek hatalı adlandırılmış dosya (OA_bite_neutral.wav)
        speaker = "OAF"
    return {
        "emotion": TESS_EMOTIONS[emotion.lower()],
        "speaker": speaker,
        "word": word.lower(),
        "gender": "female",  # TESS'teki iki konuşmacı da kadın
    }


def build_metadata(data_dir=RAW_DIR / "RAVDESS"):
    """Tüm .wav dosyalarını tarar ve her dosya için bir satır içeren tablo oluşturur."""
    rows = []
    for path in sorted(Path(data_dir).rglob("*.wav")):
        info = parse_filename(path.name)
        info["path"] = str(path.relative_to(RAW_DIR))  # bilgisayardan bağımsız göreli yol
        rows.append(info)
    return pd.DataFrame(rows)


def build_paper_metadata():
    """Referans makalenin veri setini kurar: RAVDESS konuşma + RAVDESS şarkı + TESS (5252 kayıt).

    Her satırda 'corpus' (hangi veri setinden geldiği) ve 'speaker' (konuşmacı kimliği)
    sütunları bulunur. Konuşmacı kimliği, Adım 5'te konuşmacıdan bağımsız bölme için gerekli.
    """
    speech = build_metadata(RAW_DIR / "RAVDESS").assign(corpus="ravdess_speech")
    song = build_metadata(RAW_DIR / "RAVDESS_song").assign(corpus="ravdess_song")
    ravdess = pd.concat([speech, song], ignore_index=True)
    ravdess["speaker"] = "RAV" + ravdess["actor"].astype(str).str.zfill(2)

    tess_rows = []
    for path in sorted((RAW_DIR / "TESS").rglob("*.wav")):
        info = parse_tess_filename(path.name)
        info["path"] = str(path.relative_to(RAW_DIR))
        tess_rows.append(info)
    tess = pd.DataFrame(tess_rows).assign(corpus="tess")

    columns = ["corpus", "speaker", "gender", "emotion", "path"]
    return pd.concat([ravdess[columns], tess[columns]], ignore_index=True)


# --- CREMA-D (Adım 9: ek eğitim verisi) -------------------------------------------------
# Dosya adı örneği: 1001_DFA_ANG_XX.wav
#     1001  oyuncu (1001–1091: 48 erkek, 43 kadın, 20–74 yaş)
#     DFA   cümle (12 farklı İngilizce cümle; ör. DFA = "Don't forget a jacket")
#     ANG   duygu (6 duygu; 'sakin' ve 'şaşkın' yok)
#     XX    yoğunluk (LO düşük, MD orta, HI yüksek, XX belirtilmemiş)
CREMAD_EMOTIONS = {"ANG": "angry", "DIS": "disgust", "FEA": "fearful", "HAP": "happy", "NEU": "neutral",
                   "SAD": "sad"}


def parse_cremad_filename(filename):
    actor, sentence, emotion, level = Path(filename).stem.split("_")
    return {"speaker": f"CRE{actor}", "sentence": sentence, "emotion": CREMAD_EMOTIONS[emotion],
            "intensity": level}


def build_cremad_metadata(data_dir=RAW_DIR / "CREMA-D" / "AudioWAV", min_bytes=10_000):
    """CREMA-D tablosu. min_bytes: Veri setinde birkaç bozuk / boş dosya var (ör. 44 baytlık
    1076_MTI_SAD_XX.wav); 10 KB'den küçük dosyalar (~0.3 sn'den kısa) atlanır."""
    rows = []
    for path in sorted(Path(data_dir).glob("*.wav")):
        if path.stat().st_size < min_bytes:
            continue
        rows.append({**parse_cremad_filename(path.name), "path": str(path.relative_to(RAW_DIR))})
    return pd.DataFrame(rows).assign(corpus="cremad")
