"""Tüm RAVDESS dosyaları için bir tablo (metadata.csv) oluşturur ve özetini yazdırır.

Kullanım:
    python scripts/make_metadata.py
"""

import soundfile as sf

from voicemood.config import PROCESSED_DIR, RAW_DIR
from voicemood.data import build_metadata


def main():
    df = build_metadata()

    # Sesi tamamen okumadan yalnızca başlık bilgisinden süre ve örnekleme hızını al (çok hızlı)
    infos = [sf.info(RAW_DIR / p) for p in df["path"]]
    df["sample_rate"] = [i.samplerate for i in infos]
    df["duration"] = [round(i.duration, 3) for i in infos]
    df["channels"] = [i.channels for i in infos]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "metadata.csv"
    df.to_csv(out, index=False)

    print(f"{len(df)} kayıt -> {out}\n")
    print("Duygu dağılımı:")
    print(df["emotion"].value_counts().to_string(), "\n")
    print("Cinsiyet:", df["gender"].value_counts().to_dict())
    print("Oyuncu sayısı:", df["actor"].nunique())
    print("Örnekleme hızları:", df["sample_rate"].value_counts().to_dict())
    print("Kanal sayıları:", df["channels"].value_counts().to_dict())
    print(f"Süre (sn): min {df.duration.min():.2f}, ort {df.duration.mean():.2f}, max {df.duration.max():.2f}")


if __name__ == "__main__":
    main()
