"""RAVDESS (yalnızca ses, konuşma) veri setini Zenodo'dan indirir ve açar.

Kullanım:
    python scripts/download_data.py

Kaynak: Livingstone & Russo (2018), https://doi.org/10.5281/zenodo.1188976
Lisans: CC BY-NC-SA 4.0 — bu yüzden veriyi GitHub'a koymuyoruz, herkes buradan indiriyor.
"""

import time
import urllib.request
import zipfile

from tqdm import tqdm

from voicemood.config import RAW_DIR

URL = "https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content"
ZIP_PATH = RAW_DIR / "Audio_Speech_Actors_01-24.zip"
PART_PATH = RAW_DIR / "Audio_Speech_Actors_01-24.zip.part"  # yarım kalan indirme
TARGET_DIR = RAW_DIR / "RAVDESS"
EXPECTED_FILES = 1440  # 24 oyuncu x 60 kayıt
MAX_RETRIES = 20


def get_total_size(url):
    """İndirmeden önce dosyanın toplam boyutunu öğrenir (yalnızca başlıkları ister)."""
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "voicemood-downloader"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def download(url, path, part_path):
    """Dosyayı parça parça indirir. Bağlantı koparsa kaldığı yerden devam eder.

    HTTP 'Range' başlığı sunucuya "bana dosyanın X. baytından sonrasını gönder" der.
    Böylece yavaş veya kopan bağlantılarda baştan başlamak gerekmez.
    """
    total = get_total_size(url)
    with tqdm(total=total, unit="B", unit_scale=True, desc="İndiriliyor") as bar:
        for attempt in range(1, MAX_RETRIES + 1):
            done = part_path.stat().st_size if part_path.exists() else 0
            bar.n = done
            bar.refresh()
            if done >= total:
                break
            headers = {"User-Agent": "voicemood-downloader", "Range": f"bytes={done}-"}
            try:
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=60) as response, open(part_path, "ab") as f:
                    while chunk := response.read(256 * 1024):
                        f.write(chunk)
                        bar.update(len(chunk))
            except OSError as e:  # zaman aşımı, bağlantı kopması vb.
                bar.write(f"Bağlantı koptu ({e}). {attempt}/{MAX_RETRIES}. deneme, 5 sn sonra kaldığı yerden devam...")
                time.sleep(5)

    # Boyut kontrolü: Eksik inen dosyayı asla zip diye açmaya çalışma
    if part_path.stat().st_size != total:
        raise SystemExit("İndirme tamamlanamadı. Komutu tekrar çalıştırırsan kaldığı yerden devam eder.")
    part_path.rename(path)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Zaten indirilmişse tekrar indirme
    existing = list(TARGET_DIR.rglob("*.wav")) if TARGET_DIR.exists() else []
    if len(existing) == EXPECTED_FILES:
        print(f"Veri zaten hazır: {TARGET_DIR} ({len(existing)} dosya)")
        return

    # Önceki sürümden kalmış bozuk/yarım zip varsa, devam edilecek parça olarak kullan
    if ZIP_PATH.exists() and not zipfile.is_zipfile(ZIP_PATH):
        ZIP_PATH.rename(PART_PATH)

    if not ZIP_PATH.exists():
        download(URL, ZIP_PATH, PART_PATH)

    print("Zip açılıyor...")
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(TARGET_DIR)

    wavs = list(TARGET_DIR.rglob("*.wav"))
    print(f"{len(wavs)} ses dosyası bulundu (beklenen: {EXPECTED_FILES})")
    if len(wavs) != EXPECTED_FILES:
        raise SystemExit("Dosya sayısı beklenenden farklı! İndirme yarım kalmış olabilir, zip'i silip tekrar dene.")

    ZIP_PATH.unlink()  # Yer kaplamasın diye zip'i sil
    print(f"Tamam! Veri şurada: {TARGET_DIR}")


if __name__ == "__main__":
    main()
