"""Projede kullanılan ses veri setlerini indirir ve açar.

Kullanım:
    python scripts/download_data.py            # hepsi (eksik olanlar)
    python scripts/download_data.py speech     # yalnızca RAVDESS konuşma

Veri setleri:
    speech  RAVDESS konuşma, 1440 kayıt   (Livingstone & Russo, 2018) — ana veri setimiz
    song    RAVDESS şarkı,   1012 kayıt   — yalnızca makaleyi yeniden üretmek için
    tess    TESS,            2800 kayıt   (Dupuis & Pichora-Fuller, 2010) — yalnızca makale için

Kaynaklar ve lisanslar:
    RAVDESS: https://doi.org/10.5281/zenodo.1188976          CC BY-NC-SA 4.0
    TESS:    https://doi.org/10.5683/SP2/E8H2MF              CC BY-NC 4.0
    Lisanslar veriyi yeniden dağıtmaya izin vermediği için GitHub'a koymuyoruz.
"""

import json
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from voicemood.config import RAW_DIR

HEADERS = {"User-Agent": "voicemood-downloader"}
MAX_RETRIES = 20

ZENODO = "https://zenodo.org/api/records/1188976/files/{}/content"
ZIP_DATASETS = {
    # ad: (zip dosyası, hedef klasör, beklenen .wav sayısı)
    "speech": ("Audio_Speech_Actors_01-24.zip", RAW_DIR / "RAVDESS", 1440),
    "song": ("Audio_Song_Actors_01-24.zip", RAW_DIR / "RAVDESS_song", 1012),
}

TESS_DIR = RAW_DIR / "TESS"
TESS_FILE_LIST = "https://borealisdata.ca/api/datasets/:persistentId/?persistentId=doi:10.5683/SP2/E8H2MF"
TESS_FILE_URL = "https://borealisdata.ca/api/access/datafile/{}"
TESS_EXPECTED = 2800


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def count_wavs(folder):
    return len(list(folder.rglob("*.wav"))) if folder.exists() else 0


def get_total_size(url):
    """İndirmeden önce dosyanın toplam boyutunu öğrenir (yalnızca başlıkları ister)."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            request = urllib.request.Request(url, method="HEAD", headers=HEADERS)
            with urllib.request.urlopen(request, timeout=60) as response:
                return int(response.headers["Content-Length"])
        except OSError:
            time.sleep(5)
    raise SystemExit(f"Sunucuya ulaşılamadı: {url}")


def download(url, path, total=None, show_progress=True):
    """Dosyayı parça parça indirir. Bağlantı koparsa kaldığı yerden devam eder.

    HTTP 'Range' başlığı sunucuya "bana dosyanın X. baytından sonrasını gönder" der.
    Böylece yavaş veya kopan bağlantılarda baştan başlamak gerekmez. İnen veri önce
    '.part' dosyasına yazılır; boyutu doğrulanınca asıl adına taşınır.
    """
    part_path = path.with_name(path.name + ".part")
    if total is None:  # boyut bilinmiyorsa sunucuya sor
        total = get_total_size(url)
    with tqdm(total=total, unit="B", unit_scale=True, desc=path.name, disable=not show_progress) as bar:
        for attempt in range(1, MAX_RETRIES + 1):
            done = part_path.stat().st_size if part_path.exists() else 0
            bar.n = done
            bar.refresh()
            if done >= total:
                break
            try:
                request = urllib.request.Request(url, headers={**HEADERS, "Range": f"bytes={done}-"})
                with urllib.request.urlopen(request, timeout=60) as response, open(part_path, "ab") as f:
                    while chunk := response.read(256 * 1024):
                        f.write(chunk)
                        bar.update(len(chunk))
            except OSError as e:  # zaman aşımı, bağlantı kopması vb.
                bar.write(f"Bağlantı koptu ({e}). {attempt}/{MAX_RETRIES}. deneme, 5 sn sonra devam...")
                time.sleep(5)

    # Boyut kontrolü: eksik inen dosyayı asla tamamlanmış sayma
    if part_path.stat().st_size != total:
        raise SystemExit(f"{path.name} indirilemedi. Komutu tekrar çalıştırırsan kaldığı yerden devam eder.")
    part_path.rename(path)


# ---------------------------------------------------------------------------
# RAVDESS (Zenodo'da tek zip)
# ---------------------------------------------------------------------------
def get_zip_dataset(name):
    zip_name, target_dir, expected = ZIP_DATASETS[name]
    if count_wavs(target_dir) == expected:
        print(f"[{name}] zaten hazır: {target_dir} ({expected} dosya)")
        return

    zip_path = RAW_DIR / zip_name
    if not zip_path.exists():
        download(ZENODO.format(zip_name), zip_path)

    print(f"[{name}] zip açılıyor...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(target_dir)

    found = count_wavs(target_dir)
    if found != expected:
        raise SystemExit(f"[{name}] {found} dosya bulundu, {expected} bekleniyordu. Zip'i silip tekrar dene.")
    zip_path.unlink()  # yer kaplamasın
    print(f"[{name}] tamam: {target_dir}")


# ---------------------------------------------------------------------------
# TESS (Borealis Dataverse'te 2800 ayrı dosya)
# ---------------------------------------------------------------------------
def get_tess():
    if count_wavs(TESS_DIR) == TESS_EXPECTED:
        print(f"[tess] zaten hazır: {TESS_DIR} ({TESS_EXPECTED} dosya)")
        return

    # 1) Dosya listesini al (her dosyanın kimliği, adı ve boyutu)
    request = urllib.request.Request(TESS_FILE_LIST, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        files = json.load(response)["data"]["latestVersion"]["files"]
    files = [(f["dataFile"]["id"], f["dataFile"]["filename"], f["dataFile"]["filesize"]) for f in files]

    # 2) Daha önce tam inmiş olanları atla (kaldığı yerden devam)
    TESS_DIR.mkdir(parents=True, exist_ok=True)
    todo = [f for f in files if not ((TESS_DIR / f[1]).exists() and (TESS_DIR / f[1]).stat().st_size == f[2])]
    print(f"[tess] {len(files) - len(todo)} dosya zaten var, {len(todo)} dosya indirilecek")

    # 3) Dosyaları 8'er 8'er paralel indir: her istek ~1 sn beklediği için sırayla indirmek çok yavaş olur
    def fetch(item):
        file_id, name, size = item
        download(TESS_FILE_URL.format(file_id), TESS_DIR / name, total=size, show_progress=False)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(tqdm(pool.map(fetch, todo), total=len(todo), desc="TESS", unit="dosya"))

    found = count_wavs(TESS_DIR)
    if found != TESS_EXPECTED:
        raise SystemExit(f"[tess] {found} dosya var, {TESS_EXPECTED} bekleniyordu. Komutu tekrar çalıştır.")
    print(f"[tess] tamam: {TESS_DIR}")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or ["speech", "song", "tess"]
    for name in wanted:
        if name == "tess":
            get_tess()
        elif name in ZIP_DATASETS:
            get_zip_dataset(name)
        else:
            raise SystemExit(f"Bilinmeyen veri seti: {name}. Seçenekler: speech, song, tess")


if __name__ == "__main__":
    main()
