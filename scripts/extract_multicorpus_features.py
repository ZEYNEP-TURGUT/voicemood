"""Adım 9: RAVDESS ve CREMA-D'nin WavLM temsillerini yeni ön işleme ve veri artırmayla çıkarır.

Kullanım:
    python scripts/download_data.py cremad              # önce CREMA-D (~600 MB)
    python scripts/extract_multicorpus_features.py      # RAVDESS ~3 dk, CREMA-D ~15 dk

Her kayıt için:
    ses → mono, 16 kHz → sessizlik kırpma → ses seviyesi normalizasyonu (−36 dBFS) → WavLM   (temiz)
    + 2 artırılmış kopya: kırpılmış ses → yankı / EQ / gürültü / MP3 / seviye → WavLM
      (src/voicemood/audio_augment.py; tohum: [veri seti, kayıt, kopya] → tekrarlanabilir)

Çıktılar (data/processed/v2/):
    {corpus}_metadata.csv
    {corpus}_wavlm.npz      X [N, 13, 768] temiz,  A [2, N, 13, 768] artırılmış (float16)

Kaldığı yerden devam: Kayıtlar 500'lük parçalar hâlinde işlenir ve her parça diske yazılır.
TESS burada çıkarılmaz: Yalnızca test için kullanıldığından temiz hâli yeterli
(src/voicemood/crosscorpus.py, aynı ön işleme).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from voicemood.audio_augment import augment_audio
from voicemood.config import PROCESSED_DIR, RAW_DIR, get_device
from voicemood.data import build_cremad_metadata
from voicemood.features import load_audio, normalize_loudness, trim_silence
from voicemood.pretrained import load_wavlm, wavlm_embedding

OUT_DIR = PROCESSED_DIR / "v2"
N_COPIES = 2
CHUNK = 500
CORPUS_ID = {"ravdess": 0, "cremad": 1}


def corpus_metadata(corpus):
    if corpus == "ravdess":
        meta = pd.read_csv(PROCESSED_DIR / "metadata.csv")
        meta["speaker"] = "RAV" + meta["actor"].astype(str).str.zfill(2)
        return meta.assign(corpus="ravdess")
    return build_cremad_metadata()


def prepare(args):
    """Bir kaydın temiz ve artırılmış dalga formları (CPU'da, paralel çalışır)."""
    corpus, i, path = args
    y = trim_silence(load_audio(RAW_DIR / path))
    views = [normalize_loudness(y)]
    for k in range(N_COPIES):
        views.append(augment_audio(y, np.random.default_rng([CORPUS_ID[corpus], i, k])))
    return views


def extract(corpus, model, device):
    out = OUT_DIR / f"{corpus}_wavlm.npz"
    if out.exists():
        print(f"[{corpus}] zaten var: {out}")
        return
    meta = corpus_metadata(corpus)
    meta.to_csv(OUT_DIR / f"{corpus}_metadata.csv", index=False)
    parts = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(meta), CHUNK):
            part = OUT_DIR / "parts" / f"{corpus}_{start:05d}.npz"
            if not part.exists():
                rows = [(corpus, i, meta["path"][i]) for i in range(start, min(start + CHUNK, len(meta)))]
                embeddings = []
                for views in tqdm(pool.map(prepare, rows), total=len(rows), desc=f"{corpus} {start}/{len(meta)}"):
                    embeddings.append([wavlm_embedding(model, v, device)[0] for v in views])
                part.parent.mkdir(parents=True, exist_ok=True)
                np.savez(part, E=np.asarray(embeddings, dtype=np.float16))   # [n, 1 + kopya, 13, 768]
            parts.append(part)
    E = np.concatenate([np.load(p)["E"] for p in parts])
    np.savez(out, X=E[:, 0], A=E[:, 1:].transpose(1, 0, 2, 3))
    for p in parts:
        p.unlink()
    print(f"[{corpus}] kaydedildi: {out}  X {E[:, 0].shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpora", nargs="+", default=["ravdess", "cremad"], choices=list(CORPUS_ID))
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    model = load_wavlm(device)
    for corpus in args.corpora:
        extract(corpus, model, device)


if __name__ == "__main__":
    main()
