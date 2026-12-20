"""Arayüzde kullanılacak son modelleri 24 oyuncunun hepsiyle eğitir (Adım 8a).

Kullanım:
    python scripts/train_final.py

Çapraz doğrulama (Adım 5–7) modelin görülmemiş konuşmacılarda ne kadar başarılı olacağını
ÖLÇMEK içindi. Arayüzde kullanılacak model ise mümkün olan en fazla veriyle, yani 24
oyuncunun hepsiyle eğitilir. Ölçülen başarı (%75–78) bu modelin yeni bir kişideki
başarısının tahminidir.

Doğrulama kümesi kalmadığı için erken durdurma yapılamaz. Bunun yerine çapraz doğrulamada
(6 tur × 5 tohum = 30 eğitim) en düşük doğrulama kaybının görüldüğü epoch'ların ortancası
kadar eğitilir. Öğrenme oranı eğrisi (cosine) çapraz doğrulamadakiyle aynı tutulur.

Eğitilen modeller:
    WavLM+NK-A5+GA   nötr kalibrasyonlu (kullanıcı önce nötr cümleler okursa)
    WavLM-A5+GA      kalibrasyonsuz yedek model

Çıktı: models/final/{model}.pt ve models/final/config.json (arayüzün okuyacağı ayarlar)
"""

import json
from datetime import date

import numpy as np
import pandas as pd

from voicemood.config import EMOTION_NAMES, METRICS_DIR, MODELS_DIR, SEED, get_device
from voicemood.experiment import (MODELS, load_ravdess_features, model_inputs, normalize_speakers, save_artifact,
                                  train_torch_model)
from voicemood.pretrained import WAVLM_NAME
from voicemood.torch_data import encode_labels

FINAL_MODELS = ["WavLM+NK-A5+GA", "WavLM-A5+GA"]
CONFIDENCE_THRESHOLD = 0.5      # Adım 7: bu güvenin altında "emin değilim" (kapsam %91, doğruluk %82)
OUT_DIR = MODELS_DIR / "final"


def best_epoch(name):
    """Çapraz doğrulamadaki en iyi epoch'ların ortancası (her tur ve tohum için doğrulama kaybı en düşük olan)."""
    history = pd.read_csv(METRICS_DIR / "step5_speaker_history.csv")
    h = history[history["model"] == name]
    best = h.loc[h.groupby(["run", "seed_index"])["eval_loss"].idxmin(), "epoch"]
    return int(np.ceil(best.median()))


def main():
    meta, features = load_ravdess_features()
    y = encode_labels(meta["emotion"])
    device = get_device()
    metrics = pd.read_csv(METRICS_DIR / "step5_speaker_metrics.csv")
    all_idx = np.arange(len(y))
    config = {"created": date.today().isoformat(), "wavlm": WAVLM_NAME, "emotions": EMOTION_NAMES,
              "confidence_threshold": CONFIDENCE_THRESHOLD, "models": {}}

    for name in FINAL_MODELS:
        base = MODELS[name]
        n_epochs = best_epoch(name)
        spec = dict(base, epochs=n_epochs, cosine_t_max=base["epochs"], select_best=False, patience=None)
        X = model_inputs(name, features)
        copies = [normalize_speakers(spec, c, features) for c in features[f"{spec['feature']}_augment"]]

        state_dicts = []
        for k in range(spec["n_seeds"]):
            model, scaler, history = train_torch_model(spec, X, y, all_idx, all_idx, all_idx, SEED + 1000 * k,
                                                       device, noise_copies=copies)
            state_dicts.append({key: v.cpu() for key, v in model.state_dict().items()})
            print(f"{name} | tohum {k} | {n_epochs} epoch | son eğitim kaybı {history[-1]['train_loss']:.4f} "
                  f"| eğitim doğruluğu {history[-1]['train_acc']:.4f}")
        save_artifact({"state_dicts": state_dicts, "scaler": scaler}, OUT_DIR / name)

        cv = metrics[metrics["model"] == name]
        config["models"][name] = {
            "file": f"{name}.pt", "epochs": n_epochs, "n_seeds": spec["n_seeds"],
            "calibration": "neutral" if spec.get("speaker_norm") == "neutral" else None,
            "cv_accuracy": round(cv["accuracy"].mean(), 4), "cv_uar": round(cv["uar"].mean(), 4),
        }

    (OUT_DIR / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    print(f"\nKaydedildi: {OUT_DIR}")
    print(json.dumps(config["models"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
