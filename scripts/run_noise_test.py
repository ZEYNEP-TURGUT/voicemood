"""Gürültü dayanıklılığı testi (Adım 6): Kaydedilmiş modelleri gürültülü test verisiyle değerlendirir.

Kullanım:
    python scripts/extract_noisy_features.py                    # önce gürültülü öznitelikler
    python scripts/run_experiment.py --protocol speaker         # modelleri eğit ve kaydet
    python scripts/run_noise_test.py                            # temiz + 8 gürültü koşulunda test

Modeller konuşmacıdan bağımsız protokolde (Adım 5) eğitilmiş modellerdir: Her turda model,
o turun test oyuncularının kayıtlarıyla test edilir. Bu kayıtlara bu kez gürültü eklenmiştir.
Model eğitimde gürültü görmemişse (temiz eğitim) bu, "stüdyoda eğitilip gerçek dünyada
kullanılan" bir modelin durumunu taklit eder.

WavLM modelleri için gürültülü temsiller: python scripts/extract_noisy_pretrained.py
Nötr kalibrasyonlu (+NK) modellerde kalibrasyon da aynı gürültü koşulundaki nötr kayıtlarla
yapılır (kişi kalibrasyon cümlesini aynı ortamda okur).

Çıktı: results/metrics/{name}_noise.csv   model × tur × koşul için metrikler
"""

import argparse

import numpy as np
import pandas as pd

from voicemood.config import METRICS_DIR, MODELS_DIR, PROCESSED_DIR, get_device
from voicemood.experiment import MODELS, load_predictor, load_ravdess_features, model_inputs
from voicemood.noise import NOISE_TYPES, SNR_LEVELS
from voicemood.splits import speaker_folds
from voicemood.torch_data import encode_labels
from voicemood.train import compute_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", nargs="+", default=["step5_speaker"],
                        help="modellerin kaydedildiği klasör(ler): models/{name}/")
    args = parser.parse_args()

    meta, clean = load_ravdess_features()
    y = encode_labels(meta["emotion"])
    folds = speaker_folds(meta["actor"])
    device = get_device()

    # Koşullar: temiz + (gürültü türü × SNR)
    conditions = {("clean", np.inf): clean}
    for kind in NOISE_TYPES:
        for snr in SNR_LEVELS:
            data = np.load(PROCESSED_DIR / "noisy" / f"{kind}_{snr}.npz")
            conditions[(kind, snr)] = {"log_mel": data["log_mel"].astype(np.float32),
                                       "paper_mfcc_mean": data["paper_mfcc_mean"],
                                       "actor": clean["actor"], "neutral": clean["neutral"]}
            wavlm_path = PROCESSED_DIR / "noisy" / f"wavlm_{kind}_{snr}.npz"
            if wavlm_path.exists():
                conditions[(kind, snr)]["wavlm"] = np.load(wavlm_path)["X"].astype(np.float32)

    rows = []
    for name in args.name:
        model_dir = MODELS_DIR / name
        if not model_dir.exists():
            print(f"Atlanıyor: {model_dir} yok")
            continue
        for model_name in MODELS:
            feature = MODELS[model_name]["feature"]
            if not all(feature in feats for feats in conditions.values()):
                continue                       # bu öznitelik için gürültülü veri yok (ör. WavLM Large)
            inputs = None                      # koşul başına model girdileri (normalizasyon dahil), bir kez
            for run, (_, _, test_idx) in enumerate(folds):
                path = model_dir / f"{model_name}_run{run}"
                if not (path.with_suffix(".pt").exists() or path.with_suffix(".joblib").exists()):
                    continue
                predict_fn = load_predictor(model_name, path, device)
                if inputs is None:
                    inputs = {condition: model_inputs(model_name, feats) for condition, feats in conditions.items()}
                for (kind, snr), X in inputs.items():
                    y_pred = predict_fn(X[test_idx])
                    rows.append({"model": model_name, "run": run, "noise": kind, "snr": snr,
                                 **compute_metrics(y[test_idx], y_pred)})
            done = [r for r in rows if r["model"] == model_name]
            if done:
                df = pd.DataFrame(done)
                print(f"{model_name:12s} temiz {df[df.noise == 'clean'].accuracy.mean():.3f} | "
                      f"beyaz 0 dB {df[(df.noise == 'white') & (df.snr == 0)].accuracy.mean():.3f} | "
                      f"pembe 0 dB {df[(df.noise == 'pink') & (df.snr == 0)].accuracy.mean():.3f}")

    results = pd.DataFrame(rows)
    out = METRICS_DIR / "step6_noise.csv"
    results.to_csv(out, index=False)
    print(f"\nKaydedildi: {out}")
    table = results.groupby(["model", "noise", "snr"])["accuracy"].mean().unstack(["noise", "snr"])
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
