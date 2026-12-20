"""Adım 10: Güven kalibrasyonu (temperature scaling, Guo vd. 2017).

Sorun: Model doğru sınıfı çoğu zaman bulsa da gösterdiği güven gerçekçi değil (ör. yanlış
tahminlerde de %99). Çözüm: Olasılıkları tek bir sayıyla (sıcaklık T) yumuşatmak:
p_i^(1/T) / Σ_j p_j^(1/T). En olası duygu değişmez, yani doğruluk aynı kalır; yalnızca
gösterilen yüzdeler değişir.

T nasıl seçilir: Adım 9'un 6 katlı çapraz doğrulamasında her oyuncu, onu hiç duymamış modelle
tahmin edildi. Bu "görülmemiş oyuncu" olasılıklarında negatif log-olabilirlik (NLL) en küçük
olacak şekilde T seçilir. Test verisi (TESS) T seçiminde kullanılmaz.

Ölçütler:
    ECE (expected calibration error): Tahminler güvenlerine göre 15 kutuya ayrılır; her kutuda
        |ortalama güven − doğruluk| farkı, kutudaki örnek oranıyla ağırlıklandırılıp toplanır.
        0 = mükemmel: "%80 eminim" dediği tahminlerin %80'i doğru.
    RAVDESS ECE iki şekilde verilir: "aynı veri" (T, ölçülen verinin kendisiyle seçildi) ve
        "çapraz" (her tur için T, diğer 5 turla seçildi; dürüst tahmin).
    Arayüzde gösterilen olasılıklar ölçülür: RAVDESS'te nötr + sakin birleşik (7 duygu),
        TESS'te sakin maskeli (7 duygu).

Kullanım:
    python scripts/fit_temperature.py
Çıktılar:
    models/final_v2_{R,RC}/config.json   "temperature": {model: T}
    results/metrics/step10_temperature.csv
"""

import json

import numpy as np
import pandas as pd

from voicemood.calibration import (confidence_summary, fit_temperature, nll, oof_probs, ravdess_display,
                                   tess_display, tess_eval_probs)
from voicemood.config import METRICS_DIR, MODELS_DIR, get_device
from voicemood.crosscorpus import tess_features, tess_metadata
from voicemood.inference import EmotionRecognizer, apply_temperature


def main():
    device = get_device()
    tess = tess_metadata()
    rows = []
    for tag in ["R", "RC"]:
        model_dir = MODELS_DIR / f"final_v2_{tag}"
        recognizer = EmotionRecognizer(model_dir, device)
        X_tess = tess_features(recognizer, tess, loudness=True)
        temperatures = {}
        for name in [recognizer.calibrated_name, recognizer.plain_name]:
            probs, y, run_of = oof_probs(name, device)
            T = fit_temperature(probs, y)
            temperatures[name] = round(T, 4)

            # Çapraz: her tur için T diğer 5 turla seçilir
            crossed = np.zeros_like(probs)
            for run in np.unique(run_of):
                other = run_of != run
                crossed[~other] = apply_temperature(probs[~other], fit_temperature(probs[other], y[other]))

            p_tess, y_tess = tess_eval_probs(recognizer, name, X_tess, tess)
            variants = [("RAVDESS (görülmemiş oyuncu)", "T=1 (önce)", probs, y),
                        ("RAVDESS (görülmemiş oyuncu)", "T (aynı veri)", apply_temperature(probs, T), y),
                        ("RAVDESS (görülmemiş oyuncu)", "T (çapraz)", crossed, y),
                        ("TESS", "T=1 (önce)", p_tess, y_tess),
                        ("TESS", "T", apply_temperature(p_tess, T), y_tess)]
            for data, setting, p, truth in variants:
                p, truth = tess_display(p, truth) if data == "TESS" else ravdess_display(p, truth)
                rows.append({"model": name, "temperature": T, "data": data, "setting": setting,
                             "nll": nll(p, truth), **confidence_summary(p, truth)})
            # Kontrol: 8 duygu doğruluğu Adım 9'daki CV sonucuyla aynı olmalı
            print(f"{name:13s} T = {T:.3f} | CV doğruluk (8 duygu) {(probs.argmax(1) == y).mean():.4f}", flush=True)

        config_path = model_dir / "config.json"
        config = json.loads(config_path.read_text())
        config["temperature"] = temperatures
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))

    table = pd.DataFrame(rows)
    table.to_csv(METRICS_DIR / "step10_temperature.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
