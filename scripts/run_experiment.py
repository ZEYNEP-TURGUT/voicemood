"""Modelleri RAVDESS konuşma verisinde karşılaştırır.

Kullanım:
    python scripts/run_experiment.py                                  # Adım 4: rastgele bölme
    python scripts/run_experiment.py --protocol speaker               # Adım 5 + 6: konuşmacıdan bağımsız
                                                                      # (temiz ve +GA modeller birlikte)
    python scripts/run_experiment.py --models CNN --seeds 42 -v       # tek model, ayrıntılı çıktı

Bölme protokolleri:
    random   (Adım 4) Kayıtlar rastgele, sınıf oranları korunarak %70 eğitim / %10 doğrulama /
             %20 test olarak bölünür. 5 farklı tohumla tekrarlanır.
    speaker  (Adım 5) 24 oyuncu 6 gruba ayrılır; her turda 4 oyuncu yalnızca testte bulunur.
             6 tur sonunda her oyuncu bir kez test edilmiş olur.
Sonuçlar tekrarlar/turlar üzerinden ortalama ± standart sapma olarak raporlanır.

Çıktılar (results/metrics/):
    {name}_metrics.csv       her model × koşu için test metrikleri
    {name}_predictions.csv   her test örneğinin gerçek ve tahmin edilen etiketi
    {name}_history.csv       her epoch'un kayıp ve doğruluk değerleri
Eğitilmiş modeller: models/{name}/{model}_run{koşu}.pt (GitHub'a yüklenmez)

Kaldığı yerden devam: Sonuçlar her eğitimden sonra diske yazılır. Betik yarıda kesilirse
(ör. bilgisayar kapanırsa) aynı komut tekrar çalıştırıldığında tamamlanmış eğitimler atlanır.
Baştan başlamak için: --fresh

Model dosyası kontrolü (speaker protokolü): results/metrics'teki CSV'ler GitHub'da bulunur, eğitilmiş
modeller bulunmaz. Gürültü testi (Adım 6) bu modelleri kullandığı için, CSV'de tamamlanmış görünen bir
eğitimin model dosyası yoksa o eğitim atlanmaz, yeniden yapılır ve eski satırları yenileriyle değiştirilir.
Rastgele bölmenin (Adım 4) modelleri sonraki adımlarda kullanılmadığı için bu kontrol orada yapılmaz.
"""

import argparse

import pandas as pd

from voicemood.config import METRICS_DIR, MODELS_DIR, SEED, get_device
from voicemood.experiment import MODELS, artifact_exists, drop_run, load_ravdess_features, run_fold, save_artifact
from voicemood.splits import random_split_with_val, speaker_folds
from voicemood.torch_data import encode_labels


def main():
    parser = argparse.ArgumentParser()
    standard = [m for m in MODELS if "corpora" not in MODELS[m]]   # Adım 9 modelleri: scripts/run_multicorpus.py
    parser.add_argument("--models", nargs="+", default=standard, choices=standard)
    parser.add_argument("--protocol", choices=["random", "speaker"], default="random")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46],
                        help="random protokolünde tekrar tohumları")
    parser.add_argument("--folds", type=int, nargs="+", default=None,
                        help="speaker protokolünde çalıştırılacak turlar (varsayılan: 0-5 hepsi)")
    parser.add_argument("--name", default=None, help="çıktı dosyalarının ön eki (varsayılan: protokole göre)")
    parser.add_argument("--no-save", action="store_true", help="eğitilmiş modelleri diske kaydetme")
    parser.add_argument("--fresh", action="store_true", help="önceki sonuçları yok say, baştan başla")
    parser.add_argument("-v", "--verbose", action="store_true", help="her 5 epoch'ta bir ilerleme yazdır")
    args = parser.parse_args()

    meta, features = load_ravdess_features()
    y = encode_labels(meta["emotion"])
    device = get_device()
    name = args.name or {"random": "step4_random", "speaker": "step5_speaker"}[args.protocol]

    # Her "koşu" (run) bir bölme ve bir tohum: random'da 5 tohum, speaker'da 6 tur
    if args.protocol == "random":
        runs = [(seed, seed, random_split_with_val(y, seed=seed)) for seed in args.seeds]
        if args.models == standard:   # Adım 4 yalnızca temiz eğitimle karşılaştırır
            args.models = [m for m in standard if not m.endswith("+GA")]
    else:
        folds = speaker_folds(meta["actor"])
        runs = [(k, SEED + k, folds[k]) for k in (args.folds if args.folds is not None else range(len(folds)))]
    print(f"Cihaz: {device} | {len(y)} kayıt | protokol {args.protocol} | modeller {args.models} "
          f"| {len(runs)} koşu\n")

    paths = {kind: METRICS_DIR / f"{name}_{kind}.csv" for kind in ("metrics", "predictions", "history")}
    rows = {kind: [] for kind in paths}
    if not args.fresh and paths["metrics"].exists():   # kaldığı yerden devam
        rows = {kind: pd.read_csv(path).to_dict("records") for kind, path in paths.items()}
        print(f"Önceki sonuçlar bulundu: {len(rows['metrics'])} eğitim tamamlanmış, bunlar atlanacak.\n")
    done = {(r["model"], r["run"]) for r in rows["metrics"]}
    need_models = args.protocol == "speaker" and not args.no_save   # Adım 6 bu modelleri yükler

    for run, seed, split in runs:
        test_idx = split[2]
        for model_name in args.models:
            artifact_path = MODELS_DIR / name / f"{model_name}_run{run}"
            if (model_name, run) in done:
                if not need_models or artifact_exists(artifact_path):
                    continue
                print(f"koşu {run} | {model_name}: sonuç CSV'de var ama model dosyası yok, yeniden eğitiliyor")
                rows = drop_run(rows, model_name, run)
            metrics, y_pred, history, artifact = run_fold(model_name, features, y, split, seed, device,
                                                          log_every=5 if args.verbose else 0)
            if not args.no_save:   # models/{ad}/{model}_run{koşu}.pt — Adım 6'da gürültü testinde kullanılır
                save_artifact(artifact, artifact_path)
            print(f"koşu {run} | {model_name:8s} | doğruluk {metrics['accuracy']:.4f} | UAR {metrics['uar']:.4f} "
                  f"| {metrics['epochs_run']:3d} epoch | {metrics['seconds']:.0f} sn")
            rows["metrics"].append({"model": model_name, "run": run, "seed": seed, **metrics})
            rows["predictions"] += [{"model": model_name, "run": run, "index": i, "y_true": t, "y_pred": p}
                                    for i, t, p in zip(test_idx, y[test_idx], y_pred)]
            rows["history"] += [{"model": model_name, "run": run, **h} for h in history]

            # Her eğitimden sonra kaydet: betik yarıda kesilirse bu eğitim kaybolmasın
            METRICS_DIR.mkdir(parents=True, exist_ok=True)
            for kind, path in paths.items():
                pd.DataFrame(rows[kind]).to_csv(path, index=False)

    results = pd.DataFrame(rows["metrics"])
    results = results[results["model"].isin(args.models)]

    summary = results.groupby("model", sort=False)[["accuracy", "f1", "uar"]].agg(["mean", "std"])
    print("\n" + summary.round(4).to_string())


if __name__ == "__main__":
    main()
