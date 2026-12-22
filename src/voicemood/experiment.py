"""Deney altyapısı: Her modeli aynı veri, aynı bölmeler ve aynı metriklerle çalıştırmak.

Karşılaştırmanın adil olması için bütün modeller aynı fonksiyondan (run_fold) geçer:

    1. Öznitelikleri standardize et (istatistikler yalnızca eğitim kümesinden)
    2. Modeli eğitim kümesinde eğit
    3. Test kümesinde tahmin yap ve metrikleri hesapla

Modeller MODELS sözlüğünde tanımlı. Her model hangi özniteliği kullandığını ve nasıl
eğitileceğini (optimizer, epoch, erken durdurma, veri artırma) kendisi taşır.
"""

import time
from functools import partial

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

from voicemood.augment import spec_augment
from voicemood.config import PROCESSED_DIR
from voicemood.models.bilstm import BiLSTM
from voicemood.models.cnn import CNN2D
from voicemood.models.cnn_lstm import CNNLSTM
from voicemood.models.co_lstm import CoLSTM
from voicemood.models.pretrained_head import PretrainedHead
from voicemood.optim import AdaBound
from voicemood.torch_data import Standardizer, make_loader, make_multiview_loader
from voicemood.train import compute_metrics, fit, predict_proba, set_seed

# Bizim modellerimiz: Adam + cosine öğrenme oranı, en fazla 100 epoch, doğrulama kaybına göre
# en iyi epoch (30 epoch iyileşme olmazsa dur), SpecAugment veri artırma.
OUR_TRAINING = dict(optimizer="adam", lr=1e-3, weight_decay=1e-4, epochs=100, patience=30,
                    select_best=True, augment=spec_augment, cosine=True)
# Referans makale: AdaBound, 50 epoch, son epoch'taki model, veri artırma yok.
PAPER_TRAINING = dict(optimizer="adabound", lr=1e-3, epochs=50, select_best=False, augment=None)

MODELS = {
    # ad          öznitelik            model sınıfı   eğitim ayarları
    "CNN":      dict(feature="log_mel", build=CNN2D, **OUR_TRAINING),
    "BiLSTM":   dict(feature="log_mel", build=BiLSTM, **OUR_TRAINING),
    "CNN-LSTM": dict(feature="log_mel", build=CNNLSTM, **OUR_TRAINING),
    "Co-LSTM":  dict(feature="paper_mfcc_mean", build=CoLSTM, **PAPER_TRAINING),
    "SVM":      dict(feature="paper_mfcc_mean", build=None),   # scikit-learn, makaledeki en iyi klasik model
}
# Adım 6: Aynı modeller, eğitimde gürültüyle veri artırma ile ("+GA": gürültü artırma).
# Eğitim kayıtlarının her biri her epoch'ta temiz veya 2 gürültülü kopyasından biri olarak görülür.
for _name in ["CNN", "BiLSTM", "CNN-LSTM"]:
    MODELS[f"{_name}+GA"] = dict(MODELS[_name], noise_aug=True)

# Adım 5d: Görülmemiş konuşmacıda başarıyı artırma denemeleri.
#   WavLM     önceden eğitilmiş ses modelinin temsilleri + küçük sınıflandırıcı (transfer öğrenme)
#   +KN       konuşmacı normalizasyonu: her konuşmacının öznitelikleri kendi ortalamasına göre ölçeklenir
PRETRAINED_TRAINING = dict(optimizer="adam", lr=1e-3, weight_decay=1e-4, epochs=100, patience=20,
                           select_best=True, augment=None, cosine=True, norm_axis=0)
MODELS["WavLM"] = dict(feature="wavlm", build=PretrainedHead, **PRETRAINED_TRAINING)
MODELS["WavLM+KN"] = dict(MODELS["WavLM"], speaker_norm="all")
MODELS["CNN-LSTM+KN"] = dict(MODELS["CNN-LSTM"], speaker_norm="all")
# Adım 5d (devam):
#   -MS      zaman özeti olarak ortalamanın yanına standart sapma da eklenir (mean + std)
#   -L       WavLM-Large: 24 Transformer katmanı (+ giriş = 25), 1024 boyut
#   +NK      nötr kalibrasyon: konuşmacı yalnızca kendi NÖTR kayıtlarının ortalamasına göre
#            merkezlenir (arayüzde: "önce nötr bir cümle okuyun"); gerçekçi konuşmacı normalizasyonu
MODELS["WavLM-MS"] = dict(MODELS["WavLM"], feature="wavlm_ms", build=partial(PretrainedHead, dim=1536))
MODELS["WavLM-L"] = dict(MODELS["WavLM"], feature="wavlm_large", build=partial(PretrainedHead, n_layers=25, dim=1024))
MODELS["WavLM-L-MS"] = dict(MODELS["WavLM"], feature="wavlm_large_ms",
                            build=partial(PretrainedHead, n_layers=25, dim=2048))
for _name in ["WavLM", "WavLM-MS", "WavLM-L", "WavLM-L-MS"]:
    MODELS[f"{_name}+NK"] = dict(MODELS[_name], speaker_norm="neutral")
for _name in ["WavLM-MS", "WavLM-L", "WavLM-L-MS"]:
    MODELS[f"{_name}+KN"] = dict(MODELS[_name], speaker_norm="all")
#   -A       ayarlı sınıflandırıcı: hidden 512, dropout 0.2, lr 1e-3. Ayarlar DOĞRULAMA kümesinde
#            seçildi (scripts/tune_head.py, results/metrics/step5_tuning_WavLM+NK.csv)
#   -A5      aynı ayarlarla 5 farklı tohum; test tahmini olasılıkların ortalaması (tohum topluluğu)
TUNED_HEAD = partial(PretrainedHead, hidden=512, dropout=0.2)
for _name in ["WavLM+NK", "WavLM+KN"]:
    MODELS[f"{_name}-A"] = dict(MODELS[_name], build=TUNED_HEAD)
    MODELS[f"{_name}-A5"] = dict(MODELS[f"{_name}-A"], n_seeds=5)
# Adım 6b: Arayüz için seçilen model ve en iyi spektrogram modeli, gürültüyle veri artırma ile.
MODELS["WavLM+NK-A5+GA"] = dict(MODELS["WavLM+NK-A5"], noise_aug=True)
# Arayüzde kullanıcı kalibrasyonu atlarsa kullanılacak yedek model (nötr kalibrasyon yok).
MODELS["WavLM-A5+GA"] = dict(MODELS["WavLM+NK-A5+GA"], speaker_norm=None)
# Klasik modeller aynı WavLM temsilleri üzerinde: Başarı temsillerden mi, sinir ağından mı geliyor?
#   Girdi: nötr kalibrasyonlu WavLM temsillerinin 13 katman ortalaması (768 boyut)
#   SVM  makalenin en iyi klasik modeli (Adım 3)
#   GBM  gradyan artırmalı karar ağaçları (scikit-learn HistGradientBoosting; LightGBM ile aynı
#        histogram tabanlı algoritma ailesi, ek kurulum gerektirmez)
_CLASSICAL_WAVLM = dict(feature="wavlm", build=None, speaker_norm="neutral", pool_layers=True)
MODELS["WavLM+NK-SVM"] = dict(_CLASSICAL_WAVLM, classical="svm")
MODELS["WavLM+NK-GBM"] = dict(_CLASSICAL_WAVLM, classical="gbm")
# Adım 9: Yeni ön işleme (ses seviyesi normalizasyonu) + ortam artırması (yankı, EQ, gürültü, MP3,
# seviye), isteğe bağlı CREMA-D. Eğitimleri src/voicemood/multicorpus.py yapar; burada yalnızca
# kaydedilmiş modelleri yükleyebilmek (load_predictor) için tanımlılar.
#   R   yalnızca RAVDESS          RC  RAVDESS + CREMA-D
for _corpora, _tag in [(("ravdess",), "R"), (("ravdess", "cremad"), "RC")]:
    MODELS[f"WavLM2-{_tag}"] = dict(feature="wavlm2", build=TUNED_HEAD, corpora=_corpora, speaker_norm=None,
                                    n_seeds=5)
    MODELS[f"WavLM2-{_tag}+NK"] = dict(MODELS[f"WavLM2-{_tag}"], speaker_norm="neutral")


def load_ravdess_features():
    """RAVDESS konuşma kayıtlarının tablosunu ve tüm öznitelik türlerini yükler.

    log_mel, mfcc, mfcc_mean → ravdess_features.npz (Adım 2, metadata.csv ile aynı sıra)
    paper_mfcc_mean          → paper_features.npz içinden RAVDESS konuşma satırları (Adım 3),
                                dosya yoluna göre eşleştirilerek aynı sıraya getirilir
    """
    meta = pd.read_csv(PROCESSED_DIR / "metadata.csv")
    data = np.load(PROCESSED_DIR / "ravdess_features.npz")
    features = {key: data[key] for key in data.files}

    features["actor"] = meta["actor"].to_numpy()                       # konuşmacı normalizasyonu için
    features["neutral"] = (meta["emotion"] == "neutral").to_numpy()   # nötr kalibrasyon için
    for key in ["wavlm", "wavlm_large"]:                               # Adım 5d
        path = PROCESSED_DIR / f"{key}_features.npz"
        if path.exists():
            data_pre = np.load(path)
            features[key] = data_pre["X"]
            if "S" in data_pre.files:                                  # mean + std: öznitelik ekseninde yan yana
                features[f"{key}_ms"] = np.concatenate([data_pre["X"], data_pre["S"]], axis=-1)

    augment_path = PROCESSED_DIR / "noisy" / "augment.npz"     # Adım 6 (scripts/extract_noisy_features.py)
    if augment_path.exists():
        features["log_mel_augment"] = np.load(augment_path)["log_mel"]      # [2, 1440, 64, 301] float16
    augment_path = PROCESSED_DIR / "noisy" / "wavlm_augment.npz"   # Adım 6b (extract_noisy_pretrained.py)
    if augment_path.exists():
        features["wavlm_augment"] = np.load(augment_path)["X"]              # [2, 1440, 13, 768] float16

    paper_meta = pd.read_csv(PROCESSED_DIR / "paper_metadata.csv")
    paper_X = np.load(PROCESSED_DIR / "paper_features.npz")["X"]
    row_of = {path: i for i, path in enumerate(paper_meta["path"])}
    features["paper_mfcc_mean"] = paper_X[[row_of[p] for p in meta["path"]]]
    return meta, features


def norm_axis(spec, X):
    """Standardizasyon ekseni — spektrogram: mel bandı başına; vektör ve WavLM: öznitelik başına."""
    return spec.get("norm_axis", (0, 2) if X.ndim == 3 else 0)


def speaker_normalize(X, speakers, axis):
    """Konuşmacı normalizasyonu: Her konuşmacının özniteliklerini kendi ortalaması ve standart
    sapmasıyla ölçekler.

    Neden? Bir insanın sesi doğal olarak kalın veya ince, yüksek veya alçak olabilir. Model
    bunu duygu sanabilir. Her konuşmacının ortalamasını çıkarınca geriye "bu kişinin sesi
    KENDİ normaline göre nasıl değişti?" bilgisi kalır; duygu da tam olarak budur.

    Etiket kullanılmaz: Yalnızca o konuşmacının kayıtlarının özniteliklerine bakılır. Test
    konuşmacısı için bu, modelin o kişinin birkaç kaydını (duygusunu bilmeden) önceden
    dinlemesine karşılık gelir. Arayüzde aynı kişiden uzun bir kayıt geldiğinde, kaydın
    parçaları üzerinden aynı işlem yapılabilir.
    """
    X = X.astype(np.float32).copy()
    for speaker in np.unique(speakers):
        rows = speakers == speaker
        X[rows] = (X[rows] - X[rows].mean(axis=axis, keepdims=True)) / (X[rows].std(axis=axis, keepdims=True) + 1e-8)
    return X


def neutral_calibrate(X, speakers, neutral):
    """Nötr kalibrasyon: Her konuşmacının özniteliklerinden, yalnızca o kişinin NÖTR
    kayıtlarının ortalaması çıkarılır.

    speaker_normalize, kişinin bütün kayıtlarını kullanır ve RAVDESS'te her kişi her duyguyu
    eşit sayıda kaydettiği için iyimser bir sonuç verir. Gerçek kullanımda ise kişinin hangi
    duygularla konuşacağını bilemeyiz. Bunun yerine arayüz kullanıcıdan önce birkaç nötr
    cümle okumasını isteyebilir; bu fonksiyon tam olarak bu durumu taklit eder.

    Nötr kayıtların kendileri için ortalama, o kaydın DIŞINDAKİ nötr kayıtlardan alınır
    (birini dışarıda bırak). Böylece bir test kaydı kendi kalibrasyonuna katılmaz.
    Ölçekleme yapılmaz (yalnızca merkezleme): RAVDESS'te kişi başına 4 nötr kayıt var;
    bu kadar azla güvenilir bir standart sapma hesaplanamaz.
    """
    X = X.astype(np.float32).copy()
    for speaker in np.unique(speakers):
        rows = np.flatnonzero(speakers == speaker)
        ref = rows[neutral[rows]]
        ref_sum, n = X[ref].sum(axis=0), len(ref)
        ref_values = X[ref].copy()
        X[rows] -= ref_sum / n
        X[ref] += ref_sum / n - (ref_sum - ref_values) / (n - 1)   # nötr kayıtlar: kendisi hariç ortalama
    return X


def run_svm(X, y, train_idx, val_idx, test_idx, seed):
    """SVM'in hiperparametreleri eğitim+doğrulama kümesinde 5 katlı çapraz doğrulamayla seçilir."""
    fit_idx = np.concatenate([train_idx, val_idx])
    scaler = Standardizer(axis=0).fit(X[fit_idx])
    search = GridSearchCV(SVC(random_state=seed), {"C": [1, 10, 100], "gamma": ["scale", 0.01]}, cv=5, n_jobs=-1)
    search.fit(scaler.transform(X[fit_idx]), y[fit_idx])
    artifact = {"estimator": search.best_estimator_, "scaler": scaler}
    return search.predict(scaler.transform(X[test_idx])), [], artifact


def train_torch_model(spec, X, y, train_idx, val_idx, test_idx, seed, device, batch_size=32, log_every=0,
                      noise_copies=None):
    """Bir PyTorch modelini eğitir. Döndürür: eğitilmiş model, standardizasyon nesnesi, eğitim geçmişi."""
    set_seed(seed)
    axis = norm_axis(spec, X)
    scaler = Standardizer(axis=axis).fit(X[train_idx])
    if spec.get("noise_aug"):
        # Görünümler: temiz + gürültülü kopyalar. Standardizasyon yalnızca temiz eğitim verisinden.
        views = [X[train_idx]] + [copy[train_idx].astype(np.float32) for copy in noise_copies]
        train_loader = make_multiview_loader([scaler.transform(v) for v in views], y[train_idx], batch_size, seed)
    else:
        train_loader = make_loader(scaler.transform(X[train_idx]), y[train_idx], batch_size, shuffle=True, seed=seed)
    # Makale ayarında doğrulama kümesi kullanılmaz; kayıp eğrisi için test kümesi izlenir.
    eval_idx = val_idx if spec["select_best"] else test_idx
    eval_loader = make_loader(scaler.transform(X[eval_idx]), y[eval_idx], batch_size)

    model = spec["build"]()
    if spec["optimizer"] == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"])
    else:
        optimizer = AdaBound(model.parameters(), lr=spec["lr"], final_lr=0.1)
    # Cosine zamanlayıcı: öğrenme oranı eğitim boyunca yarım kosinüs eğrisiyle sıfıra iner.
    # Başta büyük adımlarla hızlı öğrenir, sonda küçük adımlarla kararlı bir noktaya yerleşir.
    # cosine_t_max: son modelde (Adım 8a) epoch sayısı kısaltılsa da öğrenme oranı eğrisi aynı kalsın diye
    t_max = spec.get("cosine_t_max", spec["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, t_max) if spec.get("cosine") else None

    history = fit(model, train_loader, eval_loader, optimizer, spec["epochs"], device, log_every=log_every,
                  select_best=spec["select_best"], patience=spec.get("patience"), augment=spec["augment"],
                  scheduler=scheduler)
    return model, scaler, history


def run_gbm(X, y, train_idx, val_idx, test_idx, seed):
    """Gradyan artırma: Ağaçlar sırayla eklenir; her yeni ağaç öncekilerin hatalarını düzeltir.
    Erken durdurma için eğitim verisinin %10'u ayrılır; 20 tur iyileşme olmazsa durulur."""
    scaler = Standardizer(axis=0).fit(X[train_idx])
    model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_leaf_nodes=15,
                                           l2_regularization=1.0, early_stopping=True, n_iter_no_change=20,
                                           random_state=seed)
    model.fit(scaler.transform(X[train_idx]), y[train_idx])
    artifact = {"estimator": model, "scaler": scaler}
    return model.predict(scaler.transform(X[test_idx])), [], artifact


def run_torch(spec, X, y, train_idx, val_idx, test_idx, seed, device, batch_size=32, log_every=0, noise_copies=None):
    """n_seeds > 1 ise aynı model farklı rastgele başlangıçlarla birkaç kez eğitilir ve test
    tahmini, modellerin olasılıklarının ortalamasıyla yapılır (tohum topluluğu).

    Neden? Her eğitim farklı rastgele ağırlıklarla başlar ve biraz farklı hatalar yapar.
    Ortalama alınınca bu rastgele hatalar birbirini kısmen götürür; sonuç daha kararlı olur.
    """
    n_seeds = spec.get("n_seeds", 1)
    models, history = [], []
    for k in range(n_seeds):
        model, scaler, h = train_torch_model(spec, X, y, train_idx, val_idx, test_idx, seed + 1000 * k, device,
                                             batch_size, log_every, noise_copies)
        models.append(model)
        history += [dict(row, seed_index=k) for row in h] if n_seeds > 1 else h
    test_loader = make_loader(scaler.transform(X[test_idx]), y[test_idx], batch_size)
    y_pred = np.mean([predict_proba(m, test_loader, device) for m in models], axis=0).argmax(axis=1)
    state_dicts = [{k: v.cpu() for k, v in m.state_dict().items()} for m in models]
    artifact = {"state_dicts": state_dicts, "scaler": scaler}
    return y_pred, history, artifact


def run_fold(name, features, y, split, seed, device, log_every=0):
    """Bir modeli bir bölmede çalıştırır.

    Döndürür: metrikler, test tahminleri, eğitim geçmişi ve "artifact" (eğitilmiş model +
    standardizasyon istatistikleri; Adım 6'da gürültülü testler için diske kaydedilir).
    """
    spec = MODELS[name]
    X = model_inputs(name, features)
    train_idx, val_idx, test_idx = split
    start = time.time()
    if spec["build"] is None:
        run_classical = run_gbm if spec.get("classical") == "gbm" else run_svm
        y_pred, history, artifact = run_classical(X, y, train_idx, val_idx, test_idx, seed)
    else:
        noise_copies = None
        if spec.get("noise_aug"):
            copies = features.get(f"{spec['feature']}_augment")
            if copies is None:
                raise SystemExit("Gürültülü kopyalar yok. Önce: python scripts/extract_noisy_features.py "
                                 "(WavLM için: python scripts/extract_noisy_pretrained.py)")
            # Konuşmacı normalizasyonu / nötr kalibrasyon her gürültülü kopyaya ayrıca uygulanır:
            # kişi kalibrasyon cümlesini de aynı gürültülü ortamda okumuş olur.
            noise_copies = [normalize_speakers(spec, copy, features) for copy in copies]
        y_pred, history, artifact = run_torch(spec, X, y, train_idx, val_idx, test_idx, seed, device,
                                              log_every=log_every, noise_copies=noise_copies)
    metrics = compute_metrics(y[test_idx], y_pred)
    metrics["seconds"] = time.time() - start
    metrics["epochs_run"] = len(history)
    return metrics, y_pred, history, artifact


def artifact_exists(path):
    """save_artifact ile kaydedilmiş model diskte var mı (.pt veya .joblib, boş olmayan dosya)?"""
    files = (path.with_suffix(suffix) for suffix in (".pt", ".joblib"))
    return any(f.exists() and f.stat().st_size > 0 for f in files)


def drop_run(rows, model_name, run):
    """Sonuç tablolarından bir model × koşunun satırlarını çıkarır (yeniden eğitilmeden önce)."""
    return {kind: [r for r in records if not (r["model"] == model_name and r["run"] == run)]
            for kind, records in rows.items()}


def save_artifact(artifact, path):
    """Eğitilmiş modeli diske kaydeder (PyTorch modelleri .pt, SVM .joblib)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if "state_dicts" in artifact:
        torch.save({"state_dicts": artifact["state_dicts"], "mean": artifact["scaler"].mean,
                    "std": artifact["scaler"].std, "axis": artifact["scaler"].axis}, path.with_suffix(".pt"))
    else:
        joblib.dump(artifact, path.with_suffix(".joblib"))


def load_predictor(name, path, device, proba=False):
    """Kaydedilmiş bir modeli yükler ve "öznitelik → tahmin" fonksiyonu döndürür.

    proba=True: sınıf yerine 8 duygunun olasılıklarını döndürür (yalnızca PyTorch modelleri).
    Not: +KN modellerine verilen öznitelikler önceden speaker_normalize'dan geçirilmiş olmalı.
    """
    if MODELS[name]["build"] is None:
        artifact = joblib.load(path.with_suffix(".joblib"))
        return lambda X: artifact["estimator"].predict(artifact["scaler"].transform(X))

    saved = torch.load(path.with_suffix(".pt"), weights_only=False)
    scaler = Standardizer(axis=saved["axis"])
    scaler.mean, scaler.std = saved["mean"], saved["std"]
    models = []
    for state_dict in saved.get("state_dicts") or [saved["state_dict"]]:   # eski dosyalar: tek model
        model = MODELS[name]["build"]()
        model.load_state_dict(state_dict)
        models.append(model.eval().to(device))

    def predict_fn(X):
        loader = make_loader(scaler.transform(X), np.zeros(len(X), dtype=np.int64), batch_size=64)
        probs = np.mean([predict_proba(m, loader, device) for m in models], axis=0)
        return probs if proba else probs.argmax(axis=1)
    return predict_fn


def model_inputs(name, features):
    """Bir modelin beklediği öznitelikleri hazırlar (gerekiyorsa konuşmacı normalizasyonu dahil)."""
    spec = MODELS[name]
    X = normalize_speakers(spec, features[spec["feature"]], features)
    return X.mean(axis=1) if spec.get("pool_layers") else X     # [N, katman, boyut] → [N, boyut]


def normalize_speakers(spec, X, features):
    """Modelin ayarına göre konuşmacı normalizasyonu (+KN) veya nötr kalibrasyon (+NK) uygular."""
    if spec.get("speaker_norm") == "all":
        return speaker_normalize(X, features["actor"], norm_axis(spec, X))
    if spec.get("speaker_norm") == "neutral":
        return neutral_calibrate(X, features["actor"], features["neutral"])
    return X
