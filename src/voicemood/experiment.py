"""Deney altyapısı: Her modeli aynı veri, aynı bölmeler ve aynı metriklerle çalıştırmak.

Karşılaştırmanın adil olması için bütün modeller aynı fonksiyondan (run_fold) geçer:

    1. Öznitelikleri standardize et (istatistikler yalnızca eğitim kümesinden)
    2. Modeli eğitim kümesinde eğit
    3. Test kümesinde tahmin yap ve metrikleri hesapla

Modeller MODELS sözlüğünde tanımlı. Her model hangi özniteliği kullandığını ve nasıl
eğitileceğini (optimizer, epoch, erken durdurma, veri artırma) kendisi taşır.
"""

import time

import joblib
import numpy as np
import pandas as pd
import torch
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
from voicemood.train import compute_metrics, fit, predict, predict_proba, set_seed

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
MODELS["WavLM+KN"] = dict(MODELS["WavLM"], speaker_norm=True)
MODELS["CNN-LSTM+KN"] = dict(MODELS["CNN-LSTM"], speaker_norm=True)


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
    wavlm_path = PROCESSED_DIR / "wavlm_features.npz"                  # Adım 5d
    if wavlm_path.exists():
        features["wavlm"] = np.load(wavlm_path)["X"]

    augment_path = PROCESSED_DIR / "noisy" / "augment.npz"     # Adım 6 (scripts/extract_noisy_features.py)
    if augment_path.exists():
        features["log_mel_augment"] = np.load(augment_path)["log_mel"]      # [2, 1440, 64, 301] float16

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


def run_svm(X, y, train_idx, val_idx, test_idx, seed):
    """SVM'in hiperparametreleri eğitim+doğrulama kümesinde 5 katlı çapraz doğrulamayla seçilir."""
    fit_idx = np.concatenate([train_idx, val_idx])
    scaler = Standardizer(axis=0).fit(X[fit_idx])
    search = GridSearchCV(SVC(random_state=seed), {"C": [1, 10, 100], "gamma": ["scale", 0.01]}, cv=5, n_jobs=-1)
    search.fit(scaler.transform(X[fit_idx]), y[fit_idx])
    artifact = {"estimator": search.best_estimator_, "scaler": scaler}
    return search.predict(scaler.transform(X[test_idx])), [], artifact


def run_torch(spec, X, y, train_idx, val_idx, test_idx, seed, device, batch_size=32, log_every=0, noise_copies=None):
    set_seed(seed)
    axis = norm_axis(spec, X)
    scaler = Standardizer(axis=axis).fit(X[train_idx])
    if spec.get("noise_aug"):
        # Görünümler: temiz + gürültülü kopyalar. Standardizasyon yalnızca temiz eğitim verisinden.
        views = [X[train_idx]] + [copy[train_idx].astype(np.float32) for copy in noise_copies]
        train_loader = make_multiview_loader([scaler.transform(v) for v in views], y[train_idx], batch_size, seed)
    else:
        train_loader = make_loader(scaler.transform(X[train_idx]), y[train_idx], batch_size, shuffle=True, seed=seed)
    test_loader = make_loader(scaler.transform(X[test_idx]), y[test_idx], batch_size)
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, spec["epochs"]) if spec.get("cosine") else None

    history = fit(model, train_loader, eval_loader, optimizer, spec["epochs"], device, log_every=log_every,
                  select_best=spec["select_best"], patience=spec.get("patience"), augment=spec["augment"],
                  scheduler=scheduler)
    y_pred, _ = predict(model, test_loader, device)
    artifact = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "scaler": scaler}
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
        y_pred, history, artifact = run_svm(X, y, train_idx, val_idx, test_idx, seed)
    else:
        noise_copies = features.get("log_mel_augment") if spec.get("noise_aug") else None
        if spec.get("noise_aug") and noise_copies is None:
            raise SystemExit("Gürültülü kopyalar yok. Önce: python scripts/extract_noisy_features.py")
        y_pred, history, artifact = run_torch(spec, X, y, train_idx, val_idx, test_idx, seed, device,
                                              log_every=log_every, noise_copies=noise_copies)
    metrics = compute_metrics(y[test_idx], y_pred)
    metrics["seconds"] = time.time() - start
    metrics["epochs_run"] = len(history)
    return metrics, y_pred, history, artifact


def save_artifact(artifact, path):
    """Eğitilmiş modeli diske kaydeder (PyTorch modelleri .pt, SVM .joblib)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if "state_dict" in artifact:
        torch.save({"state_dict": artifact["state_dict"], "mean": artifact["scaler"].mean,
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
    model = MODELS[name]["build"]()
    model.load_state_dict(saved["state_dict"])
    model.eval()
    model.to(device)

    def predict_fn(X):
        loader = make_loader(scaler.transform(X), np.zeros(len(X), dtype=np.int64), batch_size=64)
        return predict_proba(model, loader, device) if proba else predict(model, loader, device)[0]
    return predict_fn


def model_inputs(name, features):
    """Bir modelin beklediği öznitelikleri hazırlar (gerekiyorsa konuşmacı normalizasyonu dahil)."""
    spec = MODELS[name]
    X = features[spec["feature"]]
    return speaker_normalize(X, features["actor"], norm_axis(spec, X)) if spec.get("speaker_norm") else X
