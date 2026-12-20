"""Adım 9: Birden fazla veri setiyle ve ortam artırmasıyla eğitim.

Modeller (src/voicemood/experiment.py → MODELS):
    WavLM2-R      yalnızca RAVDESS,      yeni ön işleme + artırma
    WavLM2-RC     RAVDESS + CREMA-D,     yeni ön işleme + artırma
    +NK           nötr kalibrasyonlu sürümleri (Adım 5d ile aynı yöntem)

Değerlendirme Adım 5 ile aynı: RAVDESS'in 6 konuşmacı turu (test oyuncuları hiç görülmez).
CREMA-D yalnızca eğitime ve doğrulamaya katılır (91 oyuncunun 9'u sabit doğrulama, 82'si eğitim).
TESS hiçbir zaman eğitimde kullanılmaz.

Neden özel bir eğitim döngüsü?
    1. Maskeli kayıp: CREMA-D'de "sakin" ve "şaşkın" yok. Bir CREMA-D kaydı için bu iki sınıfın
       logit'leri −∞ yapılır; model "bu kayıt sakin değil" diye yanlış bir şey öğrenmez, yalnızca
       CREMA-D'de var olan 6 duygu arasında ayrım yapmayı öğrenir.
    2. Veri seti × sınıf dengeli örnekleme: CREMA-D RAVDESS'ten ~6 kat büyük. Her (veri seti, duygu)
       grubu eğitimde eşit sıklıkla görülür; böylece RAVDESS'in az olan sınıfları (nötr, sakin,
       şaşkın) CREMA-D'nin kalabalığında kaybolmaz.
    3. Görünümler: Her epoch'ta her kayıt temiz veya 2 artırılmış kopyasından biri olarak görülür.
"""

import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from voicemood.config import EMOTION_NAMES, PROCESSED_DIR, SEED
from voicemood.experiment import MODELS, neutral_calibrate
from voicemood.splits import speaker_folds
from voicemood.torch_data import Standardizer, encode_labels
from voicemood.train import set_seed

V2_DIR = PROCESSED_DIR / "v2"
CV_NAME = "step9_multicorpus"      # 6 turun modelleri (models/) ve sonuç dosyalarının (results/metrics/) adı
TRAINING = dict(lr=1e-3, weight_decay=1e-4, epochs=60, patience=15, batch_size=64)
N_CREMAD_VAL = 9
MISSING = {"ravdess": [], "cremad": ["calm", "surprised"]}   # veri setinde olmayan duygular


def load_corpora(corpora):
    """Veri setlerinin tablosunu, temiz (X) ve artırılmış (A) temsillerini birleştirir."""
    metas, Xs, As = [], [], []
    for corpus in corpora:
        meta = pd.read_csv(V2_DIR / f"{corpus}_metadata.csv")
        data = np.load(V2_DIR / f"{corpus}_wavlm.npz")
        metas.append(meta[["corpus", "speaker", "emotion", "path"]])
        Xs.append(data["X"])
        As.append(data["A"])
    meta = pd.concat(metas, ignore_index=True)
    return meta, np.concatenate(Xs).astype(np.float32), np.concatenate(As, axis=1)


def allowed_mask(meta):
    """[N, 8] — her kayıt için kayıpta kullanılabilecek sınıflar (veri setinde var olanlar)."""
    mask = np.ones((len(meta), len(EMOTION_NAMES)), dtype=bool)
    for corpus, missing in MISSING.items():
        rows = (meta["corpus"] == corpus).to_numpy()
        for emotion in missing:
            mask[rows, EMOTION_NAMES.index(emotion)] = False
    return mask


def splits(meta):
    """RAVDESS'in 6 turu (Adım 5 ile aynı oyuncular) + CREMA-D'nin sabit doğrulama oyuncuları."""
    rav = np.flatnonzero(meta["corpus"] == "ravdess")
    actors = meta["speaker"].iloc[rav].str[3:].astype(int).to_numpy()
    cre = np.flatnonzero(meta["corpus"] == "cremad")
    cre_speakers = np.random.default_rng(SEED).permutation(sorted(meta["speaker"].iloc[cre].unique()))
    cre_val = cre[np.isin(meta["speaker"].iloc[cre], cre_speakers[:N_CREMAD_VAL])]
    cre_train = np.setdiff1d(cre, cre_val)
    return [(np.concatenate([rav[tr], cre_train]), np.concatenate([rav[va], cre_val]), rav[te])
            for tr, va, te in speaker_folds(actors)]


def model_views(name, meta, X, A):
    """Modelin girdileri: temiz [N, 13, 768] ve artırılmış kopyalar (gerekirse nötr kalibrasyonlu)."""
    if MODELS[name]["speaker_norm"] != "neutral":
        return X, [a.astype(np.float32) for a in A]
    speakers, neutral = meta["speaker"].to_numpy(), (meta["emotion"] == "neutral").to_numpy()
    # Kalibrasyon her görünümde ayrı: kişi kalibrasyon cümlelerini de aynı ortamda okumuş olur.
    return neutral_calibrate(X, speakers, neutral), [neutral_calibrate(a, speakers, neutral) for a in A]


def sample_weights(meta, idx):
    """Her (veri seti, duygu) grubunun toplam ağırlığı eşit olacak şekilde örnek ağırlıkları."""
    groups = meta["corpus"].iloc[idx] + "/" + meta["emotion"].iloc[idx]
    return (1.0 / groups.map(groups.value_counts())).to_numpy()


def masked_loss(logits, y, allowed, reduction="mean"):
    return nn.functional.cross_entropy(logits.masked_fill(~allowed, -1e4), y, reduction=reduction)


def train_head(name, views, y, allowed, weights, train_idx, val_idx, val_groups, seed, device, epochs=None):
    """Bir sınıflandırıcı eğitir. epochs verilirse (son model) doğrulama kullanılmaz.

    Doğrulama kaybı: her veri setinin doğrulama kaybının ortalaması (veri setleri eşit ağırlıklı).
    Döndürür: model, scaler, geçmiş
    """
    set_seed(seed)
    clean, copies = views
    scaler = Standardizer(axis=0).fit(clean[train_idx])
    to_tensor = lambda a: torch.from_numpy(scaler.transform(a[train_idx])).to(device)   # noqa: E731
    train_views = torch.stack([to_tensor(clean)] + [to_tensor(c) for c in copies])     # [V, n, 13, 768]
    y_train = torch.from_numpy(y[train_idx]).to(device)
    allowed_train = torch.from_numpy(allowed[train_idx]).to(device)
    w = torch.as_tensor(weights, dtype=torch.float)
    select_best = epochs is None
    if select_best:
        x_val = torch.from_numpy(scaler.transform(clean[val_idx])).to(device)
        y_val, allowed_val = torch.from_numpy(y[val_idx]).to(device), torch.from_numpy(allowed[val_idx]).to(device)

    model = MODELS[name]["build"]().to(device)
    n_epochs = epochs or TRAINING["epochs"]
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING["lr"], weight_decay=TRAINING["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, TRAINING["epochs"])
    generator = torch.Generator().manual_seed(seed)
    history, best = [], (math.inf, None, 0)
    n, bs = len(train_idx), TRAINING["batch_size"]
    for epoch in range(1, n_epochs + 1):
        model.train()
        order = torch.multinomial(w, n, replacement=True, generator=generator).to(device)
        view = torch.randint(len(train_views), (n,), generator=generator).to(device)
        total = 0.0
        for s in range(0, n, bs):
            i, v = order[s:s + bs], view[s:s + bs]
            loss = masked_loss(model(train_views[v, i]), y_train[i], allowed_train[i])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(i)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": total / n}
        if select_best:
            model.eval()
            with torch.no_grad():
                losses = masked_loss(model(x_val), y_val, allowed_val, reduction="none").cpu().numpy()
            row["eval_loss"] = float(np.mean([losses[val_groups == g].mean() for g in np.unique(val_groups)]))
            if row["eval_loss"] < best[0]:
                best = (row["eval_loss"], {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
            elif epoch - best[2] >= TRAINING["patience"]:
                history.append(row)
                break
        history.append(row)
    if select_best:
        model.load_state_dict(best[1])
    return model.eval(), scaler, history


@torch.no_grad()
def predict_proba_heads(models, scaler, X, device):
    x = torch.from_numpy(scaler.transform(X)).to(device)
    return np.mean([torch.softmax(m(x), dim=1).cpu().numpy() for m in models], axis=0)


def prepare(name):
    """Modelin verisi: tablo, görünümler, etiketler, izinli sınıflar."""
    meta, X, A = load_corpora(MODELS[name]["corpora"])
    return meta, model_views(name, meta, X, A), encode_labels(meta["emotion"]), allowed_mask(meta)
