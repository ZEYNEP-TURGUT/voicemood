"""Model eğitimi ve değerlendirmesi. Tüm modeller (Co-LSTM, CNN, LSTM, CNN-LSTM) bunu kullanır.

Bir sinir ağını eğitmek her mini-batch için aynı 5 adımın tekrarıdır:

    1. outputs = model(x)            ileri yayılım (forward): tahmin üret
    2. loss = criterion(outputs, y)  kayıp: tahmin doğru cevaptan ne kadar uzak?
    3. optimizer.zero_grad()         önceki batch'ten kalan gradyanları sil
    4. loss.backward()               geri yayılım: her ağırlığın kayba etkisini (gradyan) hesapla
    5. optimizer.step()              ağırlıkları gradyanın tersi yönünde biraz değiştir
"""

import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, recall_score
from torch import nn

from voicemood.config import SEED


def set_seed(seed=SEED):
    """Rastgeleliğin tüm kaynaklarını sabitle: aynı tohumla aynı sonuç elde edilsin."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, criterion, optimizer, device, augment=None):
    """Eğitim verisinin tamamından bir kez geçer. Ortalama kaybı ve doğruluğu döndürür."""
    model.train()  # Dropout ve BatchNorm'u "eğitim" davranışına al
    total_loss, correct, count = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if augment is not None:
            x = augment(x)  # her epoch'ta aynı kaydın biraz farklı bir hâlini gör

        outputs = model(x)                 # [batch, 8] → her sınıf için bir skor (logit)
        loss = criterion(outputs, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        correct += (outputs.argmax(dim=1) == y).sum().item()
        count += len(y)
    return total_loss / count, correct / count


@torch.no_grad()  # değerlendirmede gradyan gerekmez: daha hızlı, daha az bellek
def predict(model, loader, device):
    """Tüm veri için tahmin edilen sınıfları ve gerçek sınıfları döndürür."""
    model.eval()  # Dropout'u kapat, BatchNorm eğitimde öğrendiği istatistikleri kullansın
    preds, targets = [], []
    for x, y in loader:
        outputs = model(x.to(device))
        preds.append(outputs.argmax(dim=1).cpu())
        targets.append(y)
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()


@torch.no_grad()
def predict_proba(model, loader, device):
    """Her örnek için 8 duygunun olasılıklarını döndürür: [N, 8], her satırın toplamı 1.

    Model "skor" (logit) üretir; softmax bu skorları olasılığa çevirir. Arayüzde
    "kızgın %62, korkmuş %20, ..." göstermek ve topluluk modelinde birden fazla modelin
    olasılıklarının ortalamasını almak için kullanılır.
    """
    model.eval()
    return torch.cat([torch.softmax(model(x.to(device)), dim=1).cpu() for x, _ in loader]).numpy()


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total_loss, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        total_loss += criterion(model(x), y).item() * len(y)
        count += len(y)
    return total_loss / count


def compute_metrics(y_true, y_pred):
    """Makaledeki metrikler (ağırlıklı ortalama) ve sınıf dengesizliğine duyarlı UAR.

    weighted: Her sınıfın skoru örnek sayısıyla ağırlıklandırılır (makale bunu raporluyor;
              ağırlıklı recall doğruluğa eşittir, Tablo 2'de de öyle).
    UAR (Unweighted Average Recall): Sınıfların recall değerlerinin düz ortalaması.
              Az örnekli sınıflar (nötr) da eşit söz hakkına sahip olur.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "uar": recall_score(y_true, y_pred, average="macro"),
    }


def fit(model, train_loader, eval_loader, optimizer, epochs, device, log_every=5,
        select_best=False, patience=None, augment=None, scheduler=None):
    """Modeli eğitir ve her epoch'un kayıp/doğruluk değerlerini geçmiş olarak döndürür.

    eval_loader:
        select_best=False (makale, Adım 3): Burada test kümesi verilir ve kaybı yalnızca
            grafik için kaydedilir. Model 50. epoch'taki hâliyle kullanılır. En iyi
            epoch'u test sonucuna bakarak seçmek, testten bilgi sızdırmak olurdu.
        select_best=True (bizim modellerimiz, Adım 4+): Burada eğitimden ayrılmış bir
            DOĞRULAMA kümesi verilir. Doğrulama kaybının en düşük olduğu epoch'taki
            ağırlıklar saklanır ve eğitim sonunda modele geri yüklenir (erken durdurma).
            Test kümesine eğitim boyunca hiç bakılmaz.
    patience: Doğrulama kaybı bu kadar epoch boyunca iyileşmezse eğitim durur.
    augment: Eğitim batch'lerine uygulanacak veri artırma fonksiyonu (ör. SpecAugment).
    scheduler: Öğrenme oranını her epoch sonunda güncelleyen zamanlayıcı (ör. cosine).
    """
    criterion = nn.CrossEntropyLoss()  # = softmax + sparse categorical cross-entropy
    model.to(device)
    history = []
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, augment)
        eval_loss = evaluate_loss(model, eval_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "eval_loss": eval_loss})
        if log_every and (epoch % log_every == 0 or epoch == 1):
            print(f"  epoch {epoch:3d} | eğitim kaybı {train_loss:.4f} | eğitim doğruluğu {train_acc:.4f} "
                  f"| {'doğrulama' if select_best else 'test'} kaybı {eval_loss:.4f}")

        if select_best and eval_loss < best_loss:
            best_loss, best_epoch = eval_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if select_best and patience and epoch - best_epoch >= patience:
            break

    if select_best:
        model.load_state_dict(best_state)
        if log_every:
            print(f"  en iyi epoch: {best_epoch} (doğrulama kaybı {best_loss:.4f})")
    return history
