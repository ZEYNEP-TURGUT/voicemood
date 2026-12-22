"""Model testleri. Çalıştırmak için: pytest tests/test_models.py -v"""

import pytest
import torch

from voicemood.augment import spec_augment
from voicemood.models.bilstm import BiLSTM
from voicemood.models.cnn import CNN2D
from voicemood.models.cnn_lstm import CNNLSTM
from voicemood.models.co_lstm import CoLSTM


def test_co_lstm_cikti_boyutu():
    model = CoLSTM()
    x = torch.randn(4, 40)                   # 4 örnekten oluşan sahte bir batch
    assert model(x).shape == (4, 8)          # her örnek için 8 sınıf skoru


def test_co_lstm_katmanlari():
    model = CoLSTM()
    convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv1d)]
    assert [c.out_channels for c in convs] == [128, 256, 256, 512]
    assert all(c.kernel_size == (3,) for c in convs)
    lstms = [m for m in model.modules() if isinstance(m, torch.nn.LSTM)]
    assert [l.hidden_size for l in lstms] == [256, 256]


def test_co_lstm_ogrenebilir():
    """Gradyanlar modelin tüm ağırlıklarına ulaşıyor mu? (Geri yayılım kopuk değil mi?)"""
    model = CoLSTM()
    loss = torch.nn.functional.cross_entropy(model(torch.randn(4, 40)), torch.tensor([0, 1, 2, 3]))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("Model", [CNN2D, BiLSTM, CNNLSTM])
def test_spektrogram_modelleri_cikti_boyutu(Model):
    model = Model()
    x = torch.randn(4, 64, 301)              # 4 adet log-mel spektrogram
    assert model(x).shape == (4, 8)


def test_spec_augment_boyutu_korur_ve_maskeler():
    torch.manual_seed(0)
    x = torch.ones(8, 64, 301)
    out = spec_augment(x)
    assert out.shape == x.shape
    assert (out == 0).any()                  # bir kısmı maskelendi
    assert (out == 1).float().mean() > 0.5   # çoğu olduğu gibi kaldı
    assert (x == 1).all()                    # orijinal veri değişmedi


def test_pretrained_head_cikti_boyutu():
    from voicemood.models.pretrained_head import PretrainedHead
    assert PretrainedHead()(torch.randn(4, 13, 768)).shape == (4, 8)
    assert PretrainedHead(n_layers=25, dim=2048)(torch.randn(4, 25, 2048)).shape == (4, 8)


def test_notr_kalibrasyon_kendini_haric_tutar():
    import numpy as np
    from voicemood.experiment import neutral_calibrate
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 3, 4))
    speakers = np.array([1] * 5 + [2] * 5)
    neutral = np.array([1, 1, 1, 0, 0, 0, 1, 1, 0, 0], dtype=bool)
    Y = neutral_calibrate(X, speakers, neutral)
    assert np.allclose(Y[3], X[3] - X[:3].mean(axis=0))       # nötr olmayan: tüm nötr kayıtların ortalaması
    assert np.allclose(Y[0], X[0] - X[1:3].mean(axis=0))      # nötr kayıt: kendisi hariç
    assert np.allclose(Y[6], X[6] - X[7])                     # diğer konuşmacı ayrı işlenir


def test_model_dosyasi_kontrolu(tmp_path):
    """CSV'de olup diskte modeli olmayan eğitim 'eksik' sayılmalı (GitHub'dan yeni indirilen repo)."""
    from voicemood.experiment import artifact_exists
    path = tmp_path / "step5_speaker" / "CNN_run0"
    assert not artifact_exists(path)
    path.parent.mkdir(parents=True)
    path.with_suffix(".pt").touch()
    assert not artifact_exists(path)             # yarım kalmış (boş) dosya model sayılmaz
    path.with_suffix(".pt").write_bytes(b"model")
    assert artifact_exists(path)
    svm = tmp_path / "step5_speaker" / "SVM_run0"
    svm.with_suffix(".joblib").write_bytes(b"model")
    assert artifact_exists(svm)


def test_yeniden_egitimde_eski_satirlar_silinir():
    from voicemood.experiment import drop_run
    rows = {"metrics": [{"model": "CNN", "run": 0}, {"model": "CNN", "run": 1}, {"model": "SVM", "run": 0}],
            "history": [{"model": "CNN", "run": 0, "epoch": 1}, {"model": "SVM", "run": 0, "epoch": 1}]}
    kalan = drop_run(rows, "CNN", 0)
    assert kalan["metrics"] == [{"model": "CNN", "run": 1}, {"model": "SVM", "run": 0}]
    assert kalan["history"] == [{"model": "SVM", "run": 0, "epoch": 1}]
