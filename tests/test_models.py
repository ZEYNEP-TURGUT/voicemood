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
