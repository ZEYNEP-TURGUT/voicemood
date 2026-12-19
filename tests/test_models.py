"""Model testleri. Çalıştırmak için: pytest tests/test_models.py -v"""

import torch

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
