"""Önceden eğitilmiş ses modeli (WavLM) ile öznitelik çıkarma — transfer öğrenme (Adım 5d).

Fikir: Kendi modellerimiz yalnızca 18 oyuncunun ~1000 kaydından öğreniyor. Bu kadar az
konuşmacıyla model, duygunun yanında oyuncuların seslerini de ezberliyor ve yeni bir
insanda başarısı düşüyor (Adım 5: %82 → %61).

WavLM (Chen vd., 2022, Microsoft) 94.000 saatlik konuşma kaydıyla, etiket kullanmadan
(kendi kendine öğrenme / self-supervised) eğitilmiş bir Transformer modelidir. Binlerce
farklı insanın sesini dinlediği için konuşmanın genel yapısını (ses tonu, vurgu, tını)
tek tek kişilerden bağımsız olarak temsil etmeyi öğrenmiştir.

Biz WavLM'i değiştirmiyoruz (dondurulmuş / frozen). Her kaydı modelden BİR KEZ geçirip
iç katmanlarının çıktılarını saklıyoruz. Duygu sınıflandırıcısı bu temsillerin üzerine
eğitiliyor (models/pretrained_head.py). Böylece 94 milyon parametreli modeli eğitmemize
gerek kalmıyor; küçük sınıflandırıcı saniyeler içinde eğitiliyor.

    ses (16 kHz, sessizliği kırpılmış)
      → WavLM: 12 Transformer katmanı (+ giriş katmanı = 13 temsil)
          her katman: [zaman (~50 çerçeve/sn), 768]
      → her katmanın zaman boyunca ortalaması
      → [13 katman, 768]    kayıt başına
"""

import numpy as np
import torch

from voicemood.features import load_audio, trim_silence

WAVLM_NAME = "microsoft/wavlm-base-plus"


def load_wavlm(device):
    """WavLM'i yükler (ilk çalıştırmada Hugging Face'ten ~380 MB indirilir ve önbelleğe alınır)."""
    from transformers import WavLMModel   # yalnızca gerektiğinde içe aktar (ağır kütüphane)
    return WavLMModel.from_pretrained(WAVLM_NAME).eval().to(device)


@torch.no_grad()
def wavlm_embedding(model, y, device):
    """Bir ses dizisini [13, 768] boyutlu temsile çevirir (her katmanın zaman ortalaması).

    Sabit uzunluğa getirme (fix_length) burada yapılmaz: Transformer her uzunlukta sesi
    işleyebilir; ayrıca eklenen sessizlik ortalamayı sulandırırdı.
    """
    x = torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(0).to(device)
    hidden_states = model(x, output_hidden_states=True).hidden_states     # 13 × [1, T, 768]
    return torch.stack([h.mean(dim=1)[0] for h in hidden_states]).cpu().numpy()


def wavlm_embedding_from_file(model, path, device):
    return wavlm_embedding(model, trim_silence(load_audio(path)), device)
