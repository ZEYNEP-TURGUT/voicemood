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
      → her katmanın zaman boyunca ortalaması ve standart sapması
      → mean [13 katman, 768], std [13 katman, 768]    kayıt başına

İki model kullanıyoruz:
    wavlm        microsoft/wavlm-base-plus   12 katman, 768 boyut,  ~95 M parametre
    wavlm_large  microsoft/wavlm-large       24 katman, 1024 boyut, ~316 M parametre

Neden standart sapma? Ortalama, kaydın "genel" sesini özetler; ama duygunun bir kısmı
sesin zaman içinde ne kadar değiştiğindedir (öfkede ani vurgular, üzüntüde tekdüze ton).
Standart sapma bu değişkenliği taşır.
"""

import numpy as np
import torch

from voicemood.features import load_audio, trim_silence

PRETRAINED_MODELS = {
    "wavlm": "microsoft/wavlm-base-plus",
    "wavlm_large": "microsoft/wavlm-large",
}
WAVLM_NAME = PRETRAINED_MODELS["wavlm"]


def load_wavlm(device, name=WAVLM_NAME):
    """WavLM'i yükler (ilk çalıştırmada Hugging Face'ten indirilir ve önbelleğe alınır:
    base ~380 MB, large ~1.2 GB)."""
    from transformers import WavLMModel   # yalnızca gerektiğinde içe aktar (ağır kütüphane)
    try:                                   # önce önbellekten: internet olmadan da çalışsın (ör. sunumda)
        model = WavLMModel.from_pretrained(name, local_files_only=True)
    except OSError:                        # önbellekte yoksa indir
        model = WavLMModel.from_pretrained(name)
    return model.eval().to(device)


@torch.no_grad()
def wavlm_embedding(model, y, device):
    """Bir ses dizisini (mean, std) temsillerine çevirir: her biri [katman, boyut].

    Sabit uzunluğa getirme (fix_length) burada yapılmaz: Transformer her uzunlukta sesi
    işleyebilir; ayrıca eklenen sessizlik ortalamayı sulandırırdı.
    """
    x = torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(0).to(device)
    hidden_states = torch.cat(model(x, output_hidden_states=True).hidden_states)   # [katman, T, boyut]
    return hidden_states.mean(dim=1).cpu().numpy(), hidden_states.std(dim=1).cpu().numpy()


def wavlm_embedding_from_file(model, path, device):
    return wavlm_embedding(model, trim_silence(load_audio(path)), device)
