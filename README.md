# VoiceMood

Hear the emotion behind the voice: deep learning speech emotion recognition with CNN, LSTM & CNN-LSTM, built to handle unseen speakers and noisy audio. PyTorch · RAVDESS

> Yapay Sinir Ağları dersi proje ödevi — *Derin Öğrenme Tabanlı İnsan Sesinden Duygu Tanıma*

## Amaç

RAVDESS veri setindeki konuşma kayıtlarından 8 duyguyu (nötr, sakin, mutlu, üzgün, kızgın, korkmuş, iğrenmiş, şaşırmış) tanıyan CNN, LSTM ve CNN-LSTM modellerini karşılaştırmak. Modeller yalnızca doğrulukla değil, şu açılardan da değerlendirilir:

- **Görülmemiş konuşmacılar:** Eğitimde hiç duyulmamış kişilerin seslerinde başarı (konuşmacıdan bağımsız test)
- **Gürültü dayanıklılığı:** Farklı SNR seviyelerinde performans
- **Hata analizi:** Hangi duyguların birbiriyle karıştırıldığı

Referans makale: Öztürk, Ö. F., & Pashaei, E. (2021). *Convolutional LSTM Model for Speech Emotion Recognition.* [doi:10.24012/dumf.1001914](https://doi.org/10.24012/dumf.1001914)

## Proje yapısı

```
voicemood/
├── src/voicemood/   # Paket kodu (veri, öznitelik, modeller, eğitim)
├── scripts/         # Çalıştırılabilir komutlar (veri indirme, eğitim, değerlendirme)
├── notebooks/       # Keşif ve görselleştirme defterleri
├── data/            # Veri seti (GitHub'a yüklenmez)
├── models/          # Eğitilmiş ağırlıklar (GitHub'a yüklenmez)
└── results/         # Grafikler ve metrikler
```

## Kurulum

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Kullanım

```bash
# Veri setleri (RAVDESS konuşma, RAVDESS şarkı, TESS) — lisans gereği repoda yok, indirilir
python scripts/download_data.py

# Adım 1–2: RAVDESS konuşma tablosu ve öznitelikleri
python scripts/make_metadata.py
python scripts/extract_features.py

# Adım 3: Referans makalenin yeniden üretimi (Deney 0)
python scripts/extract_paper_features.py
python scripts/run_paper_baselines.py     # DT, MLP, KNN, RF, SVM
python scripts/train_co_lstm.py           # Co-LSTM (PyTorch)

# Adım 4: CNN, BiLSTM, CNN-LSTM (log-mel) ve makalenin yöntemi, RAVDESS konuşma, rastgele bölme
python scripts/run_experiment.py --protocol random

# Adım 5–6: Görülmemiş konuşmacılar ve gürültü dayanıklılığı
python scripts/extract_noisy_features.py
python scripts/run_experiment.py --protocol speaker --models CNN BiLSTM CNN-LSTM Co-LSTM SVM

# Adım 5d: Görülmemiş konuşmacıda iyileştirme (WavLM, konuşmacı normalizasyonu, topluluk)
python scripts/extract_pretrained_features.py                       # WavLM Base+
python scripts/extract_pretrained_features.py --model wavlm_large   # WavLM Large
python scripts/run_experiment.py --protocol speaker --models WavLM WavLM+KN CNN-LSTM+KN \
    WavLM+NK WavLM-MS WavLM-MS+NK WavLM-MS+KN \
    WavLM-L WavLM-L+NK WavLM-L+KN WavLM-L-MS WavLM-L-MS+NK WavLM-L-MS+KN
python scripts/run_ensemble.py
python scripts/tune_head.py                                         # ayar seçimi (doğrulama kümesinde)
python scripts/run_experiment.py --protocol speaker --models WavLM+NK-A WavLM+NK-A5 WavLM+KN-A5

python scripts/run_experiment.py --protocol speaker --models WavLM+NK-SVM WavLM+NK-GBM   # klasik modeller

# Adım 6: Gürültü dayanıklılığı
python scripts/extract_noisy_features.py
python scripts/extract_noisy_pretrained.py
python scripts/run_experiment.py --protocol speaker --models CNN-LSTM+GA WavLM+NK-A5+GA
python scripts/run_noise_test.py

# Testler
pytest
```

## Yol haritası

- [x] Proje kurulumu
- [x] Veri setinin indirilmesi ve incelenmesi
- [x] Öznitelik çıkarma (MFCC, log-mel spektrogram)
- [x] Referans makalenin yeniden üretilmesi (Co-LSTM)
- [x] CNN, LSTM, CNN-LSTM karşılaştırması
- [x] Konuşmacıdan bağımsız test
- [x] Gürültü dayanıklılığı deneyleri
- [x] Hata analizi
- [ ] (Gelecek) Ses yükleme, konuşmacı ayrıştırma ve web arayüzü
