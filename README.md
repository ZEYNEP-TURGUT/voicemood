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

## Yol haritası

- [x] Proje kurulumu
- [ ] Veri setinin indirilmesi ve incelenmesi
- [ ] Öznitelik çıkarma (MFCC, log-mel spektrogram)
- [ ] Referans makalenin yeniden üretilmesi (Co-LSTM)
- [ ] CNN, LSTM, CNN-LSTM karşılaştırması
- [ ] Konuşmacıdan bağımsız test
- [ ] Gürültü dayanıklılığı deneyleri
- [ ] Hata analizi
- [ ] (Gelecek) Ses yükleme, konuşmacı ayrıştırma ve web arayüzü
