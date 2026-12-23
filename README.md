# VoiceMood

Hear the emotion behind the voice: speech emotion recognition that generalizes to unseen speakers, new recording conditions and noisy audio. PyTorch · WavLM · RAVDESS · CREMA-D · TESS

> Yapay Sinir Ağları dersi proje ödevi — *Derin Öğrenme Tabanlı İnsan Sesinden Duygu Tanıma*

## Amaç

İnsan sesinden 8 duyguyu (nötr, sakin, mutlu, üzgün, kızgın, korkmuş, iğrenmiş, şaşırmış) tanıyan bir sistem
geliştirmek. Önce referans makalenin Co-LSTM yöntemi yeniden üretildi, ardından sistem eğitimde hiç duymadığı
insanlarda çalışacak şekilde geliştirildi:

- **Makale tekrarı:** Makalenin protokolünde %84,87 doğruluk (makalede %86,77)
- **Konuşmacı sızıntısı:** Rastgele bölme aynı kişiyi hem eğitime hem teste koyar; görülmemiş oyuncularda Co-LSTM %35,90'a düşer
- **Son model (WavLM2-RC+NK):** Dondurulmuş WavLM temsilleri, nötr kalibrasyon, CREMA-D ile çok kaynaklı eğitim ve ortam artırması
  - Görülmemiş RAVDESS oyuncularında **%79,24** (UAR %80,34); makalenin rastgele bölmesinde %90,90
  - Eğitimde kullanılmayan TESS'te nötr kalibrasyonla %73,76
  - 0 dB beyaz gürültüde %60,3
- **Güvenilirlik:** Sıcaklık ölçekleme ile güven kalibrasyonu, "emin değilim" eşiği, aşırı öğrenme ve dağılım dışı kayıt analizi
- **Arayüz:** Mikrofon veya dosya ile çalışan Streamlit uygulaması

Referans makale: Öztürk, Ö. F., & Pashaei, E. (2021). *Konuşmalardaki duygunun evrişimsel LSTM modeli ile tespiti.* DÜMF Mühendislik Dergisi, 12(4), 581–589. [doi:10.24012/dumf.1001914](https://doi.org/10.24012/dumf.1001914)

## Proje yapısı

```
voicemood/
├── src/voicemood/   # Paket: veri, öznitelik, modeller (models/), eğitim, deney, çıkarım, kalibrasyon
├── scripts/         # Çalıştırılabilir adımlar (veri indirme, öznitelik, eğitim, değerlendirme)
├── app/             # Streamlit arayüzü
├── notebooks/       # Sonuçların incelenmesi ve rapor grafikleri (01–08)
├── tests/           # Birim testleri (pytest)
├── data/            # Veri setleri (GitHub'a yüklenmez, scripts/download_data.py ile indirilir)
├── models/          # Eğitilmiş ağırlıklar (GitHub'a yüklenmez, scripts/ ile yeniden üretilir;
│                    #   teslim arşivinde arayüzün son modeli models/final_v2_RC/ hazır gelir)
└── results/         # Metrikler (metrics/*.csv) ve grafikler (figures/*.png)
```

## Kurulum

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt       # veya birebir aynı sürümler: requirements-lock.txt
pip install -e .
```

## Hızlı başlangıç

`models/final_v2_RC/` klasörü varsa (teslim arşivinde hazır gelir) kurulumdan sonra arayüz eğitim yapmadan çalışır:

```bash
streamlit run app/streamlit_app.py      # tarayıcıda http://localhost:8501
```

Mikrofonla kayıt ve dosya yükleme doğrudan çalışır. WavLM modeli ilk çalıştırmada internetten bir kez indirilir.
Arayüzdeki hazır RAVDESS ve TESS örnekleri için veri setleri (`scripts/download_data.py`) ve çapraz doğrulama
modelleri gerekir.

## Kullanım

**Sonuçları incelemek için eğitim gerekmez.** Bütün deney sonuçları `results/metrics/*.csv`, grafikler
`results/figures/*.png` içindedir; `notebooks/` bunları okur ve rapordaki tablo ve grafikleri üretir.

**Sıfırdan yeniden üretmek için** aşağıdaki komutlar yazıldıkları sırayla çalıştırılmalıdır (her adım bir
öncekinin ürettiği öznitelik veya model dosyalarını kullanır). Dikkat edilecek noktalar:

- `run_experiment.py` her zaman `--models` ile, aşağıda yazılan model listesiyle çalıştırılmalıdır. Liste
  verilmezse betik tanımlı bütün modelleri (çalışmada kullanılmayanlar dahil) eğitmeye çalışır.
- Betikler kaldığı yerden devam eder: CSV'de sonucu olan eğitimler atlanır. Repodan yeni indirildiğinde
  CSV'ler vardır ama model ağırlıkları yoktur; bu durumda modeli sonraki adımlarda kullanılan
  eğitimler (konuşmacıdan bağımsız protokol ve Adım 9) otomatik olarak yeniden yapılır.
- Yeniden eğitim CSV'lerdeki sonuçların üzerine yazar. Repodaki orijinal sonuçlara `git checkout -- results/`
  ile dönülebilir. `run_experiment.py` tamamen baştan başlamak için `--fresh` seçeneğini alır;
  `run_multicorpus.py`'de bu seçenek yoktur, baştan başlamak için `results/metrics/step9_multicorpus_*.csv`
  dosyaları silinir.
- WavLM modelleri (Adım 5d ve sonrası) `extract_pretrained_features.py` çalıştırılmadan eğitilemez.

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
python scripts/run_experiment.py --protocol random --models CNN BiLSTM CNN-LSTM Co-LSTM SVM

# Adım 5: Görülmemiş konuşmacılar (6 tur, test oyuncuları eğitimde hiç görülmez)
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

# Adım 8a: Arayüz için son modeller (24 oyuncunun hepsiyle)
python scripts/run_experiment.py --protocol speaker --models WavLM-A5+GA    # kalibrasyonsuz yedek model
python scripts/eval_calibration_size.py                                    # kaç kalibrasyon kaydı gerekir?
python scripts/train_final.py                                              # → models/final/

# Adım 8b: Farklı veri setinde test ve arayüz
python scripts/eval_tess.py                                                # TESS (modelin hiç duymadığı veri seti)

# Adım 9 (ek deney): Farklı ortamlara genelleme
python scripts/eval_tess.py --diagnose                                     # "sakin" maskesi × ses seviyesi normalizasyonu
python scripts/download_data.py cremad                                     # CREMA-D (~600 MB, ek eğitim verisi)
python scripts/extract_multicorpus_features.py                             # normalizasyon + yankı/EQ/gürültü/MP3 artırması
python scripts/run_multicorpus.py                                          # 6 tur + son modeller + TESS karşılaştırması
python scripts/run_noise_test_v2.py                                        # son modellerin gürültü testi (Adım 6 ile aynı)
python scripts/fit_temperature.py                                          # Adım 10: güven kalibrasyonu (sıcaklık T)
python scripts/analyze_confidence.py                                       # Adım 10b: aşırı öğrenme ve aşırı güven analizi
python scripts/measure_speed.py                                            # arayüzdeki son modelin kayıt başına analiz süresi
python scripts/run_random_final.py                                         # son model, makalenin rastgele bölmesinde (Adım 4 ile kıyas)

# Arayüz
streamlit run app/streamlit_app.py                                         # tarayıcıda http://localhost:8501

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
- [x] Streamlit arayüzü (mikrofon, dosya yükleme, örnek sesler, kalibrasyon, gürültü denemesi)
- [x] Farklı veri setinde test (TESS) ve ek eğitim verisi (CREMA-D)
- [x] Güven kalibrasyonu, aşırı öğrenme ve aşırı güven analizi
