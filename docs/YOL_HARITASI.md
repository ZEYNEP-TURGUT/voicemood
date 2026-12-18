# VoiceMood — Yol Haritası

Teslim: **25 Aralık 2026, 12.00** (rapor + kod, `ÖğrNo.zip`) · Sunum: en fazla 10 dakika

Her adım aynı döngüyle ilerler:

1. **Anlat** — Claude adımın amacını ve arkasındaki teoriyi anlatır.
2. **Yaz** — Kodun bir kısmını Claude yazar ve açıklar, bir kısmını sen yazarsın (aşağıda 🧑‍💻 ile işaretli).
3. **Çalıştır** — Çıktıları ve grafikleri birlikte yorumlarız.
4. **Commit + push** — Her adım GitHub'da ayrı bir commit olur.
5. **Kendini test et** — Adımın sonundaki soruları kendi cümlelerinle cevaplayabiliyorsan o adımı öğrenmişsin demektir. Cevaplar rapor ve sunum için de hazır not olur.

Simgeler: 🤖 Claude yapar · 🧑‍💻 sen yaparsın · 🔥 PyTorch'ta öğreneceğin konu

---

## Adım 0 — Kurulum *(16 Ara)*

- 🤖 Python 3.12, sanal ortam (`.venv`), klasör yapısı, `config.py`, `.gitignore`, README
- 🧑‍💻 GitHub'da repoyu oluşturmak, clone, VS Code'da interpreter seçmek ✅
- 🧑‍💻 **İlk commit'i sen at:** `git add`, `git commit`, `git push`
- 🔥 `torch.device`: CPU, CUDA ve MPS (Apple GPU) farkı. Bir tensörü GPU'ya taşımak (`.to(device)`)

**Kendini test et:** Sanal ortam neden gerekli? `.gitignore`'a neden veri setini ekledik? `git add` ile `git commit` arasındaki fark ne?

---

## Adım 1 — Veri setini tanımak *(17 Ara)*

- 🤖 RAVDESS'i Zenodo'dan indiren betik (`scripts/download_data.py`)
- 🧑‍💻 **Dosya adını çözümleyen fonksiyonu sen yaz:** `03-01-05-02-01-01-12.wav` → `{duygu: angry, yoğunluk: strong, oyuncu: 12, cinsiyet: female}`. Ben iskeletini ve testini veririm, sen doldurursun.
- 🤖🧑‍💻 Defter (`notebooks/01_veri_kesfi.ipynb`): sınıf dağılımı, kayıt süreleri, bir kızgın ve bir üzgün kaydın dalga formunu yan yana çizmek, kayıtları dinlemek
- Çıktı: `data/processed/metadata.csv` (her dosya için bir satır)

**Kendini test et:** Örnekleme hızı (48 kHz) ne demek? Nötr sınıfında neden yarı sayıda örnek var? Veri setinde kaç konuşmacı var ve bu neden önemli?

---

## Adım 2 — Sesi sayılara çevirmek: öznitelikler *(17 Ara)*

- 🤖 `src/voicemood/features.py`: yeniden örnekleme (16 kHz), sessizlik kırpma, sabit uzunluğa getirme (3 sn)
- 🤖 Log-mel spektrogram ve MFCC çıkarımı
- 🧑‍💻 **Parametreleri sen değiştir:** `n_mels`, `hop_length` değerlerini değiştirip spektrogramın nasıl değiştiğini gözlemle ve kısa bir not yaz
- 🧑‍💻 Defterde aynı cümlenin farklı duygularla söylenmiş hâllerinin spektrogramlarını karşılaştır
- 🔥 NumPy dizisinden tensöre geçiş (`torch.from_numpy`), tensör boyutları (`shape`) ve `[batch, kanal, frekans, zaman]` düzeni

**Kendini test et:** Fourier dönüşümü sese ne yapar? Mel ölçeği neden insan kulağına uygun? MFCC ile mel-spektrogram arasındaki fark ne? Makale MFCC'nin zamana göre ortalamasını aldığında hangi bilgi kayboldu?

---

## Adım 3 — PyTorch temelleri ve makaleyi yeniden üretmek *(18 Ara)*

Bu adım PyTorch'u gerçekten öğrendiğin adım. Yavaş ilerleyeceğiz.

- 🔥 **`Dataset` ve `DataLoader`:** Veriyi modele parti parti (batch) vermek
- 🔥 **`nn.Module`:** Bir modeli sınıf olarak tanımlamak. `__init__` katmanları kurar, `forward` verinin akışını tanımlar
- 🔥 **Katmanlar:** `nn.Conv1d`, `nn.BatchNorm1d`, `nn.LSTM`, `nn.Linear`, `nn.Dropout`
- 🔥 **Eğitim döngüsü:** ileri geçiş → kayıp (`CrossEntropyLoss`) → `loss.backward()` → `optimizer.step()` → `optimizer.zero_grad()`
- 🔥 `model.train()` ile `model.eval()` arasındaki fark, `torch.no_grad()`, modeli kaydetmek ve yüklemek (`state_dict`)
- 🤖 `src/voicemood/train.py`: genel eğitim döngüsü (ilk sürümünü birlikte satır satır yazacağız)
- 🧑‍💻 **Co-LSTM modelini sen yaz:** Makaledeki mimari tablosu ve benim verdiğim iskelet üzerinden (Conv1d 128-256-256-512 → 2×LSTM 256 → Dense 8)
- 🤖 Makalenin kurulumu: RAVDESS + TESS, zamana göre ortalama MFCC-40, rastgele %80/20 bölme. Karşılaştırma için SVM ve RF (scikit-learn)
- Çıktı: Makalenin Tablo 2'si ile karşılaştırma tablosu (bizim sonuç ve makaledeki %86.77)

**Kendini test et:** `backward()` ne hesaplar? Neden her adımda `zero_grad()` çağırıyoruz? Batch normalization ne işe yarar? Bizim sonucumuz makaleden farklıysa nedeni ne olabilir?

---

## Adım 4 — Üç mimari: CNN, LSTM, CNN-LSTM *(19–20 Ara)*

- 🤖 Girdi artık log-mel spektrogramın tamamı (zaman bilgisi korunuyor)
- 🤖 **2D CNN** (`nn.Conv2d`, `nn.MaxPool2d`): Spektrogramı bir resim gibi işler
- 🧑‍💻 **BiLSTM modelini sen yaz:** Spektrogramın her zaman adımını LSTM'e veren model
- 🤖🧑‍💻 **CNN-LSTM:** CNN yerel desenleri çıkarır, LSTM zaman içindeki değişimi modeller. Tensör boyutlarını birlikte takip edeceğiz.
- 🔥 `permute` ve `reshape` ile boyut dönüşümleri, `nn.Sequential`, parametre sayısını hesaplamak
- 🔥 Erken durdurma (early stopping), öğrenme hızı zamanlayıcısı (scheduler), doğrulama (validation) kümesi
- 🧑‍💻 Eğitim ve doğrulama kayıp eğrilerini yorumla: aşırı öğrenme (overfitting) nerede başlıyor?

**Kendini test et:** CNN ile LSTM bir sese farklı açılardan nasıl bakar? Aşırı öğrenmeyi grafikte nasıl anlarsın? Dropout neden yalnızca eğitim sırasında çalışır?

---

## Adım 5 — Görülmemiş konuşmacılar *(20 Ara)*

- 🤖 Konuşmacıdan bağımsız bölme: 6 katlı çapraz doğrulama, her katta 4 oyuncu (2 kadın + 2 erkek) test için ayrılır
- 🧑‍💻 **Bölme fonksiyonunu sen yaz** ve bir testle hiçbir oyuncunun hem eğitimde hem testte bulunmadığını kontrol et
- Deney: Aynı üç model iki protokolde çalıştırılır (rastgele bölme ve konuşmacıdan bağımsız bölme). Aradaki fark projenin ana bulgularından biri.
- 🔥 Tekrarlanabilirlik: `torch.manual_seed`, birden fazla tohumla ortalama ± standart sapma

**Kendini test et:** Veri sızıntısı (data leakage) nedir? Makaledeki %86.77 neden fazla iyimser olabilir? Gerçek bir uygulamada hangi test protokolü daha anlamlıdır?

---

## Adım 6 — Gürültüye dayanıklılık *(21 Ara)*

- 🤖 `src/voicemood/noise.py`: Belirli bir SNR'de (20, 10, 5, 0 dB) beyaz ve pembe gürültü ekleme
- 🧑‍💻 **SNR formülünü sen uygula** (sinyal gücü / gürültü gücü → dB) ve gürültülü bir kaydı dinleyip karşılaştır
- Deney 1: Temiz veriyle eğitilmiş modelleri gürültülü test verisinde dene
- Deney 2: Eğitime gürültü ekleyerek (augmentation) yeniden eğit ve farkı ölç
- Çıktı: SNR'ye göre doğruluk grafiği (3 model, 2 eğitim yöntemi)

**Kendini test et:** 0 dB SNR ne anlama gelir? Veri artırma (augmentation) dayanıklılığı neden artırır? Hangi mimari gürültüye daha dayanıklı çıktı ve neden olabilir?

---

## Adım 7 — Hata analizi ve sonuçlar *(22 Ara)*

- 🤖 Karmaşıklık matrisleri, sınıf bazında precision/recall/F1, UAR
- 🧑‍💻 **Grafikleri sen yorumla:** Hangi duygular karışıyor (sakin ve nötr mü?), kadın ve erkek konuşmacılarda fark var mı, güçlü yoğunluktaki kayıtlar daha mı kolay tanınıyor?
- 🤖 Rapor için tüm tabloların ve şekillerin `results/` altına üretilmesi
- İnsan referansı ile karşılaştırma (RAVDESS makalesi, yalnızca ses: yaklaşık %62–63)

**Kendini test et:** Accuracy neden tek başına yeterli değil? UAR nedir? Modelin en çok zorlandığı duygu hangisi ve neden?

---

## Adım 8 — Rapor ve sunum *(23–24 Ara)*

- 🧑‍💻 Hocanın IEEE Word şablonunu gönder
- 🤖🧑‍💻 Bölümler: Giriş, Metot, Veri Seti, Deneysel Sonuçlar, Tartışma. "Kendini test et" cevapların bu bölümlerin taslağı olacak.
- 🤖🧑‍💻 10 dakikalık sunum: problem → yöntem → veri → sonuçlar → sonuç
- 🧑‍💻 Zip: `ÖğrNo.zip` (rapor + kod; veri seti hariç, indirme betiği dahil)
- 🧑‍💻 **Prova:** Sunumu bir kez sesli ve süre tutarak anlat

**Teslim: 25 Ara 12.00**

---

## Sonrası — VoiceMood ürünü *(teslimden sonra)*

- Ses dosyası yükleme ve canlı analiz
- Konuşmacı ayrıştırma (speaker diarization): Karşılıklı konuşmada "kim, ne zaman konuştu?"
- Her konuşmacı için zaman içinde duygu grafiği
- Web arayüzü (FastAPI ile arka uç ve basit bir ön yüz)
