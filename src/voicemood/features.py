"""Ses sinyalinden öznitelik çıkarma: sesi modelin "görebileceği" sayılara çevirmek.

İşlem hattı (pipeline):

    .wav dosyası
      └─ load_audio      → mono, 16 kHz ses dizisi           (1 boyutlu: [örnek])
          └─ trim_silence → baştaki/sondaki sessizlik atılır
              └─ fix_length → tam 3 saniye (48.000 örnek)
                  ├─ log_mel_spectrogram → [64 mel bandı × 301 zaman çerçevesi]  (Adım 4'teki modeller)
                  ├─ mfcc                → [40 katsayı × 301 zaman çerçevesi]
                  └─ mfcc_mean           → [40]  (zaman ortalaması)

Referans makalenin yöntemi ayrı bir yoldan gider (bkz. paper_mfcc_mean, Adım 3):

    .wav → 22.05 kHz → 30–2700 Hz bant geçiren filtre → 40 MFCC → zaman ortalaması → [40]
"""

import librosa
import numpy as np
import scipy.signal

# --- Varsayılan parametreler (raporda "Metot" bölümüne aynen yazılacak) ---
SAMPLE_RATE = 16_000   # Hz. Konuşmanın önemli bilgisi < 8 kHz'te; Nyquist: 16 kHz yeterli
DURATION = 3.0         # saniye. Kırpılmış kayıtların neredeyse tamamı buna sığıyor
N_FFT = 512            # FFT penceresi: 512 örnek = 32 ms
HOP_LENGTH = 160       # pencereler arası kayma: 160 örnek = 10 ms → saniyede 100 çerçeve
N_MELS = 64            # mel bandı sayısı (frekans ekseninin çözünürlüğü)
N_MFCC = 40            # referans makaledeki değer
TOP_DB = 30            # en yüksek sesten 30 dB daha sessiz kısımlar "sessizlik" sayılır


def load_audio(path, sr=SAMPLE_RATE):
    """Ses dosyasını okur, mono'ya çevirir ve hedef örnekleme hızına dönüştürür.

    librosa.load üç işi birden yapar:
      - mono=True  → stereo dosyaları (RAVDESS'te 5 tane) iki kanalın ortalamasıyla tek kanala indirir
      - sr=16000   → 48 kHz'ten 16 kHz'e yeniden örnekler (resampling)
      - genlikleri -1 ile 1 arasında float32 sayılar olarak döndürür
    """
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def trim_silence(y, top_db=TOP_DB):
    """Kaydın başındaki ve sonundaki sessizliği atar.

    RAVDESS kayıtlarının ilk ~1 saniyesi sessiz. Bu kısım duygu hakkında bilgi taşımaz,
    ama modelin girdisinde yer kaplar. top_db, sesin en yüksek noktasına göre ne kadar
    sessiz kısımların atılacağını belirler.
    """
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return trimmed


TARGET_DBFS = -36.0    # Adım 9: RAVDESS kayıtlarının (sessizliği kırpılmış) RMS seviyesinin ortancası


def normalize_loudness(y, target_dbfs=TARGET_DBFS):
    """Ses yüksekliği normalizasyonu (Adım 9): Kaydın RMS seviyesini target_dbfs'e getirir.

    Neden? WavLM'in temsilleri sesin seviyesinden etkileniyor: Aynı kaydı 20 dB kısınca
    temsillerin korelasyonu 0.87'ye, 40 dB kısınca 0.52'ye düştü. Mikrofon kayıtları RAVDESS'ten
    çok daha yüksek veya alçak olabilir. Her kayıt aynı seviyeye getirilirse bu fark ortadan kalkar.

        RMS = sqrt(mean(y²))         dBFS = 20 · log10(RMS)     (0 dBFS = en yüksek dijital seviye)
        kazanç = 10^((hedef − mevcut) / 20)

    Sessizlik kırpıldıktan SONRA uygulanır: böylece seviye yalnızca konuşmadan hesaplanır.
    """
    rms = float(np.sqrt(np.mean(np.square(y)))) if len(y) else 0.0
    if rms < 1e-8:                          # tamamen sessiz kayıt: dokunma
        return y
    gain = 10 ** ((target_dbfs - 20 * np.log10(rms)) / 20)
    return np.clip(y * gain, -1.0, 1.0).astype(np.float32)


def fix_length(y, sr=SAMPLE_RATE, duration=DURATION):
    """Sesi tam olarak `duration` saniyeye getirir.

    Sinir ağları sabit boyutlu girdi ister, bu yüzden:
      - Kısa kayıtlar: iki yanına eşit miktarda sıfır (sessizlik) eklenir → konuşma ortada kalır
      - Uzun kayıtlar: ortadan kesilir → baş ve sondan eşit miktarda atılır
    """
    target = int(sr * duration)
    if len(y) < target:
        pad = target - len(y)
        return np.pad(y, (pad // 2, pad - pad // 2))
    start = (len(y) - target) // 2
    return y[start:start + target]


def preprocess(path, sr=SAMPLE_RATE, duration=DURATION):
    """Yükle → sessizliği kırp → sabit uzunluğa getir. Tüm özniteliklerin ortak başlangıcı."""
    return fix_length(trim_silence(load_audio(path, sr)), sr, duration)


def log_mel_spectrogram(y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS):
    """Log-mel spektrogram: sesin zaman-frekans "resmi".

    1. STFT: Sinyali 32 ms'lik üst üste binen pencerelere böler, her pencerenin
       Fourier dönüşümünü alır → "bu anda hangi frekanslar ne kadar güçlü?"
    2. Mel filtreleri: Frekans eksenini insan kulağına göre yeniden ölçekler
       (düşük frekanslarda ince, yüksek frekanslarda kaba çözünürlük).
    3. Log (dB): Kulağımız ses şiddetini logaritmik algılar; ayrıca değer aralığını
       daraltarak eğitimi kolaylaştırır.

    Çıktı boyutu: [n_mels, çerçeve sayısı] = [64, 301] (3 sn için)
    """
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def mfcc(y, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS):
    """MFCC (Mel-Frequency Cepstral Coefficients): log-mel spektrogramın sıkıştırılmış hâli.

    Log-mel spektrogramın her sütununa Ayrık Kosinüs Dönüşümü (DCT) uygulanır.
    Sonuç: Sesin "tınısını" (ses yolunun şeklini) özetleyen birkaç katsayı.
    İlk katsayılar genel spektral şekli, sonrakiler daha ince ayrıntıları taşır.

    Çıktı boyutu: [n_mfcc, çerçeve sayısı] = [40, 301]
    """
    return librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    ).astype(np.float32)


def mfcc_mean(y, sr=SAMPLE_RATE, n_mfcc=N_MFCC):
    """Referans makalenin özniteliği: MFCC matrisinin zaman ekseni boyunca ortalaması.

    [40, 301] → [40]. Her kayıt 40 sayıyla özetlenir.
    Hızlı ve küçüktür, ama zaman bilgisi kaybolur: Sesin ne zaman yükselip
    alçaldığını artık bilemeyiz. Bunun etkisini Adım 3 ve 4'te karşılaştıracağız.
    """
    return mfcc(y, sr=sr, n_mfcc=n_mfcc).mean(axis=1)


# ---------------------------------------------------------------------------
# Referans makalenin öznitelik çıkarma yöntemi (Öztürk & Pashaei, 2021)
# ---------------------------------------------------------------------------
# Makale yalnızca şunları söylüyor: librosa, 40 MFCC, zaman boyunca ortalama ve
# "30Khz ile 2700Khz arası" bant geçiren filtre. 2700 kHz ses için anlamsız
# (insan kulağı ~20 kHz'e kadar duyar), bu yüzden bunu 30–2700 Hz olarak yorumluyoruz.
# Örnekleme hızı belirtilmediği için librosa'nın varsayılanını (22.050 Hz) kullanıyoruz.
# Kayıtlar kırpılmıyor ve sabit uzunluğa getirilmiyor: ortalama zaten her
# uzunluktaki kaydı 40 sayıya indiriyor.
PAPER_SAMPLE_RATE = 22_050
PAPER_BAND_HZ = (30, 2700)


def bandpass(y, sr, low=PAPER_BAND_HZ[0], high=PAPER_BAND_HZ[1], order=4):
    """Bant geçiren filtre: yalnızca [low, high] Hz arasındaki frekansları bırakır.

    Butterworth filtresi geçirdiği bantta düz bir yanıt verir. sosfiltfilt sinyali
    önce ileri sonra geri filtreler, böylece faz kayması (zamanda gecikme) oluşmaz.
    """
    sos = scipy.signal.butter(order, [low, high], btype="bandpass", fs=sr, output="sos")
    return scipy.signal.sosfiltfilt(sos, y).astype(np.float32)


def paper_mfcc_mean(path, sr=PAPER_SAMPLE_RATE, n_mfcc=N_MFCC):
    """Makaledeki öznitelik: bant geçiren filtre → 40 MFCC → zaman ortalaması → [40]."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    return paper_mfcc_mean_from_audio(y, sr, n_mfcc)


def paper_mfcc_mean_from_audio(y, sr=PAPER_SAMPLE_RATE, n_mfcc=N_MFCC):
    """paper_mfcc_mean'in dosya yerine ses dizisi alan hâli (gürültü eklenmiş sesler için)."""
    y = bandpass(y, sr)
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc).mean(axis=1).astype(np.float32)
