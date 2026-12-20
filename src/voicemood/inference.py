"""Çıkarım (inference): Yeni bir ses kaydından duygu tahmini (Adım 8b).

Arayüz (app/streamlit_app.py) ve TESS testi (scripts/eval_tess.py) bu modülü kullanır.
Eğitimdeki adımların aynısı uygulanır:

    ses (herhangi bir örnekleme hızı, mono veya stereo)
      → mono, 16 kHz, baştaki ve sondaki sessizlik kırpılır       prepare_audio
      → (Adım 9 modelleri) ses seviyesi −36 dBFS'e getirilir      EmotionRecognizer.prepare
      → WavLM: 13 katmanın zaman ortalaması [13, 768]              EmotionRecognizer.embed
      → (kalibrasyon varsa) kişinin nötr ortalaması çıkarılır
      → son model (5 sınıflandırıcının olasılık ortalaması)         EmotionRecognizer.predict
      → (Adım 10) güven kalibrasyonu: sıcaklık T                    apply_temperature
      → 8 duygunun olasılıkları

Uzun kayıtlar: Model ~3 saniyelik kayıtlarla eğitildi. 6 saniyeden uzun kayıtlar 3 saniyelik,
1.5 saniye kayan pencerelere bölünür; her pencere ayrı tahmin edilir (zaman çizelgesi) ve genel
sonuç pencerelerin olasılık ortalamasıdır.
"""

import io
import json

import librosa
import numpy as np
import soundfile as sf

from voicemood.config import MODELS_DIR, get_device
from voicemood.features import SAMPLE_RATE, normalize_loudness, trim_silence

EMOTION_TR = {"neutral": "Nötr", "calm": "Sakin", "happy": "Mutlu", "sad": "Üzgün", "angry": "Öfkeli",
              "fearful": "Korkmuş", "disgust": "İğrenmiş", "surprised": "Şaşkın"}
WINDOW_SECONDS = 3.0
HOP_SECONDS = 1.5
LONG_SECONDS = 6.0       # bundan uzun kayıtlar pencerelere bölünür
MIN_SECONDS = 0.5        # bundan kısa konuşma güvenilir şekilde analiz edilemez
MAX_SECONDS = 60.0       # arayüzde analiz edilen en uzun süre


def load_audio_bytes(data):
    """Yüklenen veya mikrofondan kaydedilen dosyanın baytlarını (wav, flac, ogg, mp3) okur."""
    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    return y, sr


def prepare_audio(y, sr):
    """Mono, 16 kHz, baştaki ve sondaki sessizlik kırpılmış ses (eğitimdeki ön işlemeyle aynı)."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)                                     # stereo → mono
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    return trim_silence(y)


def split_windows(y, sr=SAMPLE_RATE, window=WINDOW_SECONDS, hop=HOP_SECONDS):
    """Sesi kayan pencerelere böler. Döndürür: [(başlangıç saniyesi, pencere), ...]

    Son pencere kaydın sonuna hizalanır; böylece kaydın sonu da analiz edilir.
    """
    n_window, n_hop = int(window * sr), int(hop * sr)
    if len(y) <= n_window:
        return [(0.0, y)]
    starts = list(range(0, len(y) - n_window + 1, n_hop))
    if starts[-1] + n_window < len(y):
        starts.append(len(y) - n_window)
    return [(s / sr, y[s:s + n_window]) for s in starts]


def decide(probs, emotions, threshold):
    """Olasılıklardan karar: En olası duygu eşiğin altındaysa "emin değilim" ve en olası iki duygu."""
    order = np.argsort(probs)[::-1]
    return {"emotion": emotions[order[0]], "confidence": float(probs[order[0]]),
            "confident": bool(probs[order[0]] >= threshold),
            "top2": [(emotions[i], float(probs[i])) for i in order[:2]],
            "top3": [(emotions[i], float(probs[i])) for i in order[:3]]}


def apply_temperature(probs, temperature):
    """Güven kalibrasyonu (temperature scaling, Adım 10): p_i^(1/T) / Σ_j p_j^(1/T).

    Topluluğun ortalama olasılıklarının logaritması logit gibi kullanılır ve T'ye bölünür.
    T > 1 olasılıkları yumuşatır (aşırı güveni azaltır), T = 1 hiçbir şey değiştirmez.
    Sıralama değişmez: en olası duygu, dolayısıyla doğruluk aynı kalır.
    """
    probs = np.asarray(probs, dtype=np.float64)
    if temperature == 1.0:
        return probs
    logits = np.log(np.clip(probs, 1e-12, None)) / temperature
    logits -= logits.max(axis=-1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=-1, keepdims=True)


def merge_calm(probs, emotions):
    """Arayüz için "nötr" ve "sakin"i tek duyguda birleştirir: olasılıkları toplanır.

    İki duygu birbirine çok yakın (Adım 7: sakin kayıtların %10'u nötr sanıldı) ve günlük
    kullanımda ayrımları anlamlı değil. Döndürür: (7 olasılık, 7 duygu adı); "neutral" artık
    "nötr / sakin" anlamına gelir.
    """
    probs = np.asarray(probs)
    calm, neutral = emotions.index("calm"), emotions.index("neutral")
    merged = probs.copy()
    merged[..., neutral] += probs[..., calm]
    keep = [i for i in range(len(emotions)) if i != calm]
    return merged[..., keep], [emotions[i] for i in keep]


class EmotionRecognizer:
    """Son modelleri (models/final/, scripts/train_final.py) yükler ve tahmin yapar."""

    def __init__(self, model_dir=MODELS_DIR / "final", device=None):
        from voicemood.experiment import load_predictor
        from voicemood.pretrained import load_wavlm

        self.config = json.loads((model_dir / "config.json").read_text())
        self.device = device or get_device()
        self.emotions = self.config["emotions"]
        self.threshold = self.config["confidence_threshold"]
        self.loudness_dbfs = self.config.get("loudness_dbfs")     # Adım 9 modelleri: −36; eski modeller: yok
        self.wavlm = load_wavlm(self.device, self.config["wavlm"])
        models = self.config["models"]
        self.calibrated_name = next(n for n, m in models.items() if m["calibration"] == "neutral")
        self.plain_name = next(n for n, m in models.items() if m["calibration"] is None)
        self.predictors = {name: load_predictor(name, model_dir / name, self.device, proba=True) for name in models}
        # Adım 10: modele göre sıcaklık (scripts/fit_temperature.py); yoksa 1 = değişiklik yok
        self.temperatures = {name: self.config.get("temperature", {}).get(name, 1.0) for name in models}

    def calibrate_confidence(self, probs, name):
        """Bir modelin ham olasılıklarına o modelin sıcaklığını uygular."""
        return apply_temperature(probs, self.temperatures[name])

    def normalize(self, y):
        """Modelin eğitimindeki ses seviyesi normalizasyonu (eski modellerde hiçbir şey yapmaz)."""
        return y if self.loudness_dbfs is None else normalize_loudness(y, self.loudness_dbfs)

    def prepare(self, y, sr):
        """Ham ses → modelin beklediği ses: prepare_audio + (varsa) ses seviyesi normalizasyonu."""
        return self.normalize(prepare_audio(y, sr))

    def embed(self, y):
        """Hazırlanmış (prepare_audio) bir sesin WavLM temsili: [13, 768]."""
        from voicemood.pretrained import wavlm_embedding
        return wavlm_embedding(self.wavlm, y, self.device)[0]

    def calibration_reference(self, clips):
        """Kalibrasyon: Kullanıcının nötr okuduğu kayıtların WavLM temsillerinin ortalaması."""
        return np.mean([self.embed(y) for y in clips], axis=0)

    def predict(self, embeddings, reference=None):
        """[N, 13, 768] temsillerden [N, 8] olasılık. reference verilirse kalibrasyonlu model kullanılır."""
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if reference is None:
            return self.calibrate_confidence(self.predictors[self.plain_name](embeddings), self.plain_name)
        return self.calibrate_confidence(self.predictors[self.calibrated_name](embeddings - reference),
                                         self.calibrated_name)

    def analyze(self, y, reference=None):
        """Hazırlanmış bir sesi analiz eder.

        Döndürür: {"probs": [8] genel olasılıklar, "decision": decide(...),
                   "windows": [(başlangıç sn, [8] olasılık), ...]  (kısa kayıtta tek pencere)}
        """
        y = y[:int(MAX_SECONDS * SAMPLE_RATE)]
        if len(y) > LONG_SECONDS * SAMPLE_RATE:
            windows = split_windows(y)
            # Her pencere eğitimdeki kayıtlar gibi kendi başına normalize edilir
            probs = self.predict(np.stack([self.embed(self.normalize(w)) for _, w in windows]), reference)
            overall = probs.mean(axis=0)
            timeline = [(start, p) for (start, _), p in zip(windows, probs)]
        else:
            overall = self.predict(self.embed(y)[None], reference)[0]
            timeline = [(0.0, overall)]
        return {"probs": overall, "decision": decide(overall, self.emotions, self.threshold), "windows": timeline}
