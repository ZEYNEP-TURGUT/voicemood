"""VoiceMood · Sesten duygu tanıma arayüzü (Adım 8b, Adım 9'da güncellendi).

Çalıştırma:
    streamlit run app/streamlit_app.py

Gerekenler: APP_MODEL_DIR'deki son modeller (Adım 9: python scripts/run_multicorpus.py;
eski modeller: python scripts/train_final.py). Örnek sesler için data/raw/TESS
(python scripts/download_data.py). Kayıtlar yalnızca bu bilgisayarda işlenir; hiçbir yere
gönderilmez ve saklanmaz.
"""

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from voicemood.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR, PROCESSED_DIR, RAW_DIR
from voicemood.features import SAMPLE_RATE, load_audio
from voicemood.inference import EMOTION_TR, MIN_SECONDS, EmotionRecognizer, load_audio_bytes, merge_calm
from voicemood.noise import add_noise

st.set_page_config(page_title="VoiceMood · Sesten Duygu Tanıma", page_icon="🎙️", layout="wide")

CALIBRATION_SENTENCES = [
    "Bugün hava parçalı bulutlu ve hafif rüzgârlı.",
    "Toplantı saat üçte ikinci katta yapılacak.",
    "Kütüphane hafta içi sabah dokuzda açılıyor.",
]
NOISE_KINDS = {"Yok": None, "Beyaz gürültü (cızırtı)": "white", "Pembe gürültü (uğultu, kalabalık)": "pink"}
# Arayüzün modeli (Adım 9 karşılaştırmasında seçildi; bkz. results/metrics/step9_summary.csv)
APP_MODEL_DIR = MODELS_DIR / "final_v2_RC"
if not (APP_MODEL_DIR / "config.json").exists():
    APP_MODEL_DIR = MODELS_DIR / "final"          # Adım 9 modelleri yoksa: Adım 8a'nın modelleri
EMOTION_COLORS = {"neutral": "#9e9e9e", "calm": "#64b5f6", "happy": "#ffb300", "sad": "#5c6bc0",
                  "angry": "#e53935", "fearful": "#8e24aa", "disgust": "#43a047", "surprised": "#fb8c00"}


@st.cache_resource(show_spinner="Model yükleniyor (ilk açılışta birkaç saniye sürer)...")
def get_recognizer():
    return EmotionRecognizer(APP_MODEL_DIR)


@st.cache_data
def tess_examples():
    """TESS örnekleri: Modelin hiç duymadığı veri setinden kayıtlar (Adım 8b)."""
    path = PROCESSED_DIR / "paper_metadata.csv"
    if not path.exists():
        return pd.DataFrame()
    meta = pd.read_csv(path)
    tess = meta[meta["corpus"] == "tess"]
    return tess[[(RAW_DIR / p).exists() for p in tess["path"]]]


@st.cache_resource(show_spinner="Konuşmacı kalibre ediliyor...")
def tess_reference(speaker, n=3):
    """Bir TESS konuşmacısının ilk n nötr kaydıyla kalibrasyon (Adım 8b'deki TESS testiyle aynı yöntem)."""
    examples = tess_examples()
    neutral = examples[(examples["speaker"] == speaker) & (examples["emotion"] == "neutral")].head(n)
    clips = [get_recognizer().prepare(load_audio(RAW_DIR / p), SAMPLE_RATE) for p in neutral["path"]]
    return get_recognizer().calibration_reference(clips), set(neutral["path"])


@st.cache_data
def ravdess_examples(cv_dir, model_name):
    """RAVDESS kayıtları ve her oyuncunun test edildiği çapraz doğrulama turu (Adım 5)."""
    from voicemood.splits import speaker_folds
    path = PROCESSED_DIR / "metadata.csv"
    if not path.exists():
        return pd.DataFrame()
    meta = pd.read_csv(path)
    meta["run"] = -1
    for run, (_, _, test_idx) in enumerate(speaker_folds(meta["actor"])):
        meta.loc[test_idx, "run"] = run
    available = [(RAW_DIR / p).exists() and (MODELS_DIR / cv_dir / f"{model_name}_run{r}.pt").exists()
                 for p, r in zip(meta["path"], meta["run"])]
    return meta[available]


@st.cache_resource(show_spinner="Bu oyuncuyu hiç duymamış model yükleniyor...")
def unseen_predictor(run):
    """Çapraz doğrulamanın run numaralı turundaki model: o turun test oyuncularını hiç duymadı."""
    from voicemood.experiment import load_predictor
    recognizer = get_recognizer()
    return load_predictor(recognizer.plain_name, MODELS_DIR / cv_dir() / f"{recognizer.plain_name}_run{run}",
                          recognizer.device, proba=True)


def cv_dir():
    """Arayüz modelinin çapraz doğrulama sürümlerinin klasörü (Adım 5: step5_speaker, Adım 9: step9_multicorpus)."""
    return get_recognizer().config.get("cv_dir", "step5_speaker")


def tr(emotion, merged=True):
    """Duygunun Türkçe adı. Arayüzde nötr ve sakin birleştirildiği için "neutral" = "Nötr / Sakin"."""
    if merged and emotion == "neutral":
        return "Nötr / Sakin"
    return EMOTION_TR.get(emotion, emotion)


# --------------------------------------------------------------------------- çizimler
def plot_probabilities(probs, emotions):
    order = np.argsort(probs)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh([tr(emotions[i]) for i in order], probs[order], color=[EMOTION_COLORS[emotions[i]] for i in order])
    for y, i in enumerate(order):
        ax.text(probs[i] + 0.01, y, f"%{100 * probs[i]:.0f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.08); ax.set_xlabel("Olasılık")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def plot_signal(y):
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True)
    t = np.arange(len(y)) / SAMPLE_RATE
    axes[0].plot(t, y, lw=0.5, color="#3b75af")
    axes[0].set_ylabel("Genlik"); axes[0].set_title("Ses dalgası")
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=512, hop_length=160,
                                                             n_mels=64), ref=np.max)
    librosa.display.specshow(mel, sr=SAMPLE_RATE, hop_length=160, x_axis="time", y_axis="mel", ax=axes[1])
    axes[1].set_title("Log-mel spektrogram"); axes[1].set_xlabel("Zaman (sn)")
    plt.tight_layout()
    return fig


def plot_timeline(windows, emotions):
    starts = np.array([s for s, _ in windows]) + 1.5          # pencerenin ortası
    probs = np.stack([p for _, p in windows])
    fig, ax = plt.subplots(figsize=(8, 3))
    for i, e in enumerate(emotions):
        if probs[:, i].max() >= 0.15:                         # yalnızca belirgin duyguları çiz
            ax.plot(starts, probs[:, i], marker="o", label=tr(e), color=EMOTION_COLORS[e])
    ax.set_ylim(0, 1); ax.set_xlabel("Zaman (sn, pencere ortası)"); ax.set_ylabel("Olasılık")
    ax.legend(fontsize=8, ncol=4); ax.set_title("Duygunun zaman içindeki değişimi (3 sn pencereler)")
    plt.tight_layout()
    return fig


# --------------------------------------------------------------------------- kenar çubuğu
recognizer = get_recognizer()
st.session_state.setdefault("reference", None)

with st.sidebar:
    st.header("⚙️ Ayarlar")
    threshold = st.slider("Belirsizlik eşiği", 0.3, 0.9, float(recognizer.threshold), 0.05,
                          help="Modelin en yüksek olasılığı bu değerin altındaysa 'emin değilim' denir. "
                               "Görülmemiş RAVDESS oyuncularında 0.5 eşiğiyle kayıtların %88'i için tahmin "
                               "yapılır ve bu kayıtlarda doğruluk %85'tir (Adım 10).")
    st.divider()
    st.subheader("🎯 Kalibrasyon")
    if st.session_state["reference"] is not None:
        st.success("Kalibrasyon aktif: kalibrasyonlu model kullanılıyor.")
        if st.button("Kalibrasyonu sıfırla"):
            st.session_state["reference"] = None
            st.rerun()
    else:
        st.info("Kalibrasyon yok: genel model kullanılıyor. Daha iyi sonuç için 'Kalibrasyon' sekmesine bakın.")
    st.divider()
    st.subheader("🔊 Gürültü denemesi")
    noise_label = st.selectbox("Sese gürültü ekle", list(NOISE_KINDS))
    snr = st.select_slider("SNR (dB): küçüldükçe gürültü artar", [20, 10, 5, 0], value=10,
                           disabled=NOISE_KINDS[noise_label] is None)

tab_analyze, tab_calibrate, tab_results, tab_about = st.tabs(["🎙️ Analiz", "🎯 Kalibrasyon", "📊 Sonuçlar", "ℹ️ Hakkında"])

# --------------------------------------------------------------------------- analiz
with tab_analyze:
    st.title("🎙️ Sesten Duygu Tanıma")
    st.caption("Konuşun, bir dosya yükleyin ya da örnek bir ses seçin. Model sesin tonuna bakarak "
               "duygulardan hangisinin ifade edildiğini tahmin eder (nötr ve sakin tek duygu olarak gösterilir).")

    examples = tess_examples()
    ravdess = ravdess_examples(cv_dir(), recognizer.plain_name)
    sources = (["Mikrofonla kaydet", "Dosya yükle"]
               + (["Örnek ses (RAVDESS, görülmemiş oyuncu)"] if len(ravdess) else [])
               + (["Örnek ses (TESS)"] if len(examples) else []))
    source = st.radio("Ses kaynağı", sources, horizontal=True)
    audio, true_emotion, unseen_run = None, None, None

    if source == "Mikrofonla kaydet":
        recorded = st.audio_input("Kayda başlamak için mikrofona tıklayın (2–5 saniye konuşun)")
        if recorded is not None:
            audio = load_audio_bytes(recorded.getvalue())
    elif source == "Dosya yükle":
        uploaded = st.file_uploader("Ses dosyası", type=["wav", "flac", "ogg", "mp3"])
        if uploaded is not None:
            try:
                audio = load_audio_bytes(uploaded.getvalue())
            except Exception:
                st.error("Dosya okunamadı. Lütfen wav, flac, ogg veya mp3 biçiminde bir dosya yükleyin.")
    elif source.startswith("Örnek ses (RAVDESS"):
        st.caption("RAVDESS'teki 24 oyuncudan biri. Bu örnek, çapraz doğrulamada **bu oyuncuyu eğitimde hiç "
                   "duymamış** modelle (genel model, kalibrasyonsuz) tahmin edilir. Bu senaryoda ölçülen doğruluk "
                   "%78.8'dir. (Arayüzün son modeli 24 oyuncunun hepsiyle eğitildiği için RAVDESS örneklerinde "
                   "kullanılmaz.)")
        col1, col2, col3 = st.columns(3)
        chosen = col1.selectbox("Duygu", sorted(ravdess["emotion"].unique(), key=tr),
                                format_func=lambda e: tr(e, merged=False), key="rav_emotion")
        actor = col2.selectbox("Oyuncu", sorted(ravdess["actor"].unique()),
                               format_func=lambda a: f"{a} ({'kadın' if a % 2 == 0 else 'erkek'})")
        pool = ravdess[(ravdess["emotion"] == chosen) & (ravdess["actor"] == actor)]
        choice = col3.selectbox("Kayıt", range(len(pool)), format_func=lambda i: (
            f"{'Kids are talking' if pool.iloc[i]['statement'] == 1 else 'Dogs are sitting'}, "
            f"{'güçlü' if pool.iloc[i]['intensity'] == 'strong' else 'normal'}, tekrar {pool.iloc[i]['repetition']}"))
        row = pool.iloc[choice]
        audio, true_emotion, unseen_run = (load_audio(RAW_DIR / row["path"]), SAMPLE_RATE), row["emotion"], row["run"]
    else:
        st.caption("TESS (Toronto Emotional Speech Set): İki kadın konuşmacı, \"Say the word ...\" cümlesi. "
                   "Model bu veri setini **hiç duymadı**; sonuç gerçek bir test gibidir. TESS'te 'sakin' duygusu yok.")
        col1, col2 = st.columns(2)
        emotion_options = sorted(examples["emotion"].unique(), key=lambda e: tr(e))
        chosen = col1.selectbox("Duygu", emotion_options, format_func=lambda e: tr(e, merged=False))
        speaker = col2.selectbox("Konuşmacı", sorted(examples["speaker"].unique()),
                                 format_func=lambda s: {"OAF": "Yaşlı kadın (64)", "YAF": "Genç kadın (26)"}.get(s, s))
        use_tess_calibration = st.checkbox(
            "Bu konuşmacının 3 nötr kaydıyla kalibre et (önerilir)", value=True,
            help="Farklı bir stüdyoda kaydedilmiş seslerde (TESS) kalibrasyon doğruluğu %50'den %74'e çıkardı. "
                 "Kalibrasyonda kullanılan 3 kayıt örnek olarak gösterilmez.")
        reference_paths = set()
        if use_tess_calibration:
            tess_ref, reference_paths = tess_reference(speaker)
        pool = examples[(examples["emotion"] == chosen) & (examples["speaker"] == speaker)
                        & ~examples["path"].isin(reference_paths)]
        if "example_seed" not in st.session_state:
            st.session_state["example_seed"] = 0
        if st.button("🎲 Başka bir örnek"):
            st.session_state["example_seed"] += 1
        row = pool.iloc[st.session_state["example_seed"] % len(pool)]
        audio, true_emotion = (load_audio(RAW_DIR / row["path"]), SAMPLE_RATE), row["emotion"]

    if audio is not None:
        y = recognizer.prepare(*audio)
        if len(y) < MIN_SECONDS * SAMPLE_RATE:
            st.warning("Kayıtta yeterli konuşma bulunamadı. Lütfen en az 1–2 saniye konuşun.")
            st.stop()
        kind = NOISE_KINDS[noise_label]
        if kind is not None:
            y = recognizer.normalize(add_noise(y, snr, kind, np.random.default_rng(0)))
            st.caption(f"Sese {snr} dB SNR'da {noise_label.lower()} eklendi:")
        st.audio(y, sample_rate=SAMPLE_RATE)

        reference = st.session_state["reference"]
        if unseen_run is not None:               # RAVDESS örneği: oyuncuyu hiç duymamış model
            reference = None
            with st.spinner("Analiz ediliyor..."):
                p_unseen = unseen_predictor(int(unseen_run))(recognizer.embed(y)[None])[0]
                p_unseen = recognizer.calibrate_confidence(p_unseen, recognizer.plain_name)   # Adım 10
            result = {"probs": p_unseen, "windows": [(0.0, p_unseen)]}
        else:
            if true_emotion is not None:         # TESS örneği: konuşmacının kendi kalibrasyonu
                reference = tess_ref if use_tess_calibration else None
            with st.spinner("Analiz ediliyor..."):
                result = recognizer.analyze(y, reference)
        # Nötr ve sakin olasılık düzeyinde birleştirilir: 7 duygu ("Nötr / Sakin" tek duygu)
        probs, emotions = merge_calm(result["probs"], recognizer.emotions)
        order = np.argsort(probs)[::-1]
        best = int(order[0])

        col_result, col_chart = st.columns([1, 1.3])
        with col_result:
            emotion = emotions[best]
            if probs[best] >= threshold:
                st.markdown(f"### Tahmin: **{tr(emotion)}**")
                st.metric("Güven", f"%{100 * probs[best]:.0f}")
            else:
                st.markdown("### 🤔 Emin değilim")
            st.write("En olası 3 duygu: " + " · ".join(f"**{tr(emotions[i])}** %{100 * probs[i]:.0f}"
                                                       for i in order[:3]))
            if true_emotion is not None:
                truth = "neutral" if true_emotion == "calm" else true_emotion
                mark = "✅ Doğru" if emotion == truth else "❌ Yanlış"
                st.write(f"Gerçek duygu: **{tr(true_emotion, merged=False)}** → {mark}")
            model_name = "kalibrasyonlu" if reference is not None else "genel (kalibrasyonsuz)"
            if unseen_run is not None:
                model_name = f"bu oyuncuyu hiç duymamış genel model (çapraz doğrulama turu {int(unseen_run) + 1})"
            st.caption(f"Model: {model_name} · Konuşma süresi: {len(y) / SAMPLE_RATE:.1f} sn")
        with col_chart:
            st.pyplot(plot_probabilities(probs, emotions))

        if len(result["windows"]) > 1:
            windows = [(s, merge_calm(p, recognizer.emotions)[0]) for s, p in result["windows"]]
            st.pyplot(plot_timeline(windows, emotions))
            timeline = pd.DataFrame({
                "zaman": [f"{s:.1f}–{s + 3:.1f} sn" for s, _ in windows],
                "duygu": [tr(emotions[int(np.argmax(p))]) for _, p in windows],
                "güven": [f"%{100 * p.max():.0f}" for _, p in windows],
            })
            st.dataframe(timeline, hide_index=True)
        with st.expander("Ses dalgası ve spektrogram"):
            st.pyplot(plot_signal(y))

# --------------------------------------------------------------------------- kalibrasyon
with tab_calibrate:
    st.header("🎯 Kalibrasyon: Modeli sesinize alıştırın")
    st.write("Herkesin sesi farklıdır: kalın veya ince, yüksek veya alçak. Mikrofonlar ve odalar da sesi "
             "değiştirir. Kalibrasyonda aşağıdaki **üç cümleyi duygusuz, sakin ve normal konuşma tonunuzla** "
             "okursunuz. Model bundan sonra sesinizi bu 'nötr' sesinize göre değerlendirir.")
    st.info("Kalibrasyonu, analiz yapacağınız ortamda ve aynı mikrofonla yapın. Deneylerde kalibrasyon aynı "
            "stüdyoda yaklaşık 0.5 puan, **farklı bir stüdyoda ve mikrofonda (TESS) 24 puan** kazandırdı.")
    clips = []
    for i, sentence in enumerate(CALIBRATION_SENTENCES):
        recorded = st.audio_input(f"{i + 1}. \"{sentence}\"", key=f"calibration_{i}")
        if recorded is not None:
            clips.append(recognizer.prepare(*load_audio_bytes(recorded.getvalue())))
    ready = len(clips) == len(CALIBRATION_SENTENCES)
    if st.button("Kalibrasyonu kaydet", type="primary", disabled=not ready):
        if any(len(c) < MIN_SECONDS * SAMPLE_RATE for c in clips):
            st.error("Kayıtlardan birinde yeterli konuşma yok. Lütfen o cümleyi tekrar kaydedin.")
        else:
            st.session_state["reference"] = recognizer.calibration_reference(clips)
            st.success("Kalibrasyon kaydedildi. Analiz sekmesinde artık kalibrasyonlu model kullanılacak.")
    if not ready:
        st.caption(f"{len(clips)}/{len(CALIBRATION_SENTENCES)} cümle kaydedildi.")

# --------------------------------------------------------------------------- sonuçlar
with tab_results:
    st.header("📊 Projenin sonuçları")
    st.write("Bütün sonuçlar **görülmemiş konuşmacılarla** ölçüldü: Test edilen 4 oyuncunun sesi eğitimde hiç "
             "kullanılmadı (6 tur, 24 oyuncu). Rastgele tahminin başarısı %12.5'tir.")
    metrics_path = METRICS_DIR / "step5_speaker_metrics.csv"
    noise_path = METRICS_DIR / "step6_noise.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        names = {"Co-LSTM": "Co-LSTM (referans makale)", "SVM": "SVM (referans makale)", "CNN-LSTM": "CNN-LSTM (bizim)",
                 "CNN-LSTM+GA": "CNN-LSTM + gürültüyle eğitim", "WavLM": "WavLM (transfer öğrenme)",
                 "WavLM-A5+GA": "Arayüz: genel model", "WavLM+NK-A5+GA": "Arayüz: kalibrasyonlu model"}
        table = metrics[metrics["model"].isin(names)].groupby("model")[["accuracy", "uar"]].mean()
        if noise_path.exists():
            noise = pd.read_csv(noise_path)
            table["noisy"] = noise[noise["noise"] != "clean"].groupby("model")["accuracy"].mean()
        table = table.reindex([n for n in names if n in table.index])
        table.index = [names[n] for n in table.index]
        table = (100 * table).round(1).rename(columns={"accuracy": "Doğruluk %", "uar": "UAR %",
                                                       "noisy": "Gürültülü ort. %"})
        st.dataframe(table)
        calibration_path = METRICS_DIR / "step8_calibration_size.csv"
        if calibration_path.exists():
            cal = pd.read_csv(calibration_path).groupby("k")["accuracy"].mean()
            st.caption("Kalibrasyonlu modelin tablodaki sonucu, kalibrasyonda kullanılan nötr kayıtları da içerir. "
                       "Arayüzdeki gibi kalibrasyon cümleleri değerlendirmeden çıkarılınca: "
                       + ", ".join(f"{k} cümle → %{100 * a:.1f}" for k, a in cal.items()) + ".")
    tess_path = METRICS_DIR / "step8_tess.csv"
    if tess_path.exists():
        tess = pd.read_csv(tess_path)
        st.write("**Farklı veri setinde (TESS) test:** "
                 + ", ".join(f"{r.calibration} kalibrasyon → %{100 * r.accuracy:.1f}" for r in tess.itertuples())
                 + " (7 duygu, rastgele tahmin %14).")
    summary_path = METRICS_DIR / "step9_summary.csv"
    if summary_path.exists():
        st.subheader("Adım 9: Farklı ortamlara genelleme")
        st.write("Yeni ön işleme (ses seviyesi normalizasyonu), ortam artırması (yankı, mikrofon/EQ, gürültü, MP3, "
                 "seviye) ve ek veri seti (CREMA-D, 91 oyuncu). RAVDESS sütunları görülmemiş oyuncularla 6 tur; "
                 "TESS bu modellerin eğitiminde kullanılmadı, yalnızca test içindir (7 duygu, 'sakin' "
                 "maskelendi). TESS yalnızca makale tekrarında (Adım 3) eğitimde kullanıldı.")
        summary = pd.read_csv(summary_path).set_index("model")
        columns = {"ravdess_kalibrasyonsuz_acc": "RAVDESS genel %", "ravdess_kalibrasyonlu_acc": "RAVDESS kalibrasyonlu %",
                   "tess_kalibrasyonsuz_acc": "TESS genel %", "tess_kalibrasyonlu_acc": "TESS kalibrasyonlu %"}
        st.dataframe((100 * summary[list(columns)]).round(1).rename(columns=columns))
        st.caption(f"Arayüzde kullanılan model: {APP_MODEL_DIR.name}")
    temperature_path = METRICS_DIR / "step10_temperature.csv"
    if temperature_path.exists():
        st.subheader("Adım 10: Güven kalibrasyonu (temperature scaling)")
        st.write("Model doğru duyguyu bulsa da gösterdiği yüzdeler fazla yüksekti. Olasılıklar tek bir sayıyla "
                 "(sıcaklık T) yumuşatıldı; en olası duygu, yani doğruluk değişmez. T, RAVDESS'in görülmemiş "
                 "oyuncu tahminleriyle seçildi; TESS yalnızca kontrol için kullanıldı. **ECE** (beklenen "
                 "kalibrasyon hatası): gösterilen güven ile gerçek doğruluk arasındaki ortalama fark; 0 en iyisi.")
        cal = pd.read_csv(temperature_path)
        cal = cal[cal["model"].isin(recognizer.config["models"]) & (cal["setting"] != "T (aynı veri)")]
        cal = cal.assign(**{"T": cal["temperature"].round(2),
                            "Ayar": cal["setting"].str.replace(" (çapraz)", ""),
                            "Ort. güven %": (100 * cal["mean_confidence"]).round(1),
                            "Doğruluk %": (100 * cal["accuracy"]).round(1),
                            "ECE %": (100 * cal["ece"]).round(1),
                            "%99+ güven, kayıt %": (100 * cal["share_conf_99"]).round(1)})
        st.dataframe(cal[["model", "data", "T", "Ayar", "Doğruluk %", "Ort. güven %", "ECE %",
                          "%99+ güven, kayıt %"]].rename(columns={"model": "Model", "data": "Veri"}),
                     hide_index=True)
    for name, caption in [("05_iyilestirme.png", "Görülmemiş konuşmacıda iyileştirme adımları"),
                          ("06_gurultu_artirma.png", "Gürültüyle eğitimin etkisi"),
                          ("07_karisiklik_matrisi.png", "Karışıklık matrisleri"),
                          ("07_guven_esigi.png", "Belirsizlik eşiği: kapsam ve doğruluk (Adım 7 modelleri)"),
                          ("08_gurultu_son_model.png", "Son modelin gürültü dayanıklılığı (Adım 6 ile aynı test)"),
                          ("08_guven_kalibrasyonu.png", "Güven kalibrasyonu: güvenilirlik diyagramı"),
                          ("08_asiri_ogrenme.png", "Aşırı öğrenme: eğitimde görülen / görülmeyen konuşmacılar")]:
        if (FIGURES_DIR / name).exists():
            st.image(str(FIGURES_DIR / name), caption=caption)

# --------------------------------------------------------------------------- hakkında
with tab_about:
    st.header("ℹ️ Nasıl çalışıyor?")
    st.markdown("""
1. **Ön işleme:** Ses 16 kHz'e dönüştürülür, baştaki ve sondaki sessizlik kırpılır ve ses seviyesi
   −36 dBFS'e getirilir (mikrofonun yüksek veya alçak kaydetmesi sonucu değiştirmesin).
2. **WavLM:** Microsoft'un 94.000 saatlik konuşmayla önceden eğitilmiş modeli sesin iç temsilini çıkarır
   (13 katman × 768 sayı). Bu model değiştirilmez (dondurulmuş).
3. **Sınıflandırıcı:** Bu projede eğitilen küçük bir sinir ağı, katmanların ağırlıklı toplamından 8 duygunun
   olasılığını hesaplar. 5 ayrı sınıflandırıcının ortalaması alınır. Eğitimde seslere farklı ortamları taklit
   eden değişiklikler eklendi: oda yankısı, mikrofon (EQ), gürültü, MP3 sıkıştırması ve ses seviyesi.
4. **Güven kalibrasyonu:** Olasılıklar bir sıcaklık değeriyle yumuşatılır; görülmemiş RAVDESS oyuncularında
   "%80 eminim" dediği tahminlerin yaklaşık %80'i doğru çıkar. Tahmin edilen duygu değişmez.
5. **Uzun kayıtlar:** 6 saniyeden uzun kayıtlar 3 saniyelik pencerelere bölünür.

### Kısıtlar
- Model **RAVDESS** (24 oyuncu) ve **CREMA-D** (91 oyuncu) veri setleriyle eğitildi: **İngilizce** ve
  **oyunculu (abartılı)** duygular. Türkçe ve günlük, doğal konuşmada başarı daha düşük olabilir.
- Görülmemiş bir RAVDESS oyuncusunda beklenen doğruluk yaklaşık **%79**'dur. Eğitimde hiç kullanılmayan
  farklı bir veri setinde (TESS) kalibrasyonsuz %50, kalibrasyonla %74 ölçüldü. Kalibrasyon bu yüzden önerilir.
- Farklı kayıt koşullarında (başka stüdyo, mikrofon, dil) model sistematik olarak tek bir duyguya kayabilir
  ve bunu yüksek güvenle yapabilir (TESS'te kalibrasyonsuz 'iğrenmiş', kalibrasyonlu 'şaşkın'). Gösterilen
  yüzdeler bu durumda gerçek doğruluktan yüksektir; en olası 3 duyguya birlikte bakmak daha güvenlidir.
- En sık karışan duygular benzer enerjili olanlardır: üzgün ↔ sakin, mutlu ↔ şaşkın.
- Model sesin **tonuna** bakar, söylenen kelimelerin anlamına bakmaz. Her kayda 8 duygudan tek birini atar;
  karışık duyguları ifade edemez.
- Bu bir ders projesi prototipidir; psikolojik veya tıbbi bir değerlendirme aracı değildir.
- Kayıtlar yalnızca bu bilgisayarda işlenir; hiçbir yere gönderilmez ve saklanmaz.
""")
    st.caption("Derin Öğrenme Tabanlı İnsan Sesinden Duygu Tanıma · Yapay Sinir Ağları dersi projesi")
