import os
import re
import numpy as np
import librosa
import inspect
import torch
import warnings
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from speechbrain.inference.speaker import EncoderClassifier
from tensorflow.keras.models import load_model

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

# OBAT PENENANG PYTORCH & INSPECT
original_getmodule = inspect.getmodule


def safe_getmodule(object, _filename=None):
    try:
        return original_getmodule(object, _filename)
    except Exception:
        return None


inspect.getmodule = safe_getmodule

try:
    import torch.amp

    def mock_amp_decorator(*args, **kwargs):
        fn = kwargs.get("fwd", None)
        if fn is not None and callable(fn):
            return fn
        if len(args) > 0 and callable(args[0]):
            return args[0]
        return lambda f: f

    if not hasattr(torch.amp, "custom_fwd"):
        torch.amp.custom_fwd = mock_amp_decorator
        torch.amp.custom_bwd = mock_amp_decorator
except Exception:
    pass

# ==========================================
# KAMUS EMOSI TEKS (LEXICON INTERNAL)
# ==========================================
KAMUS_KELAS_MENTAH = {
    "tidak lulus": -5,
    "nilai jelek": -4,
    "ip jelek": -4,
    "males banget": -4,
    "tidak paham": -3,
    "ga ngerti": -3,
    "gak ngerti": -3,
    "sok tau": -3,
    "ya ampun": -2,
    "sistem error": -4,
    "web down": -4,
    "stress": -5,
    "telat": -5,
    "nyontek": -5,
    "kesel": -5,
    "sebel": -5,
    "bete": -5,
    "ngeselin": -5,
    "gabut": -5,
    "marah": -5,
    "sedih": -5,
    "khawatir": -5,
    "keliru": -5,
    "lemot": -5,
    "jelek": -5,
    "rumit": -5,
    "menyontek": -5,
    "plagiat": -5,
    "ribet": -4,
    "pusing": -4,
    "capek": -4,
    "stres": -4,
    "males": -4,
    "malas": -4,
    "bosen": -4,
    "gagal": -4,
    "duh": -4,
    "astaga": -4,
    "nyebelin": -4,
    "mager": -4,
    "lebay": -4,
    "drama": -4,
    "sotoy": -4,
    "nyinyir": -4,
    "takut": -4,
    "malu": -4,
    "grogi": -4,
    "panik": -4,
    "salah": -4,
    "overwhelming": -4,
    "burnout": -4,
    "toxic": -4,
    "julid": -4,
    "kecewa": -4,
    "beban": -4,
    "susah": -3,
    "lelah": -3,
    "bolos": -3,
    "numpuk": -3,
    "aduh": -3,
    "waduh": -3,
    "ogah": -3,
    "cemas": -3,
    "lupa": -3,
    "bingung": -3,
    "bosan": -3,
    "jenuh": -3,
    "ngaret": -3,
    "remedial": -3,
    "deadline": -3,
    "cringe": -3,
    "nganggur": -3,
    "ngasal": -3,
    "deadliner": -3,
    "ngantuk": -2,
    "revisi": -2,
    "awkward": -2,
    "ngelag": -2,
    "luar biasa": 4,
    "terima kasih": 5,
    "bagus": 2,
    "benar": 2,
    "aktif": 2,
    "mampu": 2,
    "sanggup": 2,
    "selesai": 2,
    "tuntas": 2,
    "aman": 2,
    "bangga": 3,
    "sukses": 3,
    "baik": 3,
    "berhasil": 3,
    "wkwk": 3,
    "haha": 3,
    "lucu": 3,
    "jelas": 3,
    "mudah": 3,
    "gampang": 3,
    "suka": 3,
    "kelar": 3,
    "beres": 3,
    "membantu": 3,
    "asik": 4,
    "tekun": 4,
    "kreatif": 4,
    "makasih": 4,
    "lancar": 4,
    "keren": 4,
    "mantul": 4,
    "jos": 4,
    "josss": 4,
    "gokil": 4,
    "asyik": 4,
    "paham": 4,
    "hebat": 4,
    "pintar": 4,
    "cerdas": 4,
    "seru": 4,
    "kocak": 4,
    "kece": 4,
    "ngakak": 4,
    "gilak": 4,
    "ngerti": 4,
    "mengerti": 4,
    "semangat": 4,
    "rajin": 4,
    "menarik": 4,
    "senang": 4,
    "gacor": 4,
    "acc": 4,
    "mantap": 5,
    "lulus": 5,
    "pinter": 5,
    "syukur": 5,
    "wisuda": 5,
    "jenius": 5,
    "bahagia": 5,
}
# berdasarkan panjang kata (frasa dicek lebih dulu dari kata tunggal)
KAMUS_KELAS = dict(
    sorted(KAMUS_KELAS_MENTAH.items(), key=lambda x: len(x[0]), reverse=True)
)


class AudioAIEngine:
    def __init__(self):
        print("[INIT] Memuat Model STT (WHISPER SMALL)...")
        self.stt_model = WhisperModel("small", device="cpu", compute_type="int8")

        print("[INIT] Memuat Model Emosi (LSTM Biner Final)...")
        self.ser_model = load_model("models/model_final_ngeta.h5", compile=False)

        print("[INIT] Memuat File Normalisasi (Z-Score)...")
        self.mean_final = np.load("models/mean_final.npy")
        self.std_final = np.load("models/std_final.npy")

        print("[INIT] Memuat Model Speaker (ECAPA-TDNN)...")
        self.speaker_classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="models/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"},
        )
        self.threshold_id = 0.50
        self.prompt_contekan = "kriteria, tugas besar, sinyal, frekuensi, antena, transmisi, modulasi, bandwidth, probabilitas, microstrip, spesifikasi, matching impedance."
        print(
            f"[INIT] Lexicon Multimodal Siap ({len(KAMUS_KELAS)} entri). Semua Mesin AI Beroperasi!"
        )

    def hitung_pertanyaan(self, teks):
        kata_tanya = [
            "apa",
            "apakah",
            "mengapa",
            "bagaimana",
            "kapan",
            "dimana",
            "siapa",
            "bertanya",
        ]
        pola = r"\b(" + "|".join(kata_tanya) + r")\b"
        return 1 if re.search(pola, teks.lower()) else 0

    def cosine_similarity(self, vec1, vec2):
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

    # ==========================================
    # LOGIKA LATE FUSION 
    # ==========================================
    def deteksi_emosi_teks(self, teks):
        teks_lower = str(teks).lower()
        skor_total = 0
        for kata, bobot in KAMUS_KELAS.items():
            if kata in teks_lower:
                jumlah_muncul = teks_lower.count(kata)
                skor_total += bobot * jumlah_muncul
                teks_lower = teks_lower.replace(kata, " ")

        if skor_total > 0:
            return "Positif"
        elif skor_total < 0:
            return "Negatif"
        else:
            return "Netral"

    def fusion_multimodal(self, label_audio, label_teks):
        if label_audio == label_teks:
            return label_audio, "Validasi Konsisten"
        elif label_teks == "Netral":
            return label_audio, "Mengikuti Nada Suara"
        elif label_audio == "Negatif" and label_teks == "Positif":
            return "Negatif", "Sarkasme Terdeteksi"
        elif label_audio == "Positif" and label_teks == "Negatif":
            return "Positif", "Bercanda/Ironi"
        return label_audio, "Default Audio"

    # ==========================================
    # PREDIKSI AUDIO (LSTM BINER)
    # ==========================================
    def predict_emotion_chunking(self, audio_np, sr=16000, max_pad_len=130):
        try:
            audio, _ = librosa.effects.trim(audio_np, top_db=20)
            if np.max(np.abs(audio)) > 0:
                audio = librosa.util.normalize(audio)

            mfccs_full = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
            total_frames = mfccs_full.shape[1]

            chunks = []
            for start in range(0, total_frames, max_pad_len):
                end = start + max_pad_len
                chunk_mfcc = mfccs_full[:, start:end]

                if start > 0 and chunk_mfcc.shape[1] < 43:
                    continue
                if chunk_mfcc.shape[1] < max_pad_len:
                    pad_width = max_pad_len - chunk_mfcc.shape[1]
                    chunk_mfcc = np.pad(
                        chunk_mfcc, pad_width=((0, 0), (0, pad_width)), mode="constant"
                    )
                chunks.append(chunk_mfcc.T)

            chunks_array = np.array(chunks)
            if len(chunks_array) > 0:
                chunks_array = (chunks_array - self.mean_final) / self.std_final
                predictions = self.ser_model.predict(chunks_array, verbose=0)
                probs_positif = predictions[:, 1]
                rata_rata_prob_positif = np.mean(probs_positif)

                emosi = "Positif" if rata_rata_prob_positif >= 0.60 else "Negatif"
                confidence = (
                    rata_rata_prob_positif
                    if emosi == "Positif"
                    else (1.0 - rata_rata_prob_positif)
                )
                return emosi, confidence
            else:
                return "Netral", 0.0
        except Exception as e:
            return "Netral", 0.0

    def process_audio(self, audio_path, target_folder_suara):
        try:
            audio_np = decode_audio(audio_path, sampling_rate=16000)
        except Exception as e:
            return {"status": "ignored", "reason": f"Gagal membaca format webm: {e}"}

        # 1. STT (Whisper)
        segments, info = self.stt_model.transcribe(
            audio_np,
            language="id",
            initial_prompt=self.prompt_contekan,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        text = " ".join([segment.text for segment in segments]).strip()
        text_lower = text.lower()

        # 2. Filter Halusinasi Whisper
        text_bersih = re.sub(r"[^\w\s]", " ", text_lower)
        kata_unik = set(text_bersih.split())
        kata_halusinasi = [
            "terima kasih",
            "terimakasih",
            "pertanyaan mahasiswa",
            "subtitle",
            "teks oleh",
            "diterjemahkan",
        ]
        teks_sisa = text_bersih
        for h in kata_halusinasi:
            teks_sisa = teks_sisa.replace(h, "")

        is_halu_murni = (
            any(h in text_bersih for h in kata_halusinasi)
            and len(teks_sisa.strip()) < 2
        )
        is_looping = len(text_bersih.split()) > 2 and len(kata_unik) <= 2
        if len(text_bersih.strip()) < 2 or is_halu_murni or is_looping:
            return {
                "status": "ignored",
                "reason": "Noise atau Halusinasi Whisper terdeteksi.",
            }

        # 3. Speaker Identification (SpeechBrain)
        speaker = "Tidak dikenal"
        sim_percent = 0.0
        if (
            os.path.exists(target_folder_suara)
            and len(os.listdir(target_folder_suara)) > 0
        ):
            try:
                sig = librosa.util.normalize(audio_np)
                sig, _ = librosa.effects.trim(sig, top_db=20)
                sig_tensor = torch.from_numpy(sig).unsqueeze(0).float()
                test_feat = (
                    self.speaker_classifier.encode_batch(sig_tensor)
                    .squeeze()
                    .detach()
                    .numpy()
                )

                max_sim = -1.0
                for file in os.listdir(target_folder_suara):
                    if file.endswith(".npy"):
                        profile_feat = np.load(os.path.join(target_folder_suara, file))
                        sim = self.cosine_similarity(test_feat, profile_feat)
                        if sim > max_sim:
                            max_sim = sim
                            speaker = file.replace(".npy", "")

                sim_percent = max(0.0, float(max_sim) * 100)
                if max_sim < self.threshold_id:
                    speaker = "Tidak dikenal"
            except Exception:
                pass

        # 4. EKSTRAKSI MULTIMODAL LATE FUSION (OTAK BARU)
        # Ekstrak Emosi Audio
        emosi_audio, probabilitas_emosi = self.predict_emotion_chunking(
            audio_np, sr=16000
        )

        # Ekstrak Emosi Teks (NLP Lexicon)
        emosi_teks = self.deteksi_emosi_teks(text_bersih)

        # Gabungkan Keduanya (Fusion)
        emosi_final, rule_fusion = self.fusion_multimodal(emosi_audio, emosi_teks)

        # Print rahasia di terminal FastAPI untuk Dosen/Anda cek
        print(f"\n[FUSION LOG] Text: '{text_lower}'")
        print(
            f"[FUSION LOG] Audio: {emosi_audio} | Teks: {emosi_teks} -> FINAL: {emosi_final} ({rule_fusion})"
        )

        # Output yang dikembalikan 100% sama skemanya, Frontend dan Excel tidak akan curiga
        return {
            "status": "success",
            "speaker": speaker,
            "similarity_percent": round(sim_percent, 2),
            "text": text,
            "word_count": len(text.split()),
            "question_count": self.hitung_pertanyaan(text),
            "emotion": emosi_final,  # <--- Ini diganti dengan hasil Late Fusion
            "emotion_confidence": round(float(probabilitas_emosi * 100), 2),
        }
