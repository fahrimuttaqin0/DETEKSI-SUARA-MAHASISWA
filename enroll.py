# ======================================================
# 1. OBAT PENENANG GANDA (INSPECT.PY & TORCH.AMP BUG)
# ======================================================
import inspect
import torch
import warnings

# --- PENANGKAL BUG 1: INSPECT.PY PYTHON 3.11 ---
original_getmodule = inspect.getmodule


def safe_getmodule(object, _filename=None):
    try:
        return original_getmodule(object, _filename)
    except Exception:
        return None


inspect.getmodule = safe_getmodule

# --- PENANGKAL BUG 2: TORCH.AMP SPEECHBRAIN BYPASS ---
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

warnings.filterwarnings("ignore")
# ======================================================

import os
import numpy as np
import librosa
from speechbrain.inference.speaker import EncoderClassifier

print("==================================================")
print(" Memuat Model Deep Learning (ECAPA-TDNN)...")
print("==================================================")
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb",
)
print("Model Deep Learning Siap! ✅\n")


def extract_voice_feature(file_path):
    try:
        signal_np, sr = librosa.load(file_path, sr=16000)
        signal_np, _ = librosa.effects.trim(signal_np, top_db=20)
        signal_tensor = torch.from_numpy(signal_np).unsqueeze(0)
        embeddings = classifier.encode_batch(signal_tensor)
        return embeddings.squeeze().detach().numpy()
    except Exception as e:
        print(f"  [ERROR] Gagal memproses {file_path}: {e}")
        return None


def enroll_from_folder(name, nim, folder_path, target_profile_dir):
    features = []
    if not os.path.exists(folder_path):
        print(f"[ERROR] Folder '{folder_path}' tidak ditemukan!")
        return

    files_to_process = [
        f for f in os.listdir(folder_path) if f.lower().endswith(".wav")
    ]

    if not files_to_process:
        print(f"[ERROR] Tidak ada file .wav di dalam folder {folder_path}")
        return

    for file in files_to_process:
        full_path = os.path.join(folder_path, file)
        print(f"✓ Memproses Deep Feature: {file}")
        feat = extract_voice_feature(full_path)
        if feat is not None:
            features.append(feat)

    if len(features) == 0:
        print("[ERROR] Tidak ada fitur valid yang bisa diekstrak!")
        return

    profile = np.mean(features, axis=0)
    save_path = os.path.join(target_profile_dir, f"{name}_{nim}.npy")
    np.save(save_path, profile)

    print(f"\n[DONE] Pendaftaran Profile Suara Berhasil! ")
    print(f"Profile suara '{name}' berhasil disimpan di: {save_path}\n")


if __name__ == "__main__":
    print("=== DAFTARKAN SUARA MAHASISWA ===")
    name = input("Nama : ")
    nim = input("NIM  : ")
    folder = input("Path folder data suara (contoh: dataset_suara/folder/nama): ")

    print("\n=== PILIH KELAS UNTUK MENYIMPAN PROFILE ===")
    print("1. Kelas RPA G1")
    print("2. Kelas RPA G2")
    print("3. Kelas OPTICOM")
    print("4. Kelas Antena")
    pilihan_kelas = input("Masukkan angka pilihan (1/2/3/4): ")

    if pilihan_kelas == "1":
        target_profile_dir = "data/voice_profiles/Kelas RPA G1"
    elif pilihan_kelas == "2":
        target_profile_dir = "data/voice_profiles/Kelas RPA G2"
    elif pilihan_kelas == "3":
        target_profile_dir = "data/voice_profiles/Kelas OPTICOM"
    elif pilihan_kelas == "4":
        target_profile_dir = "data/voice_profiles/Kelas Antena"
    else:
        target_profile_dir = "data/voice_profiles/Lainnya"
        print("[WARNING] Pilihan tidak valid. Menyimpan di folder 'Lainnya'.")

    os.makedirs(target_profile_dir, exist_ok=True)
    print(f"\nMemulai proses ekstraksi suara untuk {name}...")
    enroll_from_folder(name, nim, folder, target_profile_dir)
