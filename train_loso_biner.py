import os
import shutil
import random
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import class_weight as cw
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
random.seed(42)
np.random.seed(42)

# ==========================================
# KONFIGURASI DATASET
# ==========================================
DATASET_PATH = "dataset_wav"
N_MFCC = 40
MAX_LEN = 130                  # Tetap menggunakan 130 frame (~3 detik) yang terbukti optimal
SR = 16000
USE_AUGMENTATION = True        # Augmentasi murni hanya untuk data latih per fold
VAL_RATIO_DALAM_FOLD = 0.15    # Porsi data latih yang dijadikan validasi

# KITA TETAP MENGGUNAKAN BINER AGAR LOSO-CV MENDAPATKAN AKURASI OPTIMAL
KAMUS_EMOSI = {
    '01': 'Positif', '04': 'Positif',
    '02': 'Negatif', '03': 'Negatif'
}

NAMA_AKTOR = {'01': 'Fahri', '02': 'Nayla', '03': 'Dika', '04': 'Ara'}

os.makedirs("models", exist_ok=True)
os.makedirs("misclassified_loso", exist_ok=True)

# ==========================================
# 1. BACA RAW AUDIO SEKALI SAJA (Cache)
# ==========================================
def baca_semua_audio(dataset_path):
    audios, speaker_ids, labels, paths = [], [], [], []
    file_diabaikan = 0

    for root, _, files in os.walk(dataset_path):
        for f in files:
            if not f.lower().endswith(".wav"):
                continue
            
            parts = f.replace(".wav", "").split("-")
            if len(parts) < 2:
                file_diabaikan += 1
                continue

            # Format Asumsi: ActorID-EmotionCode-NoUrut.wav
            actor_id, emosi_code = parts[0], parts[1]
            if emosi_code not in KAMUS_EMOSI:
                file_diabaikan += 1
                continue

            fp = os.path.join(root, f)
            try:
                audio, _ = librosa.load(fp, sr=SR)
                audio, _ = librosa.effects.trim(audio, top_db=20)
                if np.max(np.abs(audio)) > 0:
                    audio = librosa.util.normalize(audio)
                audios.append(audio)
                speaker_ids.append(actor_id)
                labels.append(KAMUS_EMOSI[emosi_code])
                paths.append(fp)
            except Exception as e:
                print(f"[WARNING] Gagal membaca {f}: {e}")

    print(f"[INFO] Total file terbaca: {len(audios)} | Diabaikan: {file_diabaikan}")
    return audios, np.array(speaker_ids), np.array(labels), np.array(paths)

def cetak_distribusi(speaker_ids, labels):
    print("\n[INFO] Distribusi sampel per aktor x emosi:")
    for sid in sorted(set(speaker_ids)):
        nama = NAMA_AKTOR.get(sid, sid)
        baris = [f"{nama}:"]
        for emo in sorted(set(KAMUS_EMOSI.values())):
            jumlah = np.sum((speaker_ids == sid) & (labels == emo))
            baris.append(f"{emo}={jumlah}")
        print("   " + " | ".join(baris))
    print()

# ==========================================
# 2. EKSTRAKSI MFCC & AUGMENTASI ON-THE-FLY
# ==========================================
def mfcc_dari_audio(audio, n_mfcc=N_MFCC, max_len=MAX_LEN, sr=SR):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc).T  
    if mfcc.shape[0] > max_len:
        mfcc = mfcc[:max_len, :]
    else:
        pad = max_len - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0, pad), (0, 0)), mode='constant') # Sisa diisi nol
    return mfcc

def augmentasi_acak(audio, sr=SR):
    aug = audio.copy()
    pilihan = random.sample(['pitch', 'stretch', 'noise'], k=random.randint(1, 2))

    if 'pitch' in pilihan:
        n_steps = random.uniform(-1.5, 1.5)
        aug = librosa.effects.pitch_shift(y=aug, sr=sr, n_steps=n_steps)
    if 'stretch' in pilihan:
        rate = random.uniform(0.9, 1.1)
        aug = librosa.effects.time_stretch(y=aug, rate=rate)
    if 'noise' in pilihan:
        noise_factor = random.uniform(0.002, 0.01)
        aug = aug + noise_factor * np.random.randn(len(aug))

    if np.max(np.abs(aug)) > 0:
        aug = librosa.util.normalize(aug)
    return aug

def bangun_set_training(idx_list, audios, labels_enc, paths, augment=USE_AUGMENTATION):
    X, y, p = [], [], []
    for i in idx_list:
        X.append(mfcc_dari_audio(audios[i]))
        y.append(labels_enc[i])
        p.append(paths[i])
        if augment:
            aug_audio = augmentasi_acak(audios[i])
            X.append(mfcc_dari_audio(aug_audio))
            y.append(labels_enc[i])
            p.append(paths[i] + " (augmented)")
    return np.array(X), np.array(y), np.array(p)

def bangun_set_evaluasi(idx_list, audios, labels_enc, paths):
    X = np.array([mfcc_dari_audio(audios[i]) for i in idx_list])
    y = np.array([labels_enc[i] for i in idx_list])
    p = np.array([paths[i] for i in idx_list])
    return X, y, p

# ==========================================
# 3. ARSITEKTUR MODEL LSTM (Mendukung Masking)
# ==========================================
def buat_model(n_kelas):
    model = Sequential([
        # Masking akan mengabaikan nilai 0.0 hasil zero-padding, mencegah AI kebingungan
        Masking(mask_value=0.0, input_shape=(MAX_LEN, N_MFCC)),
        LSTM(128, return_sequences=False),
        Dropout(0.4),
        Dense(64, activation='relu'),
        Dropout(0.4),
        Dense(n_kelas, activation='softmax')
    ])
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def latih_model(model, X_train, y_train_cat, X_val, y_val_cat, dict_bobot, nama_checkpoint):
    checkpoint = ModelCheckpoint(nama_checkpoint, monitor='val_accuracy', save_best_only=True, mode='max', verbose=0)
    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=0)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=0)
    
    model.fit(
        X_train, y_train_cat,
        batch_size=32,
        epochs=100,
        validation_data=(X_val, y_val_cat),
        class_weight=dict_bobot,
        callbacks=[checkpoint, early_stop, reduce_lr],
        verbose=0
    )
    model.load_weights(nama_checkpoint)
    return model

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    print("=== MEMBACA DATASET ===")
    audios, speaker_ids, labels, paths = baca_semua_audio(DATASET_PATH)
    
    if len(audios) == 0:
        print("[ERROR] Tidak ada data terbaca. Pastikan format nama file adalah: ActorID-EmotionCode-NoUrut.wav (misal: 01-04-01.wav)")
        exit()
        
    cetak_distribusi(speaker_ids, labels)

    le = LabelEncoder()
    labels_enc = le.fit_transform(labels)
    nama_kelas = le.classes_
    print(f"[INFO] Kelas yang diproses: {list(nama_kelas)}")

    speaker_unik = sorted(set(speaker_ids))

    # ==========================================
    # TAHAP 1: LOSO-CV (PENGUJIAN GENERALISASI)
    # ==========================================
    print("\n" + "=" * 60)
    print("TAHAP 1: LEAVE-ONE-SPEAKER-OUT CROSS VALIDATION (LOSO-CV)")
    print("=" * 60)

    semua_y_true, semua_y_pred = [], []
    hasil_per_fold = []

    for speaker_test in speaker_unik:
        nama_test = NAMA_AKTOR.get(speaker_test, speaker_test)
        print(f"\n--- Melatih Fold: Uji Coba Blind Test pada suara '{nama_test}' ---")

        idx_train_full = np.where(speaker_ids != speaker_test)[0]
        idx_test = np.where(speaker_ids == speaker_test)[0]

        idx_train, idx_val = train_test_split(
            idx_train_full, test_size=VAL_RATIO_DALAM_FOLD,
            random_state=42, stratify=labels_enc[idx_train_full]
        )

        X_train, y_train, _ = bangun_set_training(idx_train, audios, labels_enc, paths)
        X_val, y_val, _ = bangun_set_evaluasi(idx_val, audios, labels_enc, paths)
        X_test, y_test, p_test = bangun_set_evaluasi(idx_test, audios, labels_enc, paths)

        # Z-Score Normalization (Fit HANYA pada data latih)
        mean_train = X_train.mean(axis=(0, 1), keepdims=True)
        std_train = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
        
        X_train = (X_train - mean_train) / std_train
        X_val = (X_val - mean_train) / std_train
        X_test = (X_test - mean_train) / std_train

        y_train_cat = to_categorical(y_train, num_classes=len(nama_kelas))
        y_val_cat = to_categorical(y_val, num_classes=len(nama_kelas))

        bobot = cw.compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
        dict_bobot = dict(enumerate(bobot))

        model = buat_model(len(nama_kelas))
        model = latih_model(model, X_train, y_train_cat, X_val, y_val_cat, dict_bobot, f"models/temp_fold_{speaker_test}.h5")

        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

        acc_fold = np.mean(y_pred == y_test)
        print(f"    [✔] Selesai. Akurasi saat diuji pada '{nama_test}': {acc_fold * 100:.1f}%")
        hasil_per_fold.append((nama_test, acc_fold))

        semua_y_true.extend(y_test)
        semua_y_pred.extend(y_pred)

        # Simpan file yang gagal ditebak oleh model
        for i in range(len(y_test)):
            if y_test[i] != y_pred[i]:
                asli = nama_kelas[y_test[i]]
                tebak = nama_kelas[y_pred[i]]
                nama_file = f"Uji-{nama_test}_Asli-{asli}_Tebak-{tebak}_{os.path.basename(p_test[i])}"
                shutil.copy(p_test[i], os.path.join("misclassified_loso", nama_file))

    print("\n" + "=" * 60)
    print("HASIL AGREGAT LOSO-CV (Estimasi Generalisasi di Dunia Nyata)")
    print("=" * 60)
    for nama, acc in hasil_per_fold:
        print(f"  - Tingkat Pengenalan pada {nama}: {acc * 100:.1f}%")
        
    akurasi_array = np.array([a for _, a in hasil_per_fold])
    print(f"\nRata-rata Akurasi Generalisasi: {akurasi_array.mean() * 100:.1f}% (Std Dev: {akurasi_array.std() * 100:.1f}%)")
    
    laporan_loso = classification_report(semua_y_true, semua_y_pred, target_names=nama_kelas)
    print("\nClassification Report Keseluruhan:")
    print(laporan_loso)

    cm = confusion_matrix(semua_y_true, semua_y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=nama_kelas, yticklabels=nama_kelas)
    plt.title('Confusion Matrix - LOSO-CV (4 Mahasiswa)')
    plt.ylabel('Label Aktual')
    plt.xlabel('Label Prediksi AI')
    plt.tight_layout()
    plt.savefig('cm_loso_cv.png')
    plt.close()

    # ==========================================
    # TAHAP 2: MODEL FINAL UNTUK INTEGRASI WEB
    # ==========================================
    print("\n" + "=" * 60)
    print("TAHAP 2: MELATIH MODEL FINAL (Menggabungkan Seluruh Data)")
    print("=" * 60)

    semua_idx = np.arange(len(audios))
    idx_train_final, idx_val_final = train_test_split(semua_idx, test_size=0.15, random_state=42, stratify=labels_enc)

    X_train_f, y_train_f, _ = bangun_set_training(idx_train_final, audios, labels_enc, paths)
    X_val_f, y_val_f, _ = bangun_set_evaluasi(idx_val_final, audios, labels_enc, paths)

    # Simpan nilai Normalisasi ini untuk dipakai di sistem Web nanti
    mean_final = X_train_f.mean(axis=(0, 1), keepdims=True)
    std_final = X_train_f.std(axis=(0, 1), keepdims=True) + 1e-8
    
    X_train_f = (X_train_f - mean_final) / std_final
    X_val_f = (X_val_f - mean_final) / std_final
    np.save("models/mean_final.npy", mean_final)
    np.save("models/std_final.npy", std_final)

    y_train_f_cat = to_categorical(y_train_f, num_classes=len(nama_kelas))
    y_val_f_cat = to_categorical(y_val_f, num_classes=len(nama_kelas))

    bobot_final = cw.compute_class_weight(class_weight='balanced', classes=np.unique(y_train_f), y=y_train_f)
    dict_bobot_final = dict(enumerate(bobot_final))

    model_final = buat_model(len(nama_kelas))
    model_final = latih_model(model_final, X_train_f, y_train_f_cat, X_val_f, y_val_f_cat, dict_bobot_final, "models/model_final_ngeta.h5")

    print("\n✅ PELATIHAN SELESAI SELURUHNYA!")
    print("✅ Model Final siap pakai tersimpan di: models/model_final_ngeta.h5")
    print("✅ File Z-Score Normalizer tersimpan di: models/mean_final.npy & std_final.npy") 