import os
import time
import uuid
import shutil
import traceback
import openpyxl
import librosa
from collections import Counter
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
from openpyxl.chart import PieChart, Reference
from google import genai
from dotenv import load_dotenv

# Memuat variabel lingkungan dari file .env
load_dotenv()

# ==========================================
# KONFIGURASI GEMINI API
# ==========================================
# Mengambil API key dari file .env
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY tidak ditemukan! Pastikan file .env sudah dibuat dan terisi.")

client = genai.Client(api_key=GEMINI_API_KEY)

from core.ai_engine import AudioAIEngine

app = FastAPI(title="API Deteksi Suara Mahasiswa")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inisialisasi Engine
engine = AudioAIEngine()

os.makedirs("temp_audio", exist_ok=True)
os.makedirs("data/voice_profiles", exist_ok=True)
os.makedirs("data/laporan_excel", exist_ok=True)


def simpan_ke_excel(data, durasi_audio, kelas):
    file_path = os.path.join(
        "data/laporan_excel", f"Laporan_{kelas.replace(' ', '_')}.xlsx"
    )
    try:
        # Auto-Healing: Coba baca file, jika error BadZipFile (Corrupt), hapus dan buat ulang
        if os.path.exists(file_path):
            try:
                openpyxl.load_workbook(file_path).close()
            except Exception:
                os.remove(file_path)

        if not os.path.exists(file_path):
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Laporan Sesi Kelas"
            ws.append(
                [
                    "Waktu",
                    "Mahasiswa",
                    "Akurasi Suara (%)",
                    "Transkripsi Teks",
                    "Jml Kata",
                    "Emosi",
                    "Akurasi Emosi (%)",
                    "Tanya",
                    "Durasi Audio (s)",
                    "Proses AI (s)",
                    "Latensi (s)",
                ]
            )
        else:
            wb = openpyxl.load_workbook(file_path)
            ws = wb.active

        latensi_sistem = round(data["compute_time_seconds"] - durasi_audio, 2)
        ws.append(
            [
                datetime.now().strftime("%H:%M:%S"),
                data["speaker"],
                data["similarity_percent"],
                data["text"],
                data["word_count"],
                data["emotion"],
                data["emotion_confidence"],
                1 if data["question_count"] > 0 else 0,
                durasi_audio,
                data["compute_time_seconds"],
                latensi_sistem,
            ]
        )
        wb.save(file_path)
    except PermissionError:
        pass # Abaikan sementara jika Excel terbuka, agar AI tetap berjalan


@app.post("/api/predict")
def predict_audio(kelas: str = Form(...), audio: UploadFile = File(...)):
    temp_filename = f"temp_audio/{uuid.uuid4().hex}_{audio.filename}"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(audio.file, buffer)
    try:
        try:
            durasi_audio = round(librosa.get_duration(path=temp_filename), 2)
        except Exception:
            durasi_audio = 0.0

        waktu_mulai = time.time()
        hasil = engine.process_audio(temp_filename, "data/voice_profiles/" + kelas)

        if hasil.get("status") == "success":
            hasil["compute_time_seconds"] = round(time.time() - waktu_mulai, 2)
            hasil["audio_duration"] = durasi_audio
            simpan_ke_excel(hasil, durasi_audio, kelas)

        return hasil
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)


@app.get("/api/download/{kelas}")
def download_excel(kelas: str):
    file_path = f"data/laporan_excel/Laporan_{kelas.replace(' ', '_')}.xlsx"
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Belum ada data interaksi di kelas ini.")
    
    try:
        wb = openpyxl.load_workbook(file_path)
        ws = wb.active

        if bool(ws.merged_cells.ranges):
            for merged_range in list(ws.merged_cells.ranges):
                ws.unmerge_cells(str(merged_range))
        ws._charts = []
        for r in range(1, ws.max_row + 30):
            for c in range(13, 30):
                try:
                    ws.cell(row=r, column=c).value = None
                    ws.cell(row=r, column=c).fill = PatternFill(fill_type=None)
                    ws.cell(row=r, column=c).border = Border()
                except AttributeError:
                    pass

        header_fill = PatternFill(
            start_color="1F4E78", end_color="1F4E78", fill_type="solid"
        )
        fill_ganjil = PatternFill(
            start_color="FFFFFF", end_color="FFFFFF", fill_type="solid"
        )
        fill_genap = PatternFill(
            start_color="F9FAFB", end_color="F9FAFB", fill_type="solid"
        )
        center_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
        left_align = Alignment(horizontal="left", vertical="center", wrap_text=True)
        thin_border = Border(
            left=Side(style="thin", color="D1D5DB"),
            right=Side(style="thin", color="D1D5DB"),
            top=Side(style="thin", color="D1D5DB"),
            bottom=Side(style="thin", color="D1D5DB"),
        )

        for cell in ws[1][:11]:
            cell.fill = header_fill
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = center_align
            cell.border = thin_border
        for row_idx, row in enumerate(
            ws.iter_rows(min_row=2, max_row=ws.max_row, max_col=11), start=2
        ):
            bg_fill = fill_genap if row_idx % 2 == 0 else fill_ganjil
            for idx, cell in enumerate(row):
                cell.fill = bg_fill
                cell.border = thin_border
                cell.alignment = left_align if idx == 3 else center_align

            # WARNA BINER (Hijau untuk Positif, Merah untuk Negatif)
            emosi = str(row[5].value).lower()
            if "negatif" in emosi:
                row[5].fill = PatternFill(
                    start_color="FFC7CE", end_color="FFC7CE", fill_type="solid"
                )
            elif "positif" in emosi:
                row[5].fill = PatternFill(
                    start_color="C6EFCE", end_color="C6EFCE", fill_type="solid"
                )

        ws.column_dimensions["A"].width = 12
        ws.column_dimensions["B"].width = 30
        ws.column_dimensions["C"].width = 16
        ws.column_dimensions["D"].width = 55
        ws.column_dimensions["E"].width = 10
        ws.column_dimensions["F"].width = 12
        ws.column_dimensions["G"].width = 16
        ws.column_dimensions["H"].width = 10
        ws.column_dimensions["I"].width = 16
        ws.column_dimensions["J"].width = 16
        ws.column_dimensions["K"].width = 14
        data_rows = list(ws.iter_rows(min_row=2, max_col=11, values_only=True))
        data_valid = [r for r in data_rows if r[0] is not None]
        col_offset = 14

        ws.cell(row=2, column=col_offset).value = "📊 PANEL ANALISIS KELAS"
        ws.cell(row=2, column=col_offset).font = Font(bold=True, color="FFFFFF")
        ws.cell(row=2, column=col_offset).fill = header_fill
        ws.merge_cells(
            start_row=2, start_column=col_offset, end_row=2, end_column=col_offset + 2
        )
        ws.cell(row=4, column=col_offset).value = "Total Interaksi:"
        ws.cell(row=4, column=col_offset + 1).value = len(data_valid)
        ws.cell(row=6, column=col_offset).value = "Ranking Mahasiswa Aktif"
        ws.cell(row=6, column=col_offset).fill = PatternFill(
            start_color="E0E7FF", end_color="E0E7FF", fill_type="solid"
        )
        ws.merge_cells(
            start_row=6, start_column=col_offset, end_row=6, end_column=col_offset + 1
        )

        speaker_counts = Counter(
            r[1] for r in data_valid if r[1] and "Tidak dikenal" not in r[1]
        )
        current_row = 7
        
        # PERBAIKAN: Menghapus batasan (5) agar mencetak SEMUA mahasiswa yang berbicara
        for nama, jml in speaker_counts.most_common():
            ws.cell(row=current_row, column=col_offset).value = nama
            ws.cell(row=current_row, column=col_offset + 1).value = jml
            current_row += 1

        chart_row = current_row + 2
        ws.cell(row=chart_row, column=col_offset).value = "Emosi"
        ws.cell(row=chart_row, column=col_offset + 1).value = "Jumlah"
        ws.cell(row=chart_row, column=col_offset).font = ws.cell(
            row=chart_row, column=col_offset + 1
        ).font = Font(bold=True)
        emosi_counts = Counter(r[5] for r in data_valid if r[5])

        # Hanya ambil Positif dan Negatif
        for i, e_label in enumerate(["Positif", "Negatif"], start=1):
            ws.cell(row=chart_row + i, column=col_offset).value = e_label
            ws.cell(row=chart_row + i, column=col_offset + 1).value = emosi_counts.get(
                e_label, 0
            )

        pie = PieChart()
        labels = Reference(
            ws, min_col=col_offset, min_row=chart_row + 1, max_row=chart_row + 2
        )
        data = Reference(
            ws, min_col=col_offset + 1, min_row=chart_row, max_row=chart_row + 2
        )
        pie.add_data(data, titles_from_data=True)
        pie.set_categories(labels)
        pie.title = "Distribusi Emosi"
        ws.add_chart(pie, f"N{chart_row+6}")

        # Auto-fit kolom N dan O menyesuaikan panjang teks/nama mahasiswa
        for col_letter in ["N", "O"]:
            max_length = 0
            for cell in ws[col_letter]:
                if cell.value:
                    max_length = max(max_length, len(str(cell.value)))
            ws.column_dimensions[col_letter].width = (
                max_length + 3
            )  # Ditambah 3 sebagai padding spasi

        wb.save(file_path)

    except PermissionError:
        raise HTTPException(status_code=400, detail="File Excel sedang terbuka di komputer Anda. Harap tutup Microsoft Excel terlebih dahulu sebelum mengunduh!")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memproses file Excel: {str(e)}")

    waktu_skrg = datetime.now().strftime("%d-%b-%Y_%H-%M")
    return FileResponse(
        file_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=f"Laporan_{kelas.replace(' ', '')}_{waktu_skrg}.xlsx",
    )


@app.get("/api/evaluate/{kelas}")
def evaluate_class(kelas: str):
    file_path = f"data/laporan_excel/Laporan_{kelas.replace(' ', '_')}.xlsx"
    if not os.path.exists(file_path):
        return {
            "resume": "<div style='padding:15px; color:#64748b; text-align:center;'><i>Belum ada rekaman untuk dianalisis.</i></div>"
        }
    wb = openpyxl.load_workbook(file_path)
    ws = wb.active
    rows = list(ws.iter_rows(min_row=2, max_col=8, values_only=True))
    transkrip = "".join(
        [f"[{r[0]}] {r[1]} (Emosi: {r[5]}): {r[3]}\n" for r in rows if r[1] and r[3]]
    )
    if len(transkrip) < 10:
        return {
            "resume": "<div style='padding:15px; color:#64748b; text-align:center;'><i>Data interaksi terlalu sedikit.</i></div>"
        }
    prompt = f"Anda Asisten Dosen. Evaluasi transkrip di {kelas}:\n{transkrip}\nBuat evaluasi: 1.Topik Utama 2.Dinamika Emosi 3.Rekomendasi. Gunakan format HTML sederhana (<b>,<ul>,<li>) tanpa tag Markdown."
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=prompt
        )
        return {"resume": response.text}
    except Exception as e:
        return {
            "resume": f"<b style='color:red;'>Gagal menghubungi Gemini API: {str(e)}</b>"
        }


@app.delete("/api/reset/{kelas}")
def reset_kelas(kelas: str):
    file_path = f"data/laporan_excel/Laporan_{kelas.replace(' ', '_')}.xlsx"
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            return {"status": "success", "message": f"Sesi {kelas} berhasil direset."}
        except PermissionError:
            raise HTTPException(status_code=400, detail="File Excel sedang terbuka di komputer. Tutup aplikasi Excel agar bisa direset!")
    
    return {"status": "success", "message": f"Sesi {kelas} sudah dalam keadaan kosong."}


# ==========================================
# RUTING HALAMAN WEB TUGAS AKHIR
# ==========================================
@app.get("/", response_class=HTMLResponse)
def dashboard_page():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/login", response_class=HTMLResponse)
def login_page():
    with open("templates/login.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/register", response_class=HTMLResponse)
def register_page():
    with open("templates/register.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/evaluations", response_class=HTMLResponse)
def evaluations_page():
    with open("templates/evaluations.html", "r", encoding="utf-8") as f:
        return f.read()