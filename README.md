# Klasifikasi Genre Musik FMA-Small Berbasis Log-Mel Spectrogram (Fine-Tuning MobileNetV2)

Repositori proyek **Tugas 2 Mata Kuliah Deep Learning** (Program Studi Teknologi Informasi, Universitas Udayana): sistem klasifikasi **8 genre musik** (*Electronic*, *Experimental*, *Folk*, *Hip-Hop*, *Instrumental*, *International*, *Pop*, dan *Rock*) menggunakan *Log-Mel Spectrogram* dan strategi *Progressive Fine-Tuning* pada arsitektur ringkas **MobileNetV2**, lengkap dengan layanan **REST API (FastAPI)** untuk inferensi mandiri.

---

## Ringkasan Performa Model (`Test Set` — 799 Trek)

| Model | Akurasi Uji (%) | Macro F1 | Pop F1 | Keterangan |
| :--- | :---: | :---: | :---: | :--- |
| `MobileNetV2 Baseline` (*frozen*) | 54,44 | 0,5345 | 0,2236 | Pembanding awal |
| `MobileNetV2 Opt v2` (10 segmen) | 67,58 | 0,6707 | 0,3636 | Model tunggal efisien (~10 MB) |
| `Opt v2 + Kalibrasi Pop (α = 1,20)` | 67,33 | 0,6733 | **0,3868** | Sensitivitas kelas *Pop* tertinggi |
| `MobileNetV2 Opt v6` (19 segmen overlap 50%) | 66,71 | 0,6618 | 0,3279 | Kuat di *Hip-Hop* & *Experimental* |
| **`Soft-Voting Ensemble` (`Opt v6` + `Opt v2`)** | **68,34** | **0,6773** | 0,3370 | **Akurasi puncak** (bobot 0,6 / 0,4) |

---

## Struktur Repositori

```text
.
├── app.py                              # Layanan FastAPI (/health, /predict, /docs)
├── inference.py                        # Prapemrosesan Log-Mel, Z-Score & inferensi PyTorch
├── requirements.txt                    # Daftar dependensi Python
├── Tugas_2_Deep_Learning.ipynb         # Notebook pelatihan, eksperimen, dan evaluasi model
├── models/
│   ├── best_mobilenetv2_opt.pt         # Bobot MobileNetV2 Opt v2 (~10 MB)
│   ├── best_mobilenetv2_v6_overlap.pt  # Bobot MobileNetV2 Opt v6 (~10 MB)
│   └── config.json                     # Daftar kelas, statistik Z-Score train, dan parameter
├── samples/                            # 8 lagu uji (1 per genre dari Test Set) untuk demo API
│   ├── electronic_110108.mp3
│   ├── experimental_128799.mp3
│   ├── folk_148187.mp3
│   ├── hip_hop_078848.mp3
│   ├── instrumental_125621.mp3
│   ├── international_027197.mp3
│   ├── pop_132792.mp3
│   └── rock_121813.mp3
├── .gitignore
└── README.md
```

---

## Cara Instalasi & Menjalankan API secara Lokal

### 1. Siapkan Lingkungan Python (Disarankan Python 3.10 – 3.12)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Jalankan Server FastAPI
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```
Setelah berjalan, buka dokumentasi interaktif Swagger UI di browser:
- `http://127.0.0.1:8000/docs`

---

## Dokumentasi Endpoint API

### 1. Cek Status Model — `GET /health`
Memastikan bobot model dan daftar kelas termuat dengan benar.

### 2. Prediksi Genre Audio — `POST /predict`
Menerima berkas audio (`.mp3`, `.wav`, `.ogg`, `.flac`, `.m4a`) melalui `multipart/form-data` dengan field **`file`** dan parameter opsional **`mode`**:
- `ensemble` *(default)*: Soft-Voting Ensemble (`0,6 × Opt v6 + 0,4 × Opt v2`)
- `opt_v2`: Model tunggal `Opt v2` (10 segmen standar, paling cepat)
- `opt_v2_calibrated`: `Opt v2` dengan pengali kalibrasi `Pop` ($\alpha = 1{,}20$)
- `opt_v6`: Model `Opt v6` (19 segmen *overlap* 50%)

#### Contoh Uji via `curl` (Menggunakan Berkas di `samples/`)
```bash
curl -X POST "http://127.0.0.1:8000/predict?mode=ensemble" \
  -F "file=@samples/rock_121813.mp3"
```

#### Contoh Uji via Postman
1. Buat request baru bertipe **POST** ke `http://127.0.0.1:8000/predict` *(atau tambahkan Query Param `mode=ensemble`)*.
2. Buka tab **Body** $\rightarrow$ pilih **form-data**.
3. Isi Key **`file`**, ubah tipenya dari `Text` menjadi **`File`**, lalu pilih salah satu berkas audio di folder `samples/` (misalnya `samples/hip_hop_078848.mp3`).
4. Klik **Send**.

#### Contoh Respons JSON
```json
{
  "predicted_genre": "Hip-Hop",
  "confidence": 0.9142,
  "mode": "ensemble",
  "device": "cpu",
  "probabilities": {
    "Hip-Hop": 0.9142,
    "Electronic": 0.0418,
    "Pop": 0.0185,
    "Rock": 0.0102,
    "International": 0.0074,
    "Experimental": 0.0041,
    "Folk": 0.0023,
    "Instrumental": 0.0015
  },
  "timing_ms": {
    "preprocessing": 420.15,
    "inference": 185.4,
    "total": 605.55
  },
  "filename": "000002.mp3"
}
```
