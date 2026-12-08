# Klasifikasi Genre Musik (MobileNetV2 + FastAPI)

Repositori ini berisi notebook pelatihan model (`Tugas_2_Deep_Learning.ipynb`), bobot terlatih (`models/`), sampel audio uji (`samples/`), dan REST API (`app.py`, `inference.py`) untuk klasifikasi 8 genre musik.

## Instalasi

Pastikan menggunakan **Python 3.10 – 3.12**, lalu instal seluruh dependensi:

```bash
pip install -r requirements.txt
```

## Menjalankan Model & Server API

Model terlatih (`Opt v2` dan `Opt v6` di `models/`) dimuat langsung melalui server API. Jalankan dari root folder proyek:

**Windows:**
```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

**macOS:**
```bash
python3 -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Pengujian via Postman

### 1. Cek Status Model (`GET /health`)
- Method: **`GET`**
- URL: `http://127.0.0.1:8000/health`

### 2. Prediksi Genre (`POST /predict`)
- Method: **`POST`**
- URL: `http://127.0.0.1:8000/predict?mode=ensemble`
- Parameter `mode` yang tersedia:
  - `ensemble` *(default, Soft-Voting `0.6 × Opt v6 + 0.4 × Opt v2`)*
  - `opt_v2` *(model tunggal 10 segmen standar)*
  - `opt_v2_calibrated` *(`Opt v2` dengan kalibrasi kelas Pop `1.20`)*
  - `opt_v6` *(model tunggal 19 segmen overlap 50%)*
- Pada tab **Body**, pilih **`form-data`**.
- Isi **Key** dengan `file`, ubah tipenya dari `Text` menjadi **`File`**, lalu pada kolom **Value** pilih salah satu lagu di folder `samples/` (misalnya `samples/electronic_110108.mp3`). Format yang didukung: `.mp3`, `.wav`, `.ogg`, `.flac`, dan `.m4a`.
- Klik **Send**.

Contoh respons JSON (`200 OK`):
```json
{
  "predicted_genre": "Electronic",
  "confidence": 0.8695,
  "mode": "ensemble",
  "device": "cpu",
  "probabilities": {
    "Electronic": 0.8695,
    "Experimental": 0.073,
    "Rock": 0.0172,
    "Pop": 0.0106,
    "International": 0.0087,
    "Hip-Hop": 0.0086,
    "Instrumental": 0.0078,
    "Folk": 0.0046
  },
  "timing_ms": {
    "preprocessing": 3172.99,
    "inference": 630.9,
    "total": 3803.89
  },
  "filename": "electronic_110108.mp3"
}
```

## Pengujian via `curl`

### Windows (PowerShell)
Gunakan `curl.exe` agar tidak bentrok dengan alias `Invoke-WebRequest` di PowerShell:
```powershell
curl.exe http://127.0.0.1:8000/health
curl.exe -X POST "http://127.0.0.1:8000/predict?mode=ensemble" -F "file=@samples/electronic_110108.mp3"
```

### macOS / Git Bash / CMD
```bash
curl http://127.0.0.1:8000/health
curl -X POST "http://127.0.0.1:8000/predict?mode=ensemble" -F "file=@samples/electronic_110108.mp3"
```

Untuk mengganti mode inferensi (`opt_v2`, `opt_v2_calibrated`, atau `opt_v6`), cukup ubah nilai query `mode`:
```bash
curl -X POST "http://127.0.0.1:8000/predict?mode=opt_v2" -F "file=@samples/hip_hop_078848.mp3"
curl -X POST "http://127.0.0.1:8000/predict?mode=opt_v2_calibrated" -F "file=@samples/pop_132792.mp3"
curl -X POST "http://127.0.0.1:8000/predict?mode=opt_v6" -F "file=@samples/rock_121813.mp3"
```
