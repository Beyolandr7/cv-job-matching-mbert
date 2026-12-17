# Panduan Deployment Gratis 24/7 (Cloudflare Workers + Hugging Face Spaces)

Arsitektur produksi untuk proyek **Sistem Pencocokan CV & Lowongan Pekerjaan (NER + Siamese mBERT + Cosine Similarity)** dibagi menjadi dua layanan gratis:
1. **Backend (FastAPI + PyTorch + Siamese mBERT):** **Hugging Face Spaces (Gradio SDK, Template Blank, CPU Basic — 2 vCPU, 16 GB RAM, 50 GB Disk)** melalui [app.py](app.py) yang membungkus API FastAPI penuh.
2. **Frontend (Next.js Static Export):** **Cloudflare Workers Static Assets** via Wrangler (`wrangler deploy`).

---

## Bagian 1: Deploy Backend ke Hugging Face Spaces (Gratis — Gradio SDK)

1. Buat **Space** baru di <https://huggingface.co/new-space>:
   - **SDK:** `Gradio` (pilih template **Blank**)
   - **Hardware:** `CPU basic (free)` (16 GB RAM, gratis 24/7 tanpa biaya)
2. Clone repository Space tersebut, lalu salin isi proyek berikut ke dalamnya:
   - `app.py`
   - `requirements.txt`
   - `backend/`
   - `data/dataset_cv_job_matching_3class_1500.csv` dan `data/analysis_history.json`
   - `models/Skripsi_mBERT_Models/best_siamese_mbert_cosine.pt` (atau gunakan Cara B di langkah 4 agar tidak perlu push 681 MB ke Space)
3. Salin blok YAML dari [deploy/huggingface/README_SPACES.md](deploy/huggingface/README_SPACES.md) ke bagian atas `README.md` di Space Anda (`sdk: gradio`, `app_file: app.py`).
4. **Pilih salah satu cara menyediakan bobot model (`best_siamese_mbert_cosine.pt`, ~681 MB):**
   - **Cara A (Git LFS di Space):** jalankan `git lfs track "*.pt"` lalu push `models/Skripsi_mBERT_Models/best_siamese_mbert_cosine.pt`.
   - **Cara B (Hugging Face Model Hub — disarankan agar repo Space ringan):** unggah `best_siamese_mbert_cosine.pt` ke Model Hub repo (misal `<hf-user>/siamese-mbert-cv-matcher`), lalu isi variable `HF_MODEL_REPO_ID=<hf-user>/siamese-mbert-cv-matcher` di pengaturan Space.
5. Buka tab **Settings -> Variables and secrets** pada Space Anda dan atur:
   - **Secret** `SECRET_KEY`: isi string acak panjang untuk penandatanganan JWT Admin.
   - **Secret** `ADMIN_USERNAME` dan `ADMIN_PASSWORD`: ubah kredensial Admin dari bawaan lokal bila perlu.
   - **Variable** `CORS_ORIGINS`: URL frontend Cloudflare Anda (bisa dilengkapi setelah Bagian 2 selesai; bawaan backend sudah mengizinkan pola `https://*.workers.dev`).
6. Tunggu status Space menjadi **Running**, lalu uji di browser pada:
   `https://<hf-username>-<space-name>.hf.space/health`
   Respons harus mengembalikan `{"status":"ok","service":"Job Matching System (mBERT)"}`.

---

## Bagian 2: Deploy Frontend ke Cloudflare Workers Static Assets

1. Masuk ke folder `frontend`:
   ```bash
   cd frontend
   ```
2. Login ke akun Cloudflare Anda melalui Wrangler (hanya sekali):
   ```bash
   npx wrangler login
   ```
   *(Untuk CI atau sesi non-interaktif, atur environment variable `CLOUDFLARE_API_TOKEN`.)*
3. Bangun hasil ekspor statis Next.js sambil menyisipkan URL backend Hugging Face Spaces Anda:
   - **PowerShell (Windows):**
     ```powershell
     $env:NEXT_PUBLIC_API_URL="https://<hf-username>-<space-name>.hf.space/api/v1"
     npm run build
     ```
   - **Bash / macOS / Linux:**
     ```bash
     NEXT_PUBLIC_API_URL="https://<hf-username>-<space-name>.hf.space/api/v1" npm run build
     ```
4. Deploy folder hasil build (`./out`) ke Cloudflare Workers Static Assets:
   ```bash
   npx wrangler deploy
   ```
   Atau sekaligus dalam satu perintah:
   ```bash
   npm run deploy:cf
   ```
5. Buka URL `https://cv-job-matching-mbert.<subdomain>.workers.dev` yang muncul di terminal dan uji alur **Analisis CV**, **Deteksi Entitas NER**, serta **Sign in Mode Admin**.

---

## Catatan Penting Penggunaan Gratis (Tier CPU Basic)

- **Cold start / sleep:** Space gratis Hugging Face akan masuk mode tidur jika tidak ada akses selama ~48 jam. Permintaan pertama setelah tidur membutuhkan waktu ~30–60 detik sampai model mBERT selesai dimuat ulang ke memori.
- **Penyimpanan `retraining` & riwayat:** File `analysis_history.json`, CSV, dan `.pt` di dalam container bersifat sementara jika Space melakukan *rebuild* atau *restart*. Untuk uji coba validasi atau demo dosen hal ini normal; jika ingin penyimpanan permanen saat *retraining*, aktifkan *Persistent Storage* pada Space atau pindahkan penyimpanan riwayat ke database eksternal.
