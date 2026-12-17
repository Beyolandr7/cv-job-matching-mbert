---
title: CV Job Matching mBERT API
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.16.0
app_file: app.py
pinned: false
---

# CV - Job Matching Backend (NER + Siamese mBERT + Cosine Similarity)

Salin blok YAML (`---` sampai `---`) di bagian paling atas file ini ke `README.md` pada Hugging Face Space Anda (SDK **Gradio**, template **Blank**, gratis **CPU Basic 16 GB RAM**) sebelum *push*.

## Environment Variables yang Disarankan (Space Settings -> Variables & Secrets)
- `SECRET_KEY`: kunci rahasia acak untuk token JWT Admin (wajib diganti di produksi)
- `ADMIN_USERNAME`: username login mode Admin (default: `admin`)
- `ADMIN_PASSWORD`: password login mode Admin (disarankan diganti lewat Secrets)
- `CORS_ORIGINS`: URL frontend Cloudflare Workers Anda, misal `https://cv-job-matching-mbert.<subdomain>.workers.dev`
- `HF_MODEL_REPO_ID`: opsional, jika bobot `best_siamese_mbert_cosine.pt` (681 MB) disimpan di Hugging Face Model Hub terpisah daripada Git LFS Space (misal `username/siamese-mbert-cv-matcher`)
- `HF_TOKEN`: opsional, token read Hugging Face jika Model Hub repo Anda berstatus *private*
