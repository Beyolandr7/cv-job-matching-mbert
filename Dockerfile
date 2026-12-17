FROM python:3.11-slim

WORKDIR /app

# Create non-root user UID 1000 as required by Hugging Face Spaces
RUN useradd -m -u 1000 user && \
    mkdir -p /app/data /app/models/Skripsi_mBERT_Models /app/.cache/huggingface && \
    chown -R user:user /app

# Copy requirements first for better Docker layer caching
COPY backend/requirements.txt /app/backend/requirements.txt

# Install CPU-only PyTorch first to avoid ~2.5 GB CUDA libraries on free CPU Spaces
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0" && \
    pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy backend source and runtime dataset/model files
COPY --chown=user:user backend /app/backend
COPY --chown=user:user data/dataset_cv_job_matching_3class_1500.csv /app/data/dataset_cv_job_matching_3class_1500.csv
COPY --chown=user:user data/analysis_history.json /app/data/analysis_history.json
COPY --chown=user:user models/Skripsi_mBERT_Models /app/models/Skripsi_mBERT_Models

USER user

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    PORT=7860 \
    UVICORN_RELOAD=false \
    HF_HOME=/app/.cache/huggingface \
    PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["uvicorn", "main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "7860"]
