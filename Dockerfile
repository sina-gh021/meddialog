FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MEDDIALOG_CONTAINER=1 \
    GRADIO_TEMP_DIR=/tmp/meddialog-uploads XDG_CACHE_HOME=/home/meddialog/.cache
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 meddialog
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements.txt
COPY app.py pipeline.py ./
USER meddialog
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:7860/', timeout=3).close()"]
CMD ["python", "app.py"]
