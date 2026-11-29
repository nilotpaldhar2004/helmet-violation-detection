FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip and install CPU PyTorch + ONNX Runtime
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir onnx onnxruntime

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV YOLO_CONFIG_DIR=/tmp/Ultralytics \
    DB_PATH=/app/data/events.db \
    RESULTS_DIR=/app/data/results

# Pre-download yolo11n.pt and export both models to ONNX during image build
RUN python -c "\
from ultralytics import YOLO; \
m1 = YOLO('models/best.pt'); \
m1.export(format='onnx', imgsz=640, simplify=True); \
m2 = YOLO('yolo11n.pt'); \
m2.export(format='onnx', imgsz=416, simplify=True); \
import shutil; \
shutil.move('yolo11n.pt', 'models/yolo11n.pt'); \
shutil.move('yolo11n.onnx', 'models/yolo11n.onnx')"

RUN mkdir -p /app/data/results/snapshots && chmod -R 777 /app

EXPOSE 7860

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "7860"]
