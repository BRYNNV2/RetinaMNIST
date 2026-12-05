FROM python:3.11-slim

WORKDIR /app

# Install lightweight CPU TensorFlow & web server dependencies for cloud deployment
COPY requirements.txt .
RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.30.0" \
    "python-multipart>=0.0.9" \
    "pillow>=10.0.0" \
    "numpy>=1.26.0" \
    "opencv-python-headless>=4.10.0" \
    "tensorflow-cpu>=2.16.0"

COPY app.py .
COPY static ./static
# Copy the trained Keras model(s) if present in the build context
COPY mobilenetv2_*.keras ./

ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
