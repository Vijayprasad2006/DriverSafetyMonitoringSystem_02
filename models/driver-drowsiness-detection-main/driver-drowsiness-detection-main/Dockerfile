# Container for the browser-camera (WebRTC) app — the deployable entry point.
#
# Local use:
#   docker build -t drowsiness .
#   docker run -p 7860:7860 drowsiness
#   open http://localhost:7860
#
# Hugging Face Spaces (Docker SDK):
#   Push the repo to a HF Space, set HF_TOKEN as a Space secret.
#   HF reads app_port: 7860 from the README.md frontmatter and routes traffic here.
FROM python:3.12-slim

# System libraries OpenCV needs at runtime (same as packages.txt on Streamlit Cloud)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App source + models (the .pt / .dat / .wav assets must be present)
COPY . .

EXPOSE 7860

# WebRTC app uses the client's browser camera, so it works inside a container.
CMD ["streamlit", "run", "app_webrtc.py", \
     "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
