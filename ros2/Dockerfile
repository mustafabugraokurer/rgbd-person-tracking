FROM ros:humble-ros-base
# Torch-free runtime: onnxruntime (CPU in this container) + OpenCV + SciPy.
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip python3-scipy \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir "numpy<2" "opencv-python-headless<4.11" "onnxruntime<1.20"
