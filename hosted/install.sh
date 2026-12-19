#!/bin/sh
# In a clean Ubuntu Vercel Sandbox with uv, at /vercel.
set -eu
sudo apt-get update -qq
sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg
uv venv --python 3.11 /vercel/env
export VIRTUAL_ENV=/vercel/env
uv pip install --no-cache --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
uv pip install --no-cache av==16.1.0 numpy==2.2.6 scipy==1.16.3 ultralytics==8.4.123 opencv-python==4.12.0.88 pillow==12.1.1 pydantic==2.12.5 pyyaml==6.0.3 tqdm==4.67.3
uv pip uninstall opencv-python
uv pip install --no-cache opencv-python-headless==4.12.0.88
