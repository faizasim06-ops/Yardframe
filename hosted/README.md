# Yardframe · Hosted edition

Copyright 2026 Faiz Asim. This release of the hosted application is free software under the GNU Affero General Public License, version 3. See hosted/LICENSE. It comes without warranty. The grant covers this source release and the included football checkpoint. Third-party components retain their licenses. The game footage, site branding and unrelated private repository contents are excluded.

The service runs the full Python analyzer with quality mode and the mini-map enabled. Field maps, ball events, facing and grades require usable evidence. Longer inputs are trimmed in the browser at keyframes. Only the selected play is sent after confirmation. The isolated worker accepts a single MP4 or MOV up to 20 seconds, 64 MiB, 1080p and 60 fps. It processes one video and optionally the first audio stream. The original video frames are retained through 60 fps. The first audio stream is converted to stereo AAC. Save outputs from Export before leaving the page. Temporary sessions close after result retrieval, cancellation or a 25-minute timeout. The optional browser preview uses MediaPipe and never submits the file.

## Run the analyzer

Install FFmpeg with ffprobe, uv and Python 3.11. From the root run the following.

```sh
uv sync
.venv/bin/python scripts/fetch_models.py
.venv/bin/python -m nflclip analyze /path/to/clip.mp4 --quality --minimap -o review.mp4
```

The bundled models/football.pt is a fine-tuned YOLO26n checkpoint with relative training paths. Model tensors are unchanged. scripts/fetch_models.py fetches and verifies the official player and pose checkpoints from https://github.com/ultralytics/assets/releases/tag/v8.4.0. Ultralytics code and models are available under AGPL-3.0 at https://github.com/ultralytics/ultralytics. Inter is distributed under its accompanying OFL. Browser dependency licenses are included in licenses.txt on the site.

To retrain on your own footage, supply a CSV in the format source,split,frame,x,y,width,height with a local basename, train or val, zero-based frame, center coordinates and box size in pixels. Keep train and validation games separate. No original game footage or private labels are included.

```sh
.venv/bin/python scripts/prepare_ball.py sample_clips crops --labels my-labels.csv
.venv/bin/python scripts/train_detector.py crops/data.yaml --task ball --weights models/yolo26n.pt --size 320 --batch 8 --epochs 20
```

## Host the web interface

1. Run hosted/stage.py in a clean checkout with the checkpoints installed. Copy only the contents of .cache/quality/runtime and hosted/install.sh to /vercel in a new isolated Ubuntu sandbox. Run sh install.sh there. Snapshot this clean environment before any media is processed. Never reuse a worker that has received a clip.
2. Use your own Vercel project with OIDC and the Sandbox SDK. Set YARDFRAME_SNAPSHOT for the function to the clean snapshot ID and replace the origin in web/api/quality.js with your own. The endpoint limits starts against the recent sandbox list. These are best-effort limits. Use provider-level spending controls on a metered plan.
3. The static website uses the files in web plus the assets copied by scripts/build_web.py. To use the original precomputed demo, copy analysis.mp4, report.json, card.png, poster.jpg and plays.json from the existing site where authorized. Alternatively replace those assets with your own and update the demo references in web/index.html and web/review.js. The original private report and film library are not required for user uploads. The maintainer build pins that private input and fails closed when it is unavailable.
4. Install browser assets with npm install --prefix .cache/yardframe-tools mediabunny@1.66.8 @mediapipe/tasks-vision@0.10.22-rc.20250304 @fontsource/inter@5.3.2 @fontsource/space-mono@5.3.1 @fontsource/russo-one@5.3.1. Put the Apache 2.0 license at .cache/yardframe-tools/Apache.txt and the model from https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite at .cache/yardframe-tools/person.tflite. Run the assets function in scripts/build_web.py for your staged site. Include the corresponding source archive linked in the footer. Deploy only the assembled web directory to Vercel.
