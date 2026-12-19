# Yardframe

**How much can you measure from a football broadcast?** Yardframe tracks players and the ball, maps the field, and turns a play into annotated video and a frame-by-frame JSON report.

[**Open the live demo**](https://yardframe-xi.vercel.app/) · [Inspect the sample data](examples/two-throws.json) · [See the mobile view](docs/mobile.png) · [Run locally](#run-locally)

[![Yardframe showing the Cowboys–Seahawks play, a field map, pre-snap estimate, player grades and event timeline](docs/desktop.png)](https://yardframe-xi.vercel.app/)

## Two throws in 19 seconds

In the demo, select **Release** to jump to the frame where Yardframe estimates the ball left the quarterback’s hand. Switch shots to compare the two throws.

| Cowboys–Seahawks | Snap frame | Release frame | Time to throw | Receiver separation at catch |
|:---|---:|---:|---:|---:|
| Shot 02 | 51 | 123 | **2.40 s** | Unavailable |
| Shot 03 | 376 | 416 | **1.33 s** | 6.21 yd |

The first throw shows why timing and distance need separate checks. Yardframe can timestamp the catch, but it lacks a reliable measurement of the gap to the nearest visible defender at that frame. The report leaves that field out. Recording a zero would imply the defender was right on the receiver.

Try the calculation with Python 3.11. The [example script](examples/throws.py) uses only the standard library. It subtracts the snap timestamp from the inferred release timestamp and checks the result against the exported metric.

```sh
git clone https://github.com/faizasim06-ops/Yardframe.git
cd Yardframe
python3 examples/throws.py
```

## How it works

| Stage | What happens | Code |
|---|---|---|
| Read the film | Decode frame timestamps and split the video at camera cuts. | [Ingest](nflclip/ingest) |
| Track movement | Detect people with YOLO, account for camera motion and link detections within each shot. | [Detection](nflclip/detect) · [Tracking](nflclip/track) |
| Map the field | Use yard lines and field markings to estimate a transform from pixels to yards. | [Geometry](nflclip/field) |
| Identify events | Combine a fine-tuned football detector, motion and player proximity to estimate the snap, release and catch. | [Ball and events](nflclip/ball) |
| Measure the play | Calculate timing and spacing, estimate quarterback facing from pose and score visible roles. | [Metrics](nflclip/metrics) · [Reads](nflclip/reads) · [Grading](nflclip/grading) |
| Review results | Draw the mini-map and overlays, verify the encoded video and export the report. | [Pipeline](nflclip/pipeline.py) · [Rendering](nflclip/render) |

### Reading the estimates

- Both releases in the demo are inferred. Event records include a frame index, timestamp, confidence score and supporting evidence.
- A broadcast can leave defenders off screen. Separation uses the nearest visible defender whose position and team can be established. Tracking IDs can change after occlusions or cuts.
- Quarterback facing is a pose estimate. Eye movements and the intended target cannot be established from that alone.
- Confidence scores describe the strength of the evidence. The [grading rules](nflclip/config/grading.yaml) are experimental and the two plays above are examples, not an accuracy benchmark.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and FFmpeg with `ffprobe`. From the repository root, run the commands below with a short, wide shot you have permission to process.

```sh
uv sync --locked --no-dev --python 3.11
uv run --no-sync python scripts/fetch_models.py
uv run --no-sync python -m nflclip analyze clip.mp4 --quality --minimap -o review.mp4
```

The [football checkpoint](models/football.pt) is included. The fetch script downloads the player and pose weights and verifies their SHA-256 digests. Check the command output for the annotated video, JSON report and play card. You can adjust detection and measurement thresholds in [pipeline.yaml](nflclip/config/pipeline.yaml).

## Web app

Choose **Analyze clip → Full analysis** in the [web app](https://yardframe-xi.vercel.app/). Longer MP4 or MOV files open in a local clip selector. Choose up to 20 seconds, 64 MiB, 1080p and 60 fps. Only the selected play is submitted when you click **Upload & analyze**. Download your results before leaving the page.

The [browser client](web) sends video to a temporary [Python worker](hosted/worker.py) in a Vercel Sandbox. **On-device preview** runs a lighter people tracker locally. See the [hosting and training guide](hosted/README.md) for the model sources, deployment requirements and instructions for using your own footage.

## Credits and license

Built by **Faiz Asim**. I used an AI coding assistant to help implement the pipeline, debug tracking errors and test the web app. At runtime, the vision models produce observations and Python code turns them into measurements.

The application and bundled football checkpoint are available under [AGPL-3.0](LICENSE). Third-party models and fonts retain their respective licenses. The screenshots illustrate the interface. Game footage, team marks and site branding are excluded from the software license.
