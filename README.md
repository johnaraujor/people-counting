# people-counting

Count people in a video with **pretrained** YOLO weights and **ByteTrack**. No training, no
dataset, no labelling — clone it and run it.

You get **in/out counts** across a line you draw yourself, an optional **zone** that reports how
many people entered it and how long they stayed, and a **footfall heatmap** of where the crowd
actually walked. Runs on CPU; with an NVIDIA GPU it runs several times faster.

```
┌──────────┐   ┌─────────────────┐   ┌──────────────┐   ┌──────────────────────────┐
│  video   │──▶│ YOLO11 detector │──▶│  ByteTrack   │──▶│ line in/out · zone dwell │──▶ mp4 + heatmap
│ / stream │   │ (person class)  │   │ (stable ids) │   │ heatmap · occupancy csv  │    + csv
└──────────┘   └─────────────────┘   └──────────────┘   └──────────────────────────┘
```

---

## Features

- **Zero training.** COCO-pretrained YOLO11 already detects `person`.
- **Draw the line on the actual video.** The web UI shows a real frame and lets you drag the two
  endpoints into place — no guessing coordinates, no trial runs.
- **Direction-aware counting.** An arrow on the overlay shows which way counts as `in`, so the
  numbers are never ambiguous. One checkbox flips it.
- **Zones with dwell time.** Draw a polygon and get visitors, peak occupancy, and median/mean/max
  time spent inside.
- **Footfall heatmap** rendered over a still from the clip, so you can see the desire lines.
- **CPU or GPU** from the same Dockerfile — one build argument switches the torch wheels.
- **CSV exports**: per-frame detections and a per-frame occupancy timeline.
- Works on files, RTSP/HTTP streams and webcams.

### Why the feet, not the box centre

Every geometric decision — which side of the line someone is on, whether they are inside a zone,
where the heatmap gets a hit — uses the **bottom-centre of the bounding box**, the point where the
person meets the ground. Using the box centre puts a tall person "over" a line while their feet
are still well short of it, and smears the heatmap up walls. The overlay draws a small dot at that
point so you can see exactly what is being measured.

---

## Demo

![People counted with line, zone and trails](docs/demo_counting.jpg)

*Boxes carry a persistent id, a dot at the feet and a trail. The blue line counts crossings in the
direction of the arrow; the orange polygon is a zone reporting live occupancy. The HUD tracks
in/out, unique ids, peak concurrent and processing speed.*

![Footfall heatmap](docs/demo_heatmap.jpg)

*The same clip as a footfall heatmap — accumulated foot positions blurred and colourised over a
still frame. The hot band is the walking route past the tram stop.*

---

## Quick start

Nothing but Docker required; Python, torch, ffmpeg and the model weights all live in the image.

```bash
git clone https://github.com/yelaman1x9/people-counting.git
cd people-counting

docker compose build                      # first build downloads torch, takes a few minutes
python scripts/download_samples.py        # two sample clips into ./data (optional)
docker compose up                         # web UI on http://localhost:8000
```

Open **<http://localhost:8000>**, drop in a video (or click a sample), drag the line where you
want it, and hit **Run counting**.

### With an NVIDIA GPU

```bash
docker compose --profile gpu up web-gpu
```

That builds against the CUDA wheels and passes the GPU through. Requires a recent NVIDIA driver
and the NVIDIA Container Toolkit. The badge in the top right of the UI tells you which device the
server actually got.

The GPU image is much larger (~12 GB vs ~2.9 GB) because the CUDA wheels bundle their own CUDA
runtime — that is also why the base image does not need to be a CUDA image.

### Command line

```bash
# CPU
docker compose run --rm cli --source=data/crowd_street.mp4 --heatmap=output/heatmap.jpg

# GPU, with a zone
docker run --rm --gpus all \
  -v "$(pwd)/data:/app/data" -v "$(pwd)/output:/app/output" \
  people-counting:gpu python src/track.py \
    --source=data/crowd_street.mp4 \
    --zone="entrance:0.30,0.45 0.72,0.45 0.85,0.98 0.15,0.98" \
    --heatmap=output/heatmap.jpg --timeline=output/occupancy.csv
```

On Windows PowerShell, replace `$(pwd)` with `${PWD}`.

---

## Quick start (local Python, no Docker)

Python 3.10+, plus `ffmpeg` on `PATH` for browser-playable output.

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate

# CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# ...or GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
python scripts/download_samples.py

uvicorn webapp:app --app-dir src --host 0.0.0.0 --port 8000   # web UI
python src/track.py --source data/crowd_street.mp4            # or CLI
```

Weights (`yolo11n.pt`, ~5 MB) download automatically on the first run.

---

## Demo clips

Two free Pexels clips, both static-camera and both good showcases for different reasons.

| Clip | Scene | What it demonstrates |
|---|---|---|
| [`crowd_street.mp4`](https://www.pexels.com/video/crowd-of-people-walking-on-the-streets-5021553/) (15 s) | Tram stop, people walking toward the camera | A wide range of person sizes in one frame, from full-height in the foreground to a few pixels at the horizon. Good for zones and dwell time, because people linger near the stop. |
| [`street_walk.mp4`](https://www.pexels.com/video/people-walking-on-the-street-3552510/) (24 s) | Pedestrians crossing a plaza left to right | Clean lateral movement across the frame — the easiest case to verify an in/out count by eye, and it produces a very legible heatmap. |

`python scripts/download_samples.py` puts both in `data/`. Licence:
[Pexels licence](https://www.pexels.com/license/) — free to use, no attribution required.

---

## CLI reference

```bash
python src/track.py --help
```

| Flag | Default | What it does |
|---|---|---|
| `--source` | `data/crowd_street.mp4` | Video file, stream URL, or webcam index (`0`). |
| `--output` | `output/counted.mp4` | Annotated video path. `none` disables writing. |
| `--model` | `yolo11n.pt` | Any Ultralytics checkpoint: `yolo11n/s/m/l/x.pt`, … |
| `--tracker` | `bytetrack.yaml` | Or `botsort.yaml` (slower, better through occlusions). |
| `--conf` | `0.3` | Detection confidence threshold. |
| `--iou` | `0.5` | NMS IoU threshold. |
| `--imgsz` | `640` | Inference resolution. Raise it for small, distant people. |
| `--device` | auto | Empty picks a GPU when one is present. `cpu` or `0` to force. |
| `--line` | `0.05,0.65,0.95,0.65` | Counting line `x1,y1,x2,y2`. Values ≤ 1 are fractions of the frame. |
| `--no-line` | off | Disable line counting. |
| `--flip` | off | Swap which side counts as `in`. |
| `--zone` | — | Polygon as `name:x1,y1 x2,y2 x3,y3 …`. Repeatable for several zones. |
| `--heatmap` | — | Write a footfall heatmap image here. |
| `--timeline` | — | Write per-frame occupancy to this CSV. |
| `--csv` | — | Write per-frame detections to this CSV. |
| `--no-trails` / `--trail-length` | on / `40` | Motion trail behaviour. |
| `--vid-stride` | `1` | Process every Nth frame (output FPS is adjusted to match). |
| `--max-frames` | `0` | Stop after N frames — handy for a quick smoke test. |
| `--codec` | `mp4v` | Writer FourCC. |
| `--show` | off | Live preview window (needs a display; `q` quits). |

### Examples

```bash
# Doorway counter: a short vertical line where people actually walk through
python src/track.py --source data/crowd_street.mp4 --line 0.45,0.55,0.45,0.95 --flip

# Two zones at once
python src/track.py --source data/crowd_street.mp4 \
  --zone "platform:0.05,0.5 0.45,0.5 0.45,0.95 0.05,0.95" \
  --zone "exit:0.55,0.5 0.95,0.5 0.95,0.95 0.55,0.95"

# Heatmap only, fast: no video out, skip frames
python src/track.py --source data/street_walk.mp4 --output none \
  --heatmap output/heat.jpg --vid-stride 3

# Small distant people: bigger inference size, lower threshold
python src/track.py --source data/crowd_street.mp4 --imgsz 1280 --conf 0.2
```

### Placing the line and zone

Coordinates are fractions of the frame, so `0.5,0.0,0.5,1.0` is a vertical line down the middle
regardless of resolution. Two rules that matter more than the exact numbers:

- **Put the line where people are big.** Near the horizon a person is a handful of pixels; tracks
  there flicker and crossings get missed or double-counted. Low in the frame is almost always
  better — that is why the default sits at 65 % height.
- **Zones are polygons on the ground.** Trace the floor area, not the space people's heads occupy.

The web UI does both of these on a real frame from your video, which is far quicker than guessing.

---

## HTTP API

The UI is a thin client over a JSON API. Interactive docs at `/api/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /api/config` | Samples, models, upload limit, and whether a GPU was found. |
| `POST /api/sources` | Multipart `file` **or** `sample`. Returns id, geometry and a preview URL. |
| `GET /api/sources/{id}/preview` | A JPEG frame to draw the line and zone on. |
| `POST /api/jobs` | JSON: `source_id` plus settings. Returns `{"job_id": …}`. |
| `GET /api/jobs/{id}` | `status`, `progress`, `stage`, `fps`, `present`, `stats`. |
| `POST /api/jobs/{id}/cancel` | Stop a running job. |
| `GET /api/jobs/{id}/video` | Annotated H.264 MP4. |
| `GET /api/jobs/{id}/heatmap` | Footfall heatmap JPEG. |
| `GET /api/jobs/{id}/csv` · `/timeline` | Per-frame detections · per-frame occupancy. |

Registering the source separately from running the job is what makes the draw-on-a-frame flow
possible: the upload happens once, then you can re-run with a different line as often as you like
without sending the file again.

```bash
SRC=$(curl -s -F sample=crowd_street.mp4 localhost:8000/api/sources | jq -r .id)
JOB=$(curl -s -H 'Content-Type: application/json' \
  -d "{\"source_id\":\"$SRC\",\"line\":[0.05,0.65,0.95,0.65],\"max_seconds\":10}" \
  localhost:8000/api/jobs | jq -r .job_id)
curl -s localhost:8000/api/jobs/$JOB | jq
```

Jobs run one at a time — inference saturates the device, and running several at once just makes
all of them slower.

---

## Output

**Video** — each person carries `#id confidence`, a colour unique to their id, a dot at their feet
and a trail. The counting line flashes white on a crossing. Zones are shaded and labelled with
live occupancy. The HUD reports in/out, unique ids, peak concurrent, and processing speed.

**Heatmap** — accumulated foot positions, blurred, colourised and blended over a still frame, with
a legend.

**Console** — a summary at the end:

```
Done in 20.1s (445 frames, 22.2 fps)
Device         : cuda:0 (NVIDIA GeForce RTX 2060 SUPER)
Unique people  : 109
Peak at once   : 18
Line crossings : in 14, out 15, net -1
Zone 'walkway': 75 visitors, peak 10, dwell mean 0.6s / median 0.2s / max 7.3s
```

**`--csv`** — `frame, track_id, confidence, x1, y1, x2, y2, foot_x, foot_y`.
**`--timeline`** — `frame, seconds, present, in, out` plus one column per zone. Feed it straight
into a spreadsheet to plot occupancy over time.

> **Which numbers to trust.** `In / out` is the reliable one: a crossing only fires when a track
> passes between the two endpoints. `Unique people` counts every id the tracker ever created, so
> occlusions, re-entries and distant flicker inflate it — read it as an upper bound, not a
> headcount. `Peak at once` is a good sanity check on both.

---

## Measured

Same clip (`crowd_street.mp4`, 445 frames of 1920×1080), same settings, annotated video written
in both cases. CPU is an Intel i5-11400F (6 cores), GPU an RTX 2060 SUPER (8 GB).

| Configuration | CPU | GPU | Speed-up |
|---|---|---|---|
| `yolo11n` @ 640 (default) | 14.9 fps | 25.9 fps | 1.7× |
| `yolo11s` @ 1280 | 3.9 fps | 22.4 fps | **5.7×** |

**The default config is not GPU-bound.** With the nano model at 640 px, inference is cheap enough
that decoding, drawing and encoding dominate — a GPU only buys 1.7×. The GPU earns its keep when
you ask for accuracy: at `yolo11s` and 1280 px the CPU collapses to 3.9 fps while the GPU barely
notices (25.9 → 22.4). If you have a GPU, spend it on a bigger model and a higher `--imgsz`
rather than expecting the default to fly.

CPU and GPU produce **identical counts** on this clip (in 14, out 15, 109 unique ids, peak 18),
so switching devices is a pure speed decision.

For reference, `street_walk.mp4` (712 frames) runs in 27.6 s on the GPU at defaults: 9 in, 2 out,
151 unique ids, peak 14 at once.

> **Reading dwell time on a through-route.** In these clips the median dwell is a fraction of a
> second, because most people simply walk across the zone without stopping. That is the correct
> answer, not a bug — the interesting number in that situation is `max_dwell` (7.3 s here), which
> picks out the people who actually lingered. Median dwell becomes meaningful for zones people
> stand in, like a queue or a shop entrance.

---

## Project structure

```
people-counting/
├── src/
│   ├── pipeline.py     # the counting pipeline, shared by CLI and web app
│   ├── track.py        # CLI wrapper
│   ├── webapp.py       # FastAPI: sources, job queue, progress, results
│   ├── counting.py     # line crossing (in/out) and zones (occupancy + dwell)
│   ├── heatmap.py      # footfall accumulator and renderer
│   ├── drawing.py      # boxes, ids, trails, line, zones, HUD
│   └── static/
│       └── index.html  # the whole UI, no build step
├── scripts/
│   └── download_samples.py
├── data/               # input videos (gitignored)
├── output/             # results and web jobs (gitignored)
├── Dockerfile          # CPU by default, CUDA via --build-arg TORCH_INDEX
├── docker-compose.yml
└── requirements.txt
```

## How it works

1. **Detection.** YOLO11 runs on each frame, keeping only COCO class 0 (`person`).
2. **Association.** ByteTrack matches this frame's boxes to existing tracks using IoU and
   Kalman-predicted positions, including low-confidence boxes a naive tracker would discard.
   `persist=True` keeps tracker state alive between calls.
3. **Counting.** Each track's foot point is tested against the line with a signed cross product.
   When the sign flips *and* the crossing lands between the endpoints, it counts — `in` or `out`
   depending on the direction of the flip.
4. **Zones.** `cv2.pointPolygonTest` on the same foot point. Entry frames are remembered so dwell
   time can be banked when someone leaves (and at end of video for anyone still inside).
5. **Encoding.** OpenCV writes `mp4v`, then ffmpeg re-encodes to H.264 / `yuv420p` with
   `+faststart` so the browser can stream it.

## Limitations

- Dense crowds are hard. When people overlap heavily the detector merges or drops them and ids
  churn; counts drift upward. A higher `--imgsz` and `botsort.yaml` help, at a cost in speed.
- No re-identification: someone who leaves the frame and returns gets a new id.
- Dwell time is measured in processed frames, so `--vid-stride` coarsens its resolution.
- Counts depend on where the line sits — see *Placing the line and zone*.
- The web app keeps job state in memory, so a restart forgets past jobs (files remain in
  `output/web/`). It is a demo, not a multi-tenant service — put it behind auth before exposing it.

## Licence

MIT — see [LICENSE](LICENSE). Sample clips are from Pexels under the
[Pexels licence](https://www.pexels.com/license/). Model weights and Ultralytics are
[AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE); check their terms before
using this commercially.
