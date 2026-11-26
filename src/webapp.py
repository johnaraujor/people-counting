"""Web UI for people counting.

Upload a video, place the counting line and zone on a real frame from it, then run.

    uvicorn webapp:app --host 0.0.0.0 --port 8000 --app-dir src
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from pipeline import ConfigError, Progress, TrackingConfig, track_video

LOG = logging.getLogger("people-counting.web")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = Path(os.getenv("PC_DATA_DIR", BASE_DIR.parent / "data"))
WORK_DIR = Path(os.getenv("PC_WORK_DIR", BASE_DIR.parent / "output" / "web"))
SOURCES_DIR = WORK_DIR / "sources"
JOBS_DIR = WORK_DIR / "jobs"

MAX_UPLOAD_MB = int(os.getenv("PC_MAX_UPLOAD_MB", "300"))
MAX_KEPT_JOBS = int(os.getenv("PC_MAX_KEPT_JOBS", "20"))
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
ALLOWED_MODELS = {"yolo11n.pt", "yolo11s.pt"}
ALLOWED_TRACKERS = {"bytetrack.yaml", "botsort.yaml"}
ALLOWED_IMGSZ = {320, 480, 640, 960, 1280}

# One job at a time: inference saturates the device, and running several at once
# just makes every one of them slower.
WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="counting")


@dataclass
class Source:
    id: str
    name: str
    path: str
    width: int
    height: int
    fps: float
    frames: int
    created: float = field(default_factory=time.time)

    @property
    def is_live(self) -> bool:
        return self.frames <= 0 or self.path.startswith(("rtsp://", "http://", "https://")) or self.path.isdigit()

    @property
    def duration(self) -> float:
        return self.frames / self.fps if (self.fps and self.frames > 0) else 0.0

    def public(self) -> dict:
        data = asdict(self)
        data.pop("path")
        data["is_live"] = self.is_live
        data["duration"] = round(self.duration, 1)
        data["preview"] = f"/api/sources/{self.id}/preview"
        return data


@dataclass
class Job:
    id: str
    name: str
    status: str = "queued"          # queued | running | done | error | cancelled
    progress: float = 0.0           # 0..1, or -1 when the length is unknown
    stage: str = "Queued"
    fps: float = 0.0
    present: int = 0
    inside: int = 0
    outside: int = 0
    unique: int = 0
    created: float = field(default_factory=time.time)
    stats: dict | None = None
    error: str | None = None
    cancelled: bool = False
    latest_frame: bytes | None = None

    @property
    def directory(self) -> Path:
        return JOBS_DIR / self.id

    @property
    def result_video(self) -> Path:
        return self.directory / "result.mp4"

    @property
    def result_heatmap(self) -> Path:
        return self.directory / "heatmap.jpg"

    @property
    def result_csv(self) -> Path:
        return self.directory / "tracks.csv"

    @property
    def result_timeline(self) -> Path:
        return self.directory / "timeline.csv"

    def public(self) -> dict:
        payload = {k: v for k, v in asdict(self).items() if k not in {"cancelled", "latest_frame"}}
        payload["has_video"] = self.result_video.exists()
        payload["has_heatmap"] = self.result_heatmap.exists()
        payload["has_csv"] = self.result_csv.exists()
        payload["has_timeline"] = self.result_timeline.exists()
        return payload


SOURCES: dict[str, Source] = {}
JOBS: dict[str, Job] = {}
REGISTRY_LOCK = threading.Lock()

app = FastAPI(
    title="EdgeVision AI — People Analytics",
    description="API de processamento local para visão computacional, detecção (YOLO11), rastreamento (ByteTrack) e contagem de pessoas.",
    version="1.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)


class JobRequest(BaseModel):
    source_id: str
    model: str = "yolo11n.pt"
    tracker: str = "bytetrack.yaml"
    device: str = ""
    conf: float = Field(default=0.3, ge=0.01, le=0.95)
    imgsz: int = 640
    vid_stride: int = Field(default=1, ge=1, le=10)
    max_seconds: int = Field(default=0, ge=0, le=3600)
    count_line: bool = True
    flip: bool = False
    line: list[float] = Field(default=[0.05, 0.5, 0.95, 0.5])
    zone: list[list[float]] = Field(default_factory=list)
    trails: bool = True
    heatmap: bool = True


# --------------------------------------------------------------------------- helpers

def get_ffmpeg_binary() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return None


def has_ffmpeg() -> bool:
    return get_ffmpeg_binary() is not None


def gpu_available() -> tuple[bool, str]:
    try:
        import torch
    except ImportError:
        return False, "torch missing"
    if torch.cuda.is_available():
        return True, torch.cuda.get_device_name(0)
    return False, "cpu only"


def to_browser_mp4(source: Path, target: Path) -> bool:
    """Re-encode to H.264/yuv420p so a <video> tag can play it.

    OpenCV writes mp4v, which most browsers refuse. Falls back to the raw file
    if ffmpeg is missing or fails.
    """
    binary = get_ffmpeg_binary()
    if not binary:
        LOG.warning("ffmpeg not found - serving mp4v, which many browsers cannot play")
        return False
    result = subprocess.run(
        [binary, "-y", "-loglevel", "error", "-i", str(source),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        LOG.error("ffmpeg failed: %s", result.stderr.strip()[:500])
        return False
    return True


def probe(source_input: Path | str) -> tuple[int, int, float, int]:
    val = int(source_input) if str(source_input).isdigit() else str(source_input)
    capture = cv2.VideoCapture(val)
    if not capture.isOpened():
        raise HTTPException(400, f"Não foi possível conectar ao fluxo de vídeo ou câmera: {source_input}")
    ok, frame = capture.read()
    if ok and frame is not None:
        height, width = frame.shape[:2]
    else:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0 or fps > 120:
        fps = 25.0
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frames < 0:
        frames = 0
    capture.release()
    if width <= 0 or height <= 0:
        raise HTTPException(400, "O fluxo de vídeo não forneceu resolução válida")
    return width, height, fps, frames


def write_preview(source_input: Path | str, target: Path, frames: int) -> None:
    """Grab a frame a second or so in - frame 0 is often a fade-in or a black frame."""
    val = int(source_input) if str(source_input).isdigit() else str(source_input)
    capture = cv2.VideoCapture(val)
    if frames > 25:
        capture.set(cv2.CAP_PROP_POS_FRAMES, min(25, max(0, frames - 1)))
    ok, frame = capture.read()
    if not ok:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = capture.read()
    capture.release()
    if ok and frame is not None:
        cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])


def prune_old_jobs() -> None:
    with REGISTRY_LOCK:
        finished = sorted((j for j in JOBS.values() if j.status in {"done", "error", "cancelled"}),
                          key=lambda j: j.created, reverse=True)
        for job in finished[MAX_KEPT_JOBS:]:
            JOBS.pop(job.id, None)
            shutil.rmtree(job.directory, ignore_errors=True)


def sample_videos() -> list[dict]:
    if not DATA_DIR.is_dir():
        return []
    return [{"name": p.name, "size_mb": round(p.stat().st_size / 1e6, 1)}
            for p in sorted(DATA_DIR.iterdir())
            if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES]


def public_cameras() -> list[dict]:
    return [
        {
            "name": "Webcam Local (Dispositivo 0)",
            "url": "0",
            "type": "Webcam USB/Integrada"
        },
        {
            "name": "Stream Pedestres em Trânsito (HD)",
            "url": "https://videos.pexels.com/video-files/5021553/5021553-hd_1920_1080_30fps.mp4",
            "type": "Stream HTTP"
        },
        {
            "name": "Stream Praça Pública (HLS)",
            "url": "https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8",
            "type": "Stream HLS"
        }
    ]


def register_source(path: Path | str, name: str) -> Source:
    width, height, fps, frames = probe(path)
    source_id = uuid.uuid4().hex[:12]
    directory = SOURCES_DIR / source_id
    directory.mkdir(parents=True, exist_ok=True)
    write_preview(path, directory / "preview.jpg", frames)

    source = Source(id=source_id, name=name, path=str(path), width=width, height=height,
                    fps=fps, frames=frames)
    with REGISTRY_LOCK:
        SOURCES[source_id] = source
    return source


def run_job(job: Job, config: TrackingConfig, raw_output: Path) -> None:
    job.status = "running"
    job.stage = "Loading model"

    def on_progress(p: Progress) -> None:
        job.progress = p.fraction if p.fraction is not None else -1.0
        job.fps = round(p.fps, 1)
        job.present = p.present
        job.inside = p.inside
        job.outside = p.outside
        job.unique = p.unique_people
        job.stage = f"Analisando - {p.inside} in, {p.outside} out"

    def on_frame(frame: cv2.Mat) -> None:
        try:
            h, w = frame.shape[:2]
            target_w = 854
            if w > target_w:
                scale = target_w / w
                frame_small = cv2.resize(frame, (target_w, int(h * scale)))
            else:
                frame_small = frame
            ok, buf = cv2.imencode(".jpg", frame_small, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                job.latest_frame = buf.tobytes()
        except Exception:
            pass

    try:
        stats = track_video(config, on_progress=on_progress, should_stop=lambda: job.cancelled, on_frame=on_frame)

        if job.cancelled:
            job.status, job.stage = "cancelled", "Cancelled"
            return

        job.stage = "Encoding for playback"
        job.progress = 1.0
        if to_browser_mp4(raw_output, job.result_video):
            raw_output.unlink(missing_ok=True)
        else:
            shutil.move(str(raw_output), str(job.result_video))

        job.stats = asdict(stats)
        job.status, job.stage = "done", "Done"
    except ConfigError as exc:
        job.status, job.error, job.stage = "error", str(exc), "Failed"
    except Exception as exc:  # noqa: BLE001 - surface anything to the browser
        LOG.exception("job %s failed", job.id)
        job.status, job.error, job.stage = "error", f"{type(exc).__name__}: {exc}", "Failed"
    finally:
        prune_old_jobs()


def register_source(path: Path, name: str) -> Source:
    width, height, fps, frames = probe(path)
    source_id = uuid.uuid4().hex[:12]
    directory = SOURCES_DIR / source_id
    directory.mkdir(parents=True, exist_ok=True)
    write_preview(path, directory / "preview.jpg", frames)

    source = Source(id=source_id, name=name, path=str(path), width=width, height=height,
                    fps=fps, frames=frames)
    with REGISTRY_LOCK:
        SOURCES[source_id] = source
    return source


# --------------------------------------------------------------------------- routes

@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/config")
def config() -> dict:
    gpu, gpu_name = gpu_available()
    return {
        "samples": sample_videos(),
        "cameras": public_cameras(),
        "models": sorted(ALLOWED_MODELS),
        "trackers": sorted(ALLOWED_TRACKERS),
        "max_upload_mb": MAX_UPLOAD_MB,
        "ffmpeg": has_ffmpeg(),
        "gpu": gpu,
        "gpu_name": gpu_name,
    }


@app.post("/api/sources")
async def create_source(file: UploadFile | None = File(default=None),
                        sample: str = Form(default=""),
                        url: str = Form(default=""),
                        name: str = Form(default="")) -> dict:
    """Registra um arquivo de vídeo, amostra local ou URL de Câmera IP / RTSP / Webcam."""
    if url.strip():
        url_clean = url.strip()
        stream_name = name.strip() or (f"Webcam {url_clean}" if url_clean.isdigit() else "Câmera IP / Ao Vivo")
        return register_source(url_clean, stream_name).public()

    if sample:
        path = (DATA_DIR / sample).resolve()
        # Guard against a crafted `sample` escaping the data directory.
        if path.parent != DATA_DIR.resolve() or not path.is_file():
            raise HTTPException(404, f"No such sample: {sample}")
        return register_source(path, path.name).public()

    if file is None or not file.filename:
        raise HTTPException(400, "Forneça um arquivo de vídeo, uma amostra ou uma URL de Câmera IP / RTSP")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(400, f"Unsupported file type: {suffix or 'unknown'}. "
                                 f"Allowed: {', '.join(sorted(VIDEO_SUFFIXES))}")

    staging = SOURCES_DIR / f"upload-{uuid.uuid4().hex[:12]}{suffix}"
    staging.parent.mkdir(parents=True, exist_ok=True)
    limit = MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    try:
        with staging.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(413, f"File exceeds the {MAX_UPLOAD_MB} MB limit")
                handle.write(chunk)
        if written == 0:
            raise HTTPException(400, "The uploaded file is empty")
        return register_source(staging, file.filename).public()
    except HTTPException:
        staging.unlink(missing_ok=True)
        raise


@app.get("/api/sources/{source_id}/preview")
def source_preview(source_id: str) -> FileResponse:
    source = SOURCES.get(source_id)
    if source is None:
        raise HTTPException(404, "Unknown source")
    preview = SOURCES_DIR / source_id / "preview.jpg"
    if not preview.exists():
        raise HTTPException(404, "No preview for this source")
    return FileResponse(preview, media_type="image/jpeg")


@app.post("/api/jobs")
def create_job(request: JobRequest) -> dict:
    source = SOURCES.get(request.source_id)
    if source is None:
        raise HTTPException(404, "Unknown source - upload the video again")
    if request.model not in ALLOWED_MODELS:
        raise HTTPException(400, f"Unsupported model: {request.model}")
    if request.tracker not in ALLOWED_TRACKERS:
        raise HTTPException(400, f"Unsupported tracker: {request.tracker}")
    if request.imgsz not in ALLOWED_IMGSZ:
        raise HTTPException(400, f"imgsz must be one of {sorted(ALLOWED_IMGSZ)}")
    if request.device not in {"", "cpu", "0"}:
        raise HTTPException(400, "device must be empty (auto), 'cpu' or '0'")
    if len(request.line) != 4:
        raise HTTPException(400, "line must be [x1, y1, x2, y2] in 0..1")
    if any(not 0.0 <= v <= 1.0 for v in request.line):
        raise HTTPException(400, "line coordinates must be between 0 and 1")
    if request.zone and len(request.zone) < 3:
        raise HTTPException(400, "a zone needs at least 3 points")
    if any(len(p) != 2 or not all(0.0 <= v <= 1.0 for v in p) for p in request.zone):
        raise HTTPException(400, "zone points must be [x, y] pairs between 0 and 1")

    job_id = uuid.uuid4().hex[:12]
    directory = JOBS_DIR / job_id
    directory.mkdir(parents=True, exist_ok=True)
    raw_output = directory / "raw.mp4"

    preview_file = SOURCES_DIR / source.id / "preview.jpg"
    initial_frame = preview_file.read_bytes() if preview_file.exists() else None
    job = Job(id=job_id, name=source.name, latest_frame=initial_frame)
    zones = []
    if request.zone:
        points = " ".join(f"{x:.4f},{y:.4f}" for x, y in request.zone)
        zones.append(f"zone:{points}")

    # max_seconds is a wall-clock cap on the source, so convert with the real fps.
    max_frames = 0
    if request.max_seconds:
        max_frames = int(request.max_seconds * source.fps / max(1, request.vid_stride))

    config = TrackingConfig(
        source=source.path,
        output=str(raw_output),
        model=request.model,
        tracker=request.tracker,
        device=request.device,
        conf=request.conf,
        imgsz=request.imgsz,
        line=",".join(f"{v:.4f}" for v in request.line),
        count_line=request.count_line,
        flip=request.flip,
        zones=zones,
        heatmap_path=str(job.result_heatmap) if request.heatmap else None,
        timeline_path=str(job.result_timeline),
        csv_path=str(job.result_csv),
        trails=request.trails,
        vid_stride=request.vid_stride,
        max_frames=max_frames,
    )

    with REGISTRY_LOCK:
        JOBS[job_id] = job
    WORKER.submit(run_job, job, config, raw_output)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    return job.public()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    job.cancelled = True
    return {"ok": True}


def _artifact(job_id: str, attribute: str, media_type: str, filename: str) -> FileResponse:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    path: Path = getattr(job, attribute)
    if not path.exists():
        raise HTTPException(404, "Not available for this job")
    stem = Path(job.name).stem
    return FileResponse(path, media_type=media_type, filename=f"{stem}_{filename}")


@app.get("/api/jobs/{job_id}/stream")
async def job_stream(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")

    async def generator():
        last_frame = None
        while job.status in {"queued", "running"}:
            if job.latest_frame is not None and job.latest_frame != last_frame:
                last_frame = job.latest_frame
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + last_frame + b"\r\n")
            await asyncio.sleep(0.04)
        if job.latest_frame is not None:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + job.latest_frame + b"\r\n")

    return StreamingResponse(
        generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"}
    )


@app.get("/api/jobs/{job_id}/frame")
def job_frame(job_id: str):
    job = JOBS.get(job_id)
    if job is None or job.latest_frame is None:
        raise HTTPException(404, "Frame not available")
    return Response(
        content=job.latest_frame,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"}
    )


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str) -> FileResponse:
    return _artifact(job_id, "result_video", "video/mp4", "counted.mp4")


@app.get("/api/jobs/{job_id}/heatmap")
def job_heatmap(job_id: str) -> FileResponse:
    return _artifact(job_id, "result_heatmap", "image/jpeg", "heatmap.jpg")


@app.get("/api/jobs/{job_id}/csv")
def job_csv(job_id: str) -> FileResponse:
    return _artifact(job_id, "result_csv", "text/csv", "tracks.csv")


@app.get("/api/jobs/{job_id}/timeline")
def job_timeline(job_id: str) -> FileResponse:
    return _artifact(job_id, "result_timeline", "text/csv", "timeline.csv")


@app.on_event("startup")
def prepare_directories() -> None:
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    gpu, name = gpu_available()
    LOG.info("device: %s", name if gpu else "cpu")
    if not has_ffmpeg():
        LOG.warning("ffmpeg is missing - results may not play in the browser")
