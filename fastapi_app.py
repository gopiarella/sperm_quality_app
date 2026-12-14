from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.responses import FileResponse
from starlette.middleware.cors import CORSMiddleware
import os
import uuid
import threading
import time
import logging
import json
import hmac
import base64
from pathlib import Path
from typing import Dict, Optional
from contextlib import asynccontextmanager

from sperm_pipeline import SpermAnalysisPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
def env_path(key: str, default: str) -> str:
    value = Path(os.getenv(key, default))
    return str(value if value.is_absolute() else BASE_DIR / value)

DETECTION_MODEL_PATH = env_path("DETECTION_MODEL_PATH", "detection_best.pt")
MASKRCNN_MODEL_PATH = env_path("MASKRCNN_MODEL_PATH", "maskrcnn_sperm_latest.pth")
HNK_MODEL_PATH = env_path("HNK_MODEL_PATH", "HNT_best.pt")
DEVICE = os.getenv("DEVICE", "cpu")
UPLOAD_DIR = env_path("UPLOAD_DIR", "uploads")
OUTPUT_DIR = env_path("OUTPUT_DIR", "outputs")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
CORS_ORIGINS = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()]

for directory in (UPLOAD_DIR, OUTPUT_DIR):
    os.makedirs(directory, exist_ok=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.getenv("APP_AUTH_USERNAME") or not os.getenv("APP_AUTH_PASSWORD"):
        raise RuntimeError("APP_AUTH_USERNAME and APP_AUTH_PASSWORD must be set")
    if len(os.getenv("APP_AUTH_PASSWORD", "")) < 16:
        raise RuntimeError("APP_AUTH_PASSWORD must contain at least 16 characters")
    initialize_pipeline()
    yield

app = FastAPI(title="Sperm Quality Analysis", version="1.0.0", lifespan=lifespan)

@app.middleware("http")
async def require_basic_auth(request: Request, call_next):
    # Leave readiness available to private orchestrator probes.
    if request.url.path == "/healthz":
        return await call_next(request)
    expected_user = os.getenv("APP_AUTH_USERNAME", "")
    expected_password = os.getenv("APP_AUTH_PASSWORD", "")
    authorization = request.headers.get("authorization", "")
    try:
        scheme, encoded = authorization.split(" ", 1)
        decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
        username, password = decoded.split(":", 1)
    except (ValueError, UnicodeDecodeError):
        username, password, scheme = "", "", ""
    valid = (scheme.lower() == "basic" and expected_user and expected_password
             and hmac.compare_digest(username.encode("utf-8"), expected_user.encode("utf-8"))
             and hmac.compare_digest(password.encode("utf-8"), expected_password.encode("utf-8")))
    if not valid:
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="Sperm Analysis", charset="UTF-8"'})
    return await call_next(request)
if CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                       allow_credentials=True, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "Range"])

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

progress_tracker: Dict[str, Dict] = {}
processing_jobs: Dict[str, Dict] = {}
pipeline: Optional[SpermAnalysisPipeline] = None
job_slots = threading.BoundedSemaphore(1)

def initialize_pipeline():
    global pipeline
    try:
        missing = [path for path in (DETECTION_MODEL_PATH, MASKRCNN_MODEL_PATH, HNK_MODEL_PATH)
                   if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError("Missing model files: " + ", ".join(missing))
        pipeline = SpermAnalysisPipeline(
            detection_model_path=DETECTION_MODEL_PATH,
            maskrcnn_model_path=MASKRCNN_MODEL_PATH,
            hnk_model_path=HNK_MODEL_PATH,
            device=DEVICE,
            frame_skip=2,
            morph_every_n=5,
            maskrcnn_downscale=0.5
        )
        logger.info("Pipeline initialized successfully (FastAPI)")
    except Exception:
        logger.exception("Failed to initialize pipeline")
        pipeline = None

def _set_progress(job_id: str, message: str, progress: int, status: str):
    progress_tracker[job_id] = {
        "status": status,
        "message": message,
        "progress": progress,
        "timestamp": time.time()
    }

def process_video_async(video_path: str, job_dir: str, job_id: str):
    def progress_callback(message: str, percent: int):
        _set_progress(job_id, message, percent, "processing")
    try:
        if pipeline is None:
            raise RuntimeError("Pipeline not initialized")
        _set_progress(job_id, "Starting analysis...", 0, "processing")
        results = pipeline.process_video(video_path, job_dir, progress_callback)
        processing_jobs[job_id] = {
            "status": "completed",
            "video_path": results['output_paths']['processed_video'],
            "inference_video_path": results['output_paths']['inference_video'],
            "json_path": results['output_paths']['json_path'],
            "csv_path": results['output_paths']['csv_path'],
            "trajectories_json_path": results['output_paths']['trajectories_path'],
            "results": results['analysis_results'],
            "video_properties": results['video_properties'],
            "timestamp": time.time()
        }
        _set_progress(job_id, "Analysis completed successfully!", 100, "completed")
    except Exception as e:
        logger.exception("Processing failed")
        _set_progress(job_id, "Analysis failed. Contact the administrator.", 0, "error")
        processing_jobs[job_id] = {
            "status": "error",
            "error": "Analysis failed. Contact the administrator.",
            "timestamp": time.time()
        }
    finally:
        job_slots.release()

@app.get("/")
def index(request: Request, job_id: Optional[str] = None, completed: Optional[bool] = None):
    if job_id and completed and job_id in processing_jobs:
        job = processing_jobs[job_id]
        if job.get("status") == "completed":
            video_url = f"/outputs/{job_id}/{os.path.basename(job['video_path'])}"
            inference_url = f"/outputs/{job_id}/{os.path.basename(job['inference_video_path'])}"
            json_url = f"/outputs/{job_id}/{os.path.relpath(job['json_path'], os.path.join(OUTPUT_DIR, job_id)).replace('\\', '/')}"
            csv_url = f"/outputs/{job_id}/{os.path.relpath(job['csv_path'], os.path.join(OUTPUT_DIR, job_id)).replace('\\', '/')}"
            morph_csv_url = None
            motility_csv_url = None
            trajectories_url = None
            mcp = job.get("morphology_csv_path")
            mtp = job.get("motility_csv_path")
            tjp = job.get("trajectories_json_path")
            if mcp and os.path.exists(mcp):
                morph_csv_url = f"/outputs/{job_id}/{os.path.relpath(mcp, os.path.join(OUTPUT_DIR, job_id)).replace('\\', '/')}"
            if mtp and os.path.exists(mtp):
                motility_csv_url = f"/outputs/{job_id}/{os.path.relpath(mtp, os.path.join(OUTPUT_DIR, job_id)).replace('\\', '/')}"
            if tjp and os.path.exists(tjp):
                trajectories_url = f"/outputs/{job_id}/{os.path.relpath(tjp, os.path.join(OUTPUT_DIR, job_id)).replace('\\', '/')}"
            return templates.TemplateResponse(
                "index.html",
                {
                    "request": request,
                    "job_id": job_id,
                    "video_url": video_url,
                    "inference_url": inference_url,
                    "json_url": json_url,
                    "csv_url": csv_url,
                    "morph_csv_url": morph_csv_url,
                    "motility_csv_url": motility_csv_url,
                    "trajectories_url": trajectories_url,
                    "results": job["results"],
                },
            )
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/healthz")
def healthz():
    ready = pipeline is not None
    return JSONResponse({"status": "ready" if ready else "unavailable"}, status_code=200 if ready else 503)

@app.post("/process")
async def process(video: UploadFile = File(...)):
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Pipeline not initialized")
    filename = video.filename
    if not filename:
        raise HTTPException(status_code=400, detail="invalid file")
    ext = Path(filename).suffix.lower().lstrip('.')
    if ext not in {"mp4", "avi", "mov", "mkv"}:
        raise HTTPException(status_code=400, detail="invalid file")

    job_id = str(uuid.uuid4())
    if not job_slots.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="The analysis worker is busy. Please try again later.")
    job_dir = os.path.join(OUTPUT_DIR, job_id)
    upload_dir = os.path.join(UPLOAD_DIR, job_id)
    try:
        os.makedirs(job_dir, exist_ok=False)
        os.makedirs(upload_dir, exist_ok=False)
    except Exception:
        job_slots.release()
        raise
    in_path = os.path.join(upload_dir, "input." + ext)
    total = 0
    try:
        with open(in_path, "wb") as f:
            while chunk := await video.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(status_code=413, detail=f"Upload exceeds {MAX_UPLOAD_MB} MB limit")
                f.write(chunk)
    except Exception:
        if os.path.exists(in_path):
            os.remove(in_path)
        job_slots.release()
        raise
    finally:
        await video.close()

    _set_progress(job_id, "Video uploaded, starting processing...", 0, "queued")

    t = threading.Thread(target=process_video_async, args=(in_path, job_dir, job_id), daemon=True)
    try:
        t.start()
    except Exception:
        job_slots.release()
        raise

    return JSONResponse({"job_id": job_id, "status": "processing", "message": "Processing started"})

@app.get("/progress/{job_id}")
def get_progress(job_id: str):
    if job_id not in progress_tracker:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(progress_tracker[job_id])

@app.get("/progress_stream/{job_id}")
def progress_stream(job_id: str):
    async def event_generator():
        while True:
            if job_id in progress_tracker:
                yield f"data: {json.dumps(progress_tracker[job_id])}\n\n"
                if progress_tracker[job_id]["status"] in ["completed", "error"]:
                    break
            else:
                yield f"data: {json.dumps({'status': 'not_found'})}\n\n"
                break
            await asyncio.sleep(1)
    import asyncio
    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/results/{job_id}")
def get_results(job_id: str):
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found or not completed")
    job = processing_jobs[job_id]
    if job.get("status") != "completed":
        raise HTTPException(status_code=400, detail="Job not completed")

    video_url = f"/outputs/{job_id}/{os.path.basename(job['video_path'])}"
    inference_url = f"/outputs/{job_id}/{os.path.basename(job['inference_video_path'])}"
    json_url = f"/outputs/{job_id}/{os.path.relpath(job['json_path'], os.path.join(OUTPUT_DIR, job_id)).replace('\\', '/')}"
    csv_url = f"/outputs/{job_id}/{os.path.relpath(job['csv_path'], os.path.join(OUTPUT_DIR, job_id)).replace('\\', '/')}"

    morph_csv_url = None
    motility_csv_url = None
    trajectories_url = None
    mcp = job.get("morphology_csv_path")
    mtp = job.get("motility_csv_path")
    tjp = job.get("trajectories_json_path")
    if mcp and os.path.exists(mcp):
        morph_csv_url = f"/outputs/{job_id}/{os.path.relpath(mcp, os.path.join(OUTPUT_DIR, job_id)).replace('\\', '/')}"
    if mtp and os.path.exists(mtp):
        motility_csv_url = f"/outputs/{job_id}/{os.path.relpath(mtp, os.path.join(OUTPUT_DIR, job_id)).replace('\\', '/')}"
    if tjp and os.path.exists(tjp):
        trajectories_url = f"/outputs/{job_id}/{os.path.relpath(tjp, os.path.join(OUTPUT_DIR, job_id)).replace('\\', '/')}"

    return JSONResponse({
        "job_id": job_id,
        "video": video_url,
        "inference_video": inference_url,
        "summary_json": json_url,
        "summary_csv": csv_url,
        "morphology_csv": morph_csv_url,
        "motility_csv": motility_csv_url,
        "trajectories_json": trajectories_url,
        "results": job["results"]
    })

@app.get("/outputs/{job_id}/{path:path}")
def serve_output(job_id: str, path: str, request: Request):
    if not _valid_job_id(job_id):
        raise HTTPException(status_code=404, detail="File not found")
    dir_path = Path(OUTPUT_DIR, job_id).resolve()
    file_path = (dir_path / path).resolve()
    if not file_path.is_relative_to(dir_path) or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    range_header = request.headers.get("range") or request.headers.get("Range")
    file_size = os.path.getsize(file_path)

    if range_header and (file_path.lower().endswith((".mp4", ".m4v", ".mov", ".webm", ".avi"))):
        try:
            bytes_unit, range_spec = range_header.split("=", 1)
            if bytes_unit.strip().lower() == "bytes":
                start_str, end_str = (range_spec.split("-", 1) + [""])[:2]
                start = int(start_str) if start_str else 0
                end = int(end_str) if end_str else file_size - 1
                start = max(0, start)
                end = min(file_size - 1, end)
                if start > end:
                    start, end = 0, file_size - 1
                length = end - start + 1
                with open(file_path, "rb") as f:
                    f.seek(start)
                    data = f.read(length)
                headers = {
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(length),
                }
                return Response(content=data, status_code=206, media_type=_guess_mime(file_path), headers=headers)
        except Exception:
            pass

    # Full file response with Accept-Ranges for better browser seeking
    resp = FileResponse(file_path, media_type=_guess_mime(file_path))
    resp.headers['Accept-Ranges'] = 'bytes'
    return resp

def _guess_mime(filename: str) -> str:
    ext = filename.lower().rsplit('.', 1)[-1] if '.' in filename else ''
    if ext in ("mp4", "m4v"): return "video/mp4"
    if ext in ("mov",): return "video/quicktime"
    if ext in ("webm",): return "video/webm"
    if ext in ("avi",): return "video/x-msvideo"
    if ext in ("json",): return "application/json"
    if ext in ("csv",): return "text/csv"
    return "application/octet-stream"

def _valid_job_id(job_id: str) -> bool:
    try:
        return str(uuid.UUID(job_id)) == job_id
    except (ValueError, AttributeError):
        return False

# Run with: uvicorn fastapi_app:app --env-file .env --host 127.0.0.1 --port 5002
