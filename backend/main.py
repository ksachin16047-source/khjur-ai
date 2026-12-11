from backend.ai_engine import MAX_DURATION_SEC, MAX_CHARACTERS, KhjurAIEngine
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uuid

app = FastAPI(
    title="KHJUR AI Backend API",
    description="Backend API for KHJUR AI — ONE VIDEO. ANY CHARACTER.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_DURATION_SEC = 15
MAX_CHARACTERS = 5
MAX_VIDEO_SIZE_MB = 100
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/webm", "video/quicktime"}
ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}

JOBS_STORE = {}


@app.get("/")
def root():
    return {
        "project": "KHJUR AI",
        "tagline": "ONE VIDEO. ANY CHARACTER.",
        "status": "Backend foundation running (Phase 4 - Zero Budget)",
    }


@app.get("/health")
def health_check():
    return {"status": "ok", "max_duration_sec": MAX_DURATION_SEC, "max_characters": MAX_CHARACTERS}


@app.post("/api/v1/jobs")
async def create_replacement_job(
    video: UploadFile = File(...),
    duration_sec: float = Form(...),
    selected_characters: int = Form(...),
    reference_images: list[UploadFile] = File(...),
):
    if video.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported video format. Use MP4, WebM, or MOV.")

    video_bytes = await video.read()
    size_mb = len(video_bytes) / (1024 * 1024)
    if size_mb > MAX_VIDEO_SIZE_MB:
        raise HTTPException(status_code=400, detail=f"Video exceeds {MAX_VIDEO_SIZE_MB} MB limit.")

    if duration_sec <= 0 or duration_sec > MAX_DURATION_SEC:
        raise HTTPException(
            status_code=400,
            detail=f"Video duration must be greater than 0 and up to {MAX_DURATION_SEC} seconds.",
        )

    if selected_characters < 1 or selected_characters > MAX_CHARACTERS:
        raise HTTPException(
            status_code=400,
            detail=f"Select between 1 and {MAX_CHARACTERS} characters.",
        )

    if len(reference_images) != selected_characters:
        raise HTTPException(
            status_code=400,
            detail="Reference image count must match selected characters count.",
        )

    for img in reference_images:
        if img.content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(status_code=400, detail="Unsupported reference image format. Use PNG, JPG, or WEBP.")
        await img.read()

    job_id = str(uuid.uuid4())
    JOBS_STORE[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "video_name": video.filename,
        "duration_sec": duration_sec,
        "selected_characters": selected_characters,
        "reference_count": len(reference_images),
    }

    return {
        "message": "Job validated and queued for AI worker pipeline.",
        "job": JOBS_STORE[job_id],
    }


@app.get("/api/v1/jobs/{job_id}")
def get_job_status(job_id: str):
    job = JOBS_STORE.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job
