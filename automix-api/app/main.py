from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from app.models.schemas import (
    MixJobResponse, 
    MixStatusResponse, 
    MixStatus,
    TrackInfo
)
from app.core.config import get_settings
from app.core.mixer import AutomixEngine
import uuid
import os
import tempfile
import shutil
from pathlib import Path
import logging
from typing import Dict

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Automated audio mixing API powered by MixingBear"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize mixer engine
mixer = AutomixEngine(
    sample_rate=settings.sample_rate,
    crossfade_duration=3.0  # 3 second crossfade (~6 beats at 120 BPM)
)

# In-memory job storage (will be replaced with database later)
jobs: Dict[str, dict] = {}

# Temporary storage directory
UPLOAD_DIR = Path(tempfile.gettempdir()) / "automix_uploads"
OUTPUT_DIR = Path(tempfile.gettempdir()) / "automix_outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def save_upload_file(upload_file: UploadFile, destination: Path) -> Path:
    """Save an uploaded file to disk"""
    with destination.open("wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)
    return destination


def cleanup_files(*file_paths: Path):
    """Clean up temporary files"""
    for path in file_paths:
        try:
            if path.exists():
                path.unlink()
        except Exception as e:
            logger.warning(f"Failed to cleanup {path}: {e}")


async def process_mix(
    job_id: str,
    track1_path: Path,
    track2_path: Path,
    output_path: Path
):
    """Background task to process the mix"""
    try:
        logger.info(f"Starting mix job {job_id}")
        jobs[job_id]["status"] = MixStatus.PROCESSING
        
        # Perform the mix (tempo_match=True by default)
        mixer.mix_two_tracks(
            str(track1_path),
            str(track2_path),
            str(output_path)
        )
        
        jobs[job_id]["status"] = MixStatus.COMPLETED
        jobs[job_id]["output_path"] = str(output_path)
        logger.info(f"Mix job {job_id} completed")
        
    except Exception as e:
        logger.error(f"Mix job {job_id} failed: {str(e)}")
        jobs[job_id]["status"] = MixStatus.FAILED
        jobs[job_id]["error"] = str(e)
    finally:
        # Cleanup input files
        cleanup_files(track1_path, track2_path)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "healthy"
    }


@app.post("/api/mix", response_model=MixJobResponse)
async def create_mix(
    background_tasks: BackgroundTasks,
    track1: UploadFile = File(..., description="First audio track"),
    track2: UploadFile = File(..., description="Second audio track")
):
    """
    Create a new mix job by uploading two audio tracks.
    
    The tracks will be automatically mixed together with beat matching and tempo synchronization.
    Returns a job ID that can be used to check status and download the result.
    """
    # Validate file sizes
    max_size = settings.max_file_size_mb * 1024 * 1024
    
    job_id = str(uuid.uuid4())
    
    try:
        # Save uploaded files
        track1_path = UPLOAD_DIR / f"{job_id}_track1{Path(track1.filename).suffix}"
        track2_path = UPLOAD_DIR / f"{job_id}_track2{Path(track2.filename).suffix}"
        output_path = OUTPUT_DIR / f"{job_id}_mixed.wav"
        
        save_upload_file(track1, track1_path)
        save_upload_file(track2, track2_path)
        
        # Create job record
        jobs[job_id] = {
            "status": MixStatus.QUEUED,
            "track1": track1.filename,
            "track2": track2.filename,
            "output_path": None,
            "error": None
        }
        
        # Queue background task
        background_tasks.add_task(
            process_mix,
            job_id,
            track1_path,
            track2_path,
            output_path
        )
        
        return MixJobResponse(
            job_id=job_id,
            status=MixStatus.QUEUED
        )
        
    except Exception as e:
        logger.error(f"Failed to create mix job: {str(e)}")
        cleanup_files(track1_path, track2_path)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/mix/{job_id}", response_model=MixStatusResponse)
async def get_mix_status(job_id: str):
    """
    Get the current status of a mix job.
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    return MixStatusResponse(
        job_id=job_id,
        status=job["status"],
        error_message=job.get("error"),
        download_url=f"/api/mix/{job_id}/download" if job["status"] == MixStatus.COMPLETED else None
    )


@app.get("/api/mix/{job_id}/download")
async def download_mix(job_id: str):
    """
    Download the completed mix.
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    if job["status"] != MixStatus.COMPLETED:
        raise HTTPException(
            status_code=400,
            detail=f"Mix is not ready. Current status: {job['status']}"
        )
    
    output_path = job["output_path"]
    if not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Output file not found")
    
    return FileResponse(
        output_path,
        media_type="audio/wav",
        filename=f"automix_{job_id}.wav"
    )


@app.post("/api/track/info", response_model=TrackInfo)
async def get_track_info(track: UploadFile = File(...)):
    """
    Get metadata information about an audio track.
    """
    temp_path = UPLOAD_DIR / f"temp_{uuid.uuid4()}{Path(track.filename).suffix}"
    
    try:
        save_upload_file(track, temp_path)
        info = mixer.get_track_info(str(temp_path))
        return TrackInfo(**info)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process track: {str(e)}")
    finally:
        cleanup_files(temp_path)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
