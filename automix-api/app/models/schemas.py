from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from enum import Enum


class MixStatus(str, Enum):
    """Status of a mix job"""
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class MixRequest(BaseModel):
    """Request to create a new mix"""
    trim: bool = Field(default=True, description="Trim silence from output")
    

class MixJobResponse(BaseModel):
    """Response after submitting a mix job"""
    job_id: str
    status: MixStatus
    message: str = "Mix job queued successfully"


class MixStatusResponse(BaseModel):
    """Current status of a mix job"""
    job_id: str
    status: MixStatus
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    download_url: Optional[str] = None


class PlaylistMixRequest(BaseModel):
    """Request to mix multiple tracks"""
    track_count: int = Field(ge=2, description="Number of tracks in playlist")
    trim: bool = Field(default=True, description="Trim silence from output")


class TrackInfo(BaseModel):
    """Metadata about an audio track"""
    duration_seconds: float
    channels: int
    sample_rate: int
    file_size_bytes: int
