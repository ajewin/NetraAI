"""Pydantic request and response schemas for the NetraAI surveillance API."""

from datetime import datetime, timezone
from pathlib import PurePath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator


class LoginRequest(BaseModel):
    """Operator sign-in credentials."""

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class UserInfo(BaseModel):
    """Authenticated user profile returned by /api/auth/me."""

    username: str
    full_name: str
    role: str


class AuthResponse(UserInfo):
    """Token and operator profile returned by /api/auth/login."""

    token: str


class IncidentCreate(BaseModel):
    """Payload sent by the AI detection pipeline when logging an incident."""

    incident_type: str = Field(
        ...,
        min_length=1,
        max_length=50,
        examples=["crowd", "fire", "smoke", "accident", "flood"],
    )
    timestamp: datetime | None = None
    people_count: int = Field(default=0, ge=0)
    person_count: int | None = Field(default=None, ge=0)
    vehicle_count: int = Field(default=0, ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    alert_sent: bool = True
    alert_status: str = Field(default="dispatched", max_length=100)
    screenshot_path: str = Field(..., min_length=1, max_length=255)
    video_source: str | None = Field(default=None, max_length=255)
    camera_name: str | None = Field(default=None, max_length=255)
    details: str | None = Field(default=None, max_length=500)


class IncidentReviewRequest(BaseModel):
    """Operator audit decision for a detected incident."""

    status: Literal["confirmed", "false_alarm", "unreviewed"]
    reviewed_by: str | None = Field(default=None, max_length=120)
    review_note: str | None = Field(default=None, max_length=500)


class IncidentResponse(BaseModel):
    """Serialized incident record returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    incident_type: str
    camera_name: str
    timestamp: datetime
    created_at: datetime | None = None
    people_count: int
    person_count: int
    vehicle_count: int
    confidence: float | None = None
    alert_sent: bool
    alert_status: str
    screenshot_path: str
    screenshot_filename: str = ""
    video_source: str | None = None
    status: str = "unreviewed"
    reviewed_by: str | None = None
    review_note: str | None = None
    details: str | None = None

    @field_validator("timestamp", "created_at", mode="after")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime | None) -> datetime | None:
        """Attach UTC timezone to naive timestamps returned by SQLite."""
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value

    @computed_field
    @property
    def evidence_url(self) -> str:
        """Return the public URL path for the saved evidence screenshot."""
        filename = self.screenshot_filename or PurePath(
            self.screenshot_path.replace("\\", "/")
        ).name
        return f"/evidence/{filename}"


class IncidentStats(BaseModel):
    """Aggregated incident counts displayed in NetraAI overview metrics."""

    total_incidents: int
    fire_smoke_count: int
    crowd_count: int
    accident_count: int
    flood_count: int
    confirmed_count: int
    unreviewed_count: int


class DeleteResponse(BaseModel):
    """Confirmation payload returned after deleting an incident."""

    message: str
    id: int


class StreamStartRequest(BaseModel):
    """Request payload for starting a surveillance camera or video stream."""

    source: str = Field(..., min_length=1, max_length=500)
    label: str | None = Field(default=None, max_length=120)
    crowd_threshold: int | None = Field(default=None, ge=2, le=50)
    loop: bool = True


class SettingsUpdateRequest(BaseModel):
    """Request payload for updating live surveillance settings."""

    crowd_threshold: int | None = Field(default=None, ge=2, le=50)


class StreamModelsRequest(BaseModel):
    """Request payload for enabling or disabling individual detectors live."""

    enable_fire: bool | None = None
    enable_crowd: bool | None = None
    enable_accident: bool | None = None
    enable_flood: bool | None = None
