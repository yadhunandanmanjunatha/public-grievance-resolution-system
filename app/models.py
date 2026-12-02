"""Pydantic request and response schemas for the Grievance Resolution System."""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class AttachmentMeta(BaseModel):
    filename: str
    url: str
    original_name: str
    size_bytes: int
    mime_type: str
    dhash: Optional[str] = None
    quality_status: Optional[str] = None
    suggested_category: Optional[str] = None
    dimensions: Optional[str] = None


class GrievanceCreateRequest(BaseModel):
    citizen_name: str = Field(..., min_length=2, max_length=120)
    citizen_contact: Optional[str] = Field(default="", max_length=120)
    title: Optional[str] = Field(default="", max_length=200)
    description: str = Field(..., min_length=10, max_length=4000)
    submitted_location: Optional[str] = Field(default="", max_length=200)
    preferred_language: Optional[str] = Field(default="auto", max_length=16)
    gps_latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    gps_longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    gps_accuracy_m: Optional[float] = Field(default=None, ge=0.0)
    attachments: List[AttachmentMeta] = Field(default_factory=list)
    citizen_email: Optional[str] = Field(default="", max_length=160)
    otp_verification_token: Optional[str] = Field(default=None, max_length=128)


class OtpSendRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=160)
    citizen_name: str = Field(default="Citizen", max_length=120)


class OtpVerifyRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=160)
    otp_code: str = Field(..., min_length=4, max_length=12)


class HelpdeskChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1500)
    ui_language: Optional[str] = Field(default="en", max_length=16)
    last_reference_id: Optional[str] = Field(default=None, max_length=32)


class GrievancePreviewRequest(BaseModel):
    title: Optional[str] = Field(default="", max_length=200)
    description: str = Field(..., min_length=1, max_length=4000)
    submitted_location: Optional[str] = Field(default="", max_length=200)
    gps_latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    gps_longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    attachments: List[AttachmentMeta] = Field(default_factory=list)


class GrievanceUpdateRequest(BaseModel):
    status: Optional[str] = Field(default=None)
    category: Optional[str] = Field(default=None)
    urgency_level: Optional[str] = Field(default=None)
    assigned_officer: Optional[str] = Field(default=None)
    resolution_notes: Optional[str] = Field(default=None)
    parent_grievance_id: Optional[int] = Field(default=None)


class BatchTriageRequest(BaseModel):
    ids: List[int] = Field(..., min_length=1)
    status: Optional[str] = None
    assigned_officer: Optional[str] = None


class EscalateRequest(BaseModel):
    reason: str = Field(default="Delayed beyond SLA or urgent escalation requested.", max_length=500)


class CitizenFeedbackRequest(BaseModel):
    rating: int = Field(..., ge=1, le=5)
    satisfied: bool
    comments: str = Field(default="", max_length=600)
