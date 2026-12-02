"""FastAPI backend for the Public Grievance Analysis and Resolution System."""

from __future__ import annotations

import csv
import io
import os
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .database import GrievanceRepository, mask_contact
from .dispatch import initial_dispatch_status, select_duty_officer
from .email_otp import generate_otp_code, hash_otp, is_smtp_configured, is_valid_email, send_otp_email
from .helpdesk import process_helpdesk_query
from .models import (
    BatchTriageRequest,
    CitizenFeedbackRequest,
    EscalateRequest,
    GrievanceCreateRequest,
    GrievancePreviewRequest,
    GrievanceUpdateRequest,
    HelpdeskChatRequest,
    OtpSendRequest,
    OtpVerifyRequest,
)
from .nlp.classifier import DEPARTMENTS
from .nlp.image_analyzer import analyze_uploaded_image
from .nlp.pipeline import GrievanceNLPAnalyzer


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)

ALLOWED_IMAGE_TYPES = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB per photo

analyzer = GrievanceNLPAnalyzer()
repo = GrievanceRepository()
cached_topics: List[Dict[str, Any]] = []


@asynccontextmanager
async def lifespan(_: FastAPI):
    global cached_topics
    cached_topics = repo.seed_if_empty(analyzer)
    yield


app = FastAPI(
    title="Civic Grievance & Redressal Operations Portal",
    description="Multilingual NLP grievance classification, topic modeling, sentiment/urgency triage, NER, and duplicate routing.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")


@app.get("/")
def serve_home() -> FileResponse:
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend assets not found")
    return FileResponse(index_path)


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "grievances_count": repo.count(),
        "topics_discovered": len(cached_topics),
    }


@app.get("/api/grievances")
def list_grievances(
    status: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    urgency_level: Optional[str] = Query(default=None),
    language_code: Optional[str] = Query(default=None),
    duplicates_only: bool = Query(default=False),
    sla_breached_only: bool = Query(default=False),
    search: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    items = repo.list_all(
        status=status,
        category=category,
        urgency_level=urgency_level,
        language_code=language_code,
        duplicates_only=duplicates_only,
        sla_breached_only=sla_breached_only,
        search=search,
    )
    return {"count": len(items), "items": items}


@app.get("/api/grievances/export.csv")
def export_grievances_csv(
    status: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    urgency_level: Optional[str] = Query(default=None),
    language_code: Optional[str] = Query(default=None),
    duplicates_only: bool = Query(default=False),
    sla_breached_only: bool = Query(default=False),
    search: Optional[str] = Query(default=None),
) -> StreamingResponse:
    items = repo.list_all(
        status=status,
        category=category,
        urgency_level=urgency_level,
        language_code=language_code,
        duplicates_only=duplicates_only,
        sla_breached_only=sla_breached_only,
        search=search,
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Reference ID",
            "Created At",
            "Citizen Name",
            "Language",
            "Location",
            "GPS Coordinates",
            "Department",
            "Department Code",
            "Priority",
            "SLA Hours",
            "SLA Overdue",
            "Status",
            "Escalation Authority",
            "Assigned Officer",
            "Duplicate Of",
            "Subject",
            "Resolution Remarks",
        ]
    )
    for r in items:
        gps = f"{r['gps_latitude']},{r['gps_longitude']}" if r.get("gps_latitude") is not None else ""
        writer.writerow(
            [
                r["reference_id"],
                r["created_at"],
                r["citizen_name"],
                r["language_name"],
                r.get("submitted_location") or "",
                gps,
                r["category"],
                r["department_code"],
                r["urgency_level"],
                r["sla_hours"],
                "Yes" if r.get("is_sla_breached") else "No",
                r["status"],
                r.get("appellate_authority", "Designated Officer"),
                r.get("assigned_officer") or "",
                r.get("parent_reference_id") or "",
                r.get("title") or "",
                r.get("resolution_notes") or "",
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="ipgrs_grievance_register.csv"'},
    )


@app.get("/api/grievances/track/{reference_id}")
def track_grievance(reference_id: str) -> Dict[str, Any]:
    item = repo.get_by_reference_id(reference_id)
    if not item:
        raise HTTPException(status_code=404, detail=f"No grievance found with reference ID '{reference_id}'.")
    return item


@app.get("/api/grievances/{grievance_id}")
def get_grievance(grievance_id: int) -> Dict[str, Any]:
    item = repo.get_by_id(grievance_id)
    if not item:
        raise HTTPException(status_code=404, detail="Grievance not found")
    return item


@app.post("/api/grievances/preview")
def preview_grievance_analysis(req: GrievancePreviewRequest) -> Dict[str, Any]:
    existing = repo.list_all()
    analysis = analyzer.analyze(
        text=req.description,
        title=req.title,
        submitted_location=req.submitted_location,
        existing_records=existing,
        gps_latitude=req.gps_latitude,
        gps_longitude=req.gps_longitude,
    )
    # Cross-check uploaded image category hints against text category
    img_suggestions = [a.suggested_category for a in req.attachments if a.suggested_category]
    text_cat = analysis["classification"]["category"]
    img_warnings = [a.quality_status for a in req.attachments if a.quality_status and a.quality_status.startswith("Warning")]
    consistency = "Consistent"
    if img_suggestions:
        if text_cat in img_suggestions:
            consistency = f"Image evidence aligns with {text_cat}"
        else:
            consistency = f"Note: Uploaded image suggests '{img_suggestions[0]}', while text routes to '{text_cat}'. Please ensure details match."
    analysis["image_verification"] = {
        "photo_count": len(req.attachments),
        "suggested_categories": img_suggestions,
        "warnings": img_warnings,
        "consistency_note": consistency,
    }
    return analysis


@app.post("/api/attachments")
async def upload_attachments(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    if len(files) > 4:
        raise HTTPException(status_code=400, detail="Maximum 4 photographic attachments allowed per grievance.")

    existing = repo.list_all()
    saved: List[Dict[str, Any]] = []
    for f in files:
        content_type = (f.content_type or "").lower()
        if content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{content_type}'. Only JPEG, PNG, WebP, and GIF images are accepted.",
            )
        raw = await f.read()
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=400, detail=f"Image '{f.filename}' exceeds 5 MB size limit.")
        if len(raw) == 0:
            raise HTTPException(status_code=400, detail=f"Image '{f.filename}' is empty.")

        ext = ALLOWED_IMAGE_TYPES[content_type]
        safe_name = f"{uuid.uuid4().hex}{ext}"
        dest = os.path.join(UPLOADS_DIR, safe_name)
        with open(dest, "wb") as out:
            out.write(raw)

        orig_name = os.path.basename(f.filename or safe_name)
        try:
            img_info = analyze_uploaded_image(raw, orig_name, existing_records=existing)
        except Exception:
            if os.path.exists(dest):
                os.remove(dest)
            raise HTTPException(
                status_code=400,
                detail=f"File '{orig_name}' is not a valid or readable image.",
            )

        saved.append(
            {
                "filename": safe_name,
                "url": f"/uploads/{safe_name}",
                "original_name": orig_name,
                "size_bytes": len(raw),
                "mime_type": content_type,
                "dhash": img_info["dhash"],
                "dimensions": img_info["dimensions"],
                "quality_status": img_info["quality_status"],
                "quality_warnings": img_info["quality_warnings"],
                "exif_gps": img_info["exif_gps"],
                "suggested_category": img_info["suggested_category"],
                "visual_confidence": img_info["visual_confidence"],
                "visual_observations": img_info["visual_observations"],
                "duplicate_photo_match": img_info["duplicate_photo_match"],
            }
        )

    return {"attachments": saved}


@app.post("/api/helpdesk/chat")
def helpdesk_chat(req: HelpdeskChatRequest) -> Dict[str, Any]:
    return process_helpdesk_query(
        message=req.message,
        repo=repo,
        analyzer=analyzer,
        ui_language=req.ui_language or "en",
        last_reference_id=req.last_reference_id,
    )


@app.get("/api/otp/status")
def get_otp_status() -> Dict[str, Any]:
    return {
        "smtp_configured": is_smtp_configured(),
        "provider": "Google SMTP",
    }


@app.post("/api/otp/send")
def send_email_otp(req: OtpSendRequest) -> Dict[str, Any]:
    clean_email = req.email.strip()
    if not is_valid_email(clean_email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    otp_code = generate_otp_code()
    otp_id = repo.create_email_otp(clean_email, hash_otp(clean_email, otp_code), ttl_seconds=600)
    ok, detail = send_otp_email(clean_email, otp_code, req.citizen_name)
    if not ok:
        repo.delete_email_otp(otp_id)
        status_code = 503 if "not configured" in detail else 502
        raise HTTPException(status_code=status_code, detail=detail)
    return {
        "status": "sent",
        "masked_email": mask_contact(clean_email),
        "expires_in_seconds": 600,
    }


@app.post("/api/otp/verify")
def verify_email_otp(req: OtpVerifyRequest) -> Dict[str, Any]:
    clean_email = req.email.strip()
    if not is_valid_email(clean_email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    clean_code = req.otp_code.strip()
    ok, msg, token = repo.verify_email_otp(clean_email, hash_otp(clean_email, clean_code))
    if not ok or not token:
        raise HTTPException(status_code=400, detail=msg)
    return {
        "status": "verified",
        "otp_verification_token": token,
        "masked_email": mask_contact(clean_email),
    }


@app.post("/api/grievances", status_code=201)
def create_grievance(req: GrievanceCreateRequest) -> Dict[str, Any]:
    global cached_topics
    payload_dict = req.model_dump()
    effective_email = (req.citizen_email or "").strip()
    if not effective_email and "@" in (req.citizen_contact or ""):
        effective_email = (req.citizen_contact or "").strip()

    email_verified = False
    if req.otp_verification_token:
        if not effective_email or not repo.consume_otp_token(effective_email, req.otp_verification_token):
            raise HTTPException(status_code=400, detail="Email OTP verification is invalid or expired. Please request a new code.")
        email_verified = True
    elif is_smtp_configured() and effective_email:
        raise HTTPException(status_code=400, detail="Please verify your email OTP before submitting the grievance.")

    payload_dict["email_verified"] = email_verified
    if effective_email and not (payload_dict.get("citizen_contact") or "").strip():
        payload_dict["citizen_contact"] = effective_email

    existing = repo.list_all()
    analysis = analyzer.analyze(
        text=req.description,
        title=req.title,
        submitted_location=req.submitted_location,
        existing_records=existing,
        gps_latitude=req.gps_latitude,
        gps_longitude=req.gps_longitude,
    )
    cls_cat = analysis["classification"]["category"]
    urg_lvl = analysis["sentiment_urgency"]["urgency_level"]
    ward_hint = " ".join(analysis["entities"].get("wards") or []) or (req.submitted_location or "")
    duty_officer = select_duty_officer(cls_cat, ward_hint=ward_hint)
    dispatch_status = initial_dispatch_status(urg_lvl)

    created = repo.create_grievance(
        payload=payload_dict,
        analysis=analysis,
        status=dispatch_status,
        assigned_officer=duty_officer,
        resolution_notes=f"Auto-dispatched to {duty_officer} under {urg_lvl} ({analysis['sentiment_urgency']['sla_hours']}h SLA).",
    )
    all_records = repo.list_all()
    cached_topics = analyzer.refit_topics(all_records)
    if cached_topics:
        repo.update_topic_assignments(all_records, analyzer.topic_modeler.doc_topic_assignments)
    return repo.get_by_id(created["id"]) or created


@app.get("/api/notifications")
def list_notifications(
    reference_id: Optional[str] = Query(default=None),
    contact: Optional[str] = Query(default=None),
    unread_only: bool = Query(default=False),
) -> Dict[str, Any]:
    items = repo.list_notifications(reference_id=reference_id, contact=contact, unread_only=unread_only)
    unread_count = sum(1 for n in repo.list_notifications(unread_only=True, limit=100))
    return {"count": len(items), "unread_count": unread_count, "items": items}


@app.post("/api/notifications/read-all")
def mark_all_notifications_read() -> Dict[str, str]:
    repo.mark_notification_read(None)
    return {"status": "ok"}


@app.post("/api/notifications/{notif_id}/read")
def mark_notification_read(notif_id: int) -> Dict[str, str]:
    repo.mark_notification_read(notif_id)
    return {"status": "ok"}


@app.post("/api/dispatch/sla-sweep")
def trigger_sla_sweep() -> Dict[str, Any]:
    count = repo.run_sla_auto_escalation()
    return {"auto_escalated": count}


@app.post("/api/grievances/{grievance_id}/escalate")
def escalate_grievance(grievance_id: int, req: EscalateRequest) -> Dict[str, Any]:
    existing = repo.get_by_id(grievance_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Grievance not found")
    next_level = min(2, int(existing.get("escalation_level") or 0) + 1)
    updated = repo.update_grievance(
        grievance_id,
        {
            "escalated": 1,
            "escalation_level": next_level,
            "escalation_reason": req.reason,
            "urgency_level": "Critical" if existing["urgency_level"] in {"High", "Medium"} else existing["urgency_level"],
        },
        actor="Appellate Escalation Desk",
    )
    return updated  # type: ignore[return-value]


@app.post("/api/grievances/{grievance_id}/feedback")
def submit_citizen_feedback(grievance_id: int, req: CitizenFeedbackRequest) -> Dict[str, Any]:
    existing = repo.get_by_id(grievance_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Grievance not found")

    updates: Dict[str, Any] = {
        "citizen_rating": req.rating,
        "citizen_feedback": req.comments or ("Satisfied with resolution." if req.satisfied else "Dissatisfied; grievance reopened."),
    }
    if not req.satisfied:
        next_level = min(2, max(1, int(existing.get("escalation_level") or 0) + 1))
        updates["status"] = "Open"
        updates["escalated"] = 1
        updates["escalation_level"] = next_level
        updates["escalation_reason"] = req.comments or "Reopened by citizen due to unsatisfactory resolution."

    updated = repo.update_grievance(grievance_id, updates, actor=existing["citizen_name"])
    return updated  # type: ignore[return-value]


@app.post("/api/grievances/{grievance_id}/resolve-cluster")
def resolve_grievance_cluster(grievance_id: int, req: GrievanceUpdateRequest) -> Dict[str, Any]:
    primary = repo.get_by_id(grievance_id)
    if not primary:
        raise HTTPException(status_code=404, detail="Grievance not found")

    notes = req.resolution_notes or "Issue resolved on site; consolidated duplicate tickets closed together."
    officer = req.assigned_officer or primary.get("assigned_officer") or "Department Nodal Officer"
    updated_primary = repo.update_grievance(
        grievance_id,
        {"status": "Resolved", "assigned_officer": officer, "resolution_notes": notes},
        actor=officer,
    )
    all_items = repo.list_all()
    closed_children = 0
    for child in all_items:
        if child.get("parent_grievance_id") == grievance_id and child["status"] != "Resolved":
            repo.update_grievance(
                int(child["id"]),
                {
                    "status": "Resolved",
                    "assigned_officer": officer,
                    "resolution_notes": f"Resolved via consolidated primary grievance {primary['reference_id']}: {notes}",
                },
                actor=officer,
            )
            closed_children += 1
    return {"primary": updated_primary, "linked_closed_count": closed_children}


@app.patch("/api/grievances/{grievance_id}")
def update_grievance(grievance_id: int, req: GrievanceUpdateRequest) -> Dict[str, Any]:
    updates = req.model_dump(exclude_none=True)
    if "category" in updates and updates["category"] in DEPARTMENTS:
        dept = DEPARTMENTS[updates["category"]]
        updates["department_code"] = dept["code"]
        updates["department_office"] = dept["office"]
        updates["department_desk"] = dept["desk"]

    updated = repo.update_grievance(grievance_id, updates)
    if not updated:
        raise HTTPException(status_code=404, detail="Grievance not found")
    return updated


@app.post("/api/grievances/batch")
def batch_triage(req: BatchTriageRequest) -> Dict[str, Any]:
    updated_items = []
    updates = {k: v for k, v in req.model_dump(exclude={"ids"}).items() if v is not None}
    for gid in req.ids:
        res = repo.update_grievance(gid, updates)
        if res:
            updated_items.append(res)
    return {"updated_count": len(updated_items), "items": updated_items}


def _filter_by_timeframe(records: List[Dict[str, Any]], timeframe: str) -> List[Dict[str, Any]]:
    if timeframe not in {"24h", "7d"}:
        return records
    cutoff = datetime.now(timezone.utc) - (timedelta(hours=24) if timeframe == "24h" else timedelta(days=7))
    out: List[Dict[str, Any]] = []
    for r in records:
        try:
            dt = datetime.fromisoformat(r["created_at"])
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if dt >= cutoff:
                out.append(r)
        except Exception:
            out.append(r)
    return out


@app.get("/api/analytics")
def get_analytics(
    department: Optional[str] = Query(default=None),
    timeframe: str = Query(default="all"),
) -> Dict[str, Any]:
    global cached_topics
    all_records = repo.list_all()
    if all_records and not cached_topics:
        cached_topics = analyzer.refit_topics(all_records)

    tf_records = _filter_by_timeframe(all_records, timeframe)
    records = tf_records
    if department and department != "All":
        records = [r for r in records if r["category"] == department]

    total = len(records)
    status_counts = Counter(r["status"] for r in records)
    urgency_counts = Counter(r["urgency_level"] for r in records)
    lang_counts = Counter(r["language_name"] for r in records)

    dept_breakdown: List[Dict[str, Any]] = []
    for dept_name, meta in DEPARTMENTS.items():
        dept_recs = [r for r in tf_records if r["category"] == dept_name]
        d_total = len(dept_recs)
        d_resolved = sum(1 for r in dept_recs if r["status"] == "Resolved")
        d_overdue = sum(1 for r in dept_recs if r.get("is_sla_breached"))
        dept_breakdown.append(
            {
                "department": dept_name,
                "code": meta["code"],
                "office": meta["office"],
                "helpline": meta["helpline"],
                "total": d_total,
                "open_active": sum(1 for r in dept_recs if r["status"] != "Resolved"),
                "critical_high": sum(1 for r in dept_recs if r["urgency_level"] in {"Critical", "High"} and r["status"] != "Resolved"),
                "sla_overdue": d_overdue,
                "resolved": d_resolved,
                "resolution_rate_pct": round((d_resolved / d_total) * 100, 1) if d_total else 0.0,
            }
        )
    dept_breakdown.sort(key=lambda x: x["total"], reverse=True)

    # Locality / Ward hotspots
    loc_counter: Counter = Counter()
    asset_counter: Counter = Counter()
    for r in records:
        ents = r.get("entities") or {}
        for loc in ents.get("locations") or []:
            clean_loc = loc.split(",")[0].strip()
            if clean_loc:
                loc_counter[clean_loc] += 1
        for asset in ents.get("infrastructure_assets") or []:
            asset_counter[asset] += 1

    duplicate_records = [r for r in records if r["is_duplicate"] or r["match_status"] == "Related"]
    resolved_count = status_counts.get("Resolved", 0)
    sla_breached_count = sum(1 for r in records if r.get("is_sla_breached"))

    return {
        "summary": {
            "total": total,
            "open_active": sum(1 for r in records if r["status"] != "Resolved"),
            "critical_count": urgency_counts.get("Critical", 0),
            "high_count": urgency_counts.get("High", 0),
            "resolved_count": resolved_count,
            "resolution_rate_pct": round((resolved_count / total) * 100, 1) if total else 0.0,
            "sla_compliance_pct": round(((total - sla_breached_count) / total) * 100, 1) if total else 100.0,
            "duplicates_detected": len(duplicate_records),
            "sla_breached_count": sla_breached_count,
            "escalated_count": sum(1 for r in records if r.get("escalated")),
            "regional_language_count": sum(1 for r in records if r["language_code"] != "en"),
        },
        "status_distribution": {
            st: status_counts.get(st, 0) for st in ["Open", "Assigned", "In Progress", "Resolved"]
        },
        "urgency_distribution": {
            lvl: urgency_counts.get(lvl, 0) for lvl in ["Critical", "High", "Medium", "Low"]
        },
        "department_breakdown": dept_breakdown,
        "language_distribution": [
            {"language": lang, "count": cnt} for lang, cnt in lang_counts.most_common()
        ],
        "topics": cached_topics,
        "hotspots": [{"location": loc, "count": cnt} for loc, cnt in loc_counter.most_common(8)],
        "top_assets": [{"asset": asset, "count": cnt} for asset, cnt in asset_counter.most_common(8)],
        "duplicate_links": [
            {
                "id": r["id"],
                "reference_id": r["reference_id"],
                "title": r["title"],
                "language_name": r["language_name"],
                "match_status": r["match_status"],
                "best_similarity": r["best_similarity"],
                "parent_reference_id": r["parent_reference_id"],
                "category": r["category"],
            }
            for r in duplicate_records
        ],
    }


@app.get("/api/charter")
def get_citizen_charter() -> Dict[str, Any]:
    """Public-facing Citizen Charter, SLA Standards, and Official Department Directory."""
    return {
        "departments": [
            {"name": name, **info} for name, info in DEPARTMENTS.items()
        ],
        "sla_tiers": [
            {
                "tier": "Critical",
                "target_hours": 4,
                "scope": "Immediate life, health, or vigilance hazards (live wires, fire/sparking, sewage in drinking water, medical emergencies, bribery).",
                "escalation": "Auto-escalated to Zonal Head & Departmental Chief Engineer after 4 hours.",
            },
            {
                "tier": "High",
                "target_hours": 24,
                "scope": "Major essential service disruptions (water/power outages, blocked drains, uncollected waste, dangerous potholes).",
                "escalation": "Escalated to Executive Engineer / Sanitary Officer after 24 hours.",
            },
            {
                "tier": "Medium",
                "target_hours": 72,
                "scope": "Standard civic maintenance (streetlight faults, footpath slabs, irregular bus services, encroachment).",
                "escalation": "Reviewed in weekly Ward Redressal Review if pending beyond 72 hours.",
            },
            {
                "tier": "Low",
                "target_hours": 120,
                "scope": "Routine administrative updates, certificate corrections, and general civic requests.",
                "escalation": "Tracked through standard 5-day departmental disposal cycle.",
            },
        ],
        "supported_languages": [
            {"code": "en", "name": "English"},
            {"code": "hi", "name": "Hindi (हिन्दी)"},
            {"code": "kn", "name": "Kannada (ಕನ್ನಡ)"},
            {"code": "ta", "name": "Tamil (தமிழ்)"},
            {"code": "te", "name": "Telugu (తెలుగు)"},
            {"code": "mr", "name": "Marathi (मराठी)"},
            {"code": "bn", "name": "Bengali (বাংলা)"},
        ],
    }
