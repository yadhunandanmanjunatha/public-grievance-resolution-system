"""SQLite persistence layer for grievances, audit logs, and NLP metadata."""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from .nlp.pipeline import GrievanceNLPAnalyzer
from .seed_data import SEED_GRIEVANCES


def mask_contact(contact: Optional[str]) -> str:
    """Redact phone numbers and email addresses for citizen privacy."""
    val = (contact or "").strip()
    if not val:
        return ""
    if "@" in val:
        local, domain = val.split("@", 1)
        prefix = local[0] if local else "*"
        return f"{prefix}***@{domain}"
    digits = re.sub(r"\D", "", val)
    if len(digits) >= 4:
        return f"******{digits[-4:]}"
    return "******"


DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "grievances.db")


class GrievanceRepository:
    """Handles SQLite storage, querying, and lifecycle updates for grievances."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS grievances (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reference_id TEXT UNIQUE NOT NULL,
                    citizen_name TEXT NOT NULL,
                    citizen_contact TEXT,
                    title TEXT,
                    description TEXT NOT NULL,
                    submitted_location TEXT,
                    language_code TEXT NOT NULL,
                    language_name TEXT NOT NULL,
                    language_info_json TEXT NOT NULL,
                    canonical_text TEXT NOT NULL,
                    category TEXT NOT NULL,
                    classification_confidence REAL NOT NULL,
                    department_code TEXT NOT NULL,
                    department_office TEXT NOT NULL,
                    department_desk TEXT NOT NULL,
                    top_predictions_json TEXT NOT NULL,
                    polarity REAL NOT NULL,
                    sentiment_label TEXT NOT NULL,
                    distress_score REAL NOT NULL,
                    urgency_score INTEGER NOT NULL,
                    urgency_level TEXT NOT NULL,
                    sla_hours INTEGER NOT NULL,
                    sla_due_at TEXT NOT NULL,
                    urgency_drivers_json TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    topic_id INTEGER NOT NULL,
                    topic_label TEXT NOT NULL,
                    topic_keywords_json TEXT NOT NULL,
                    is_duplicate INTEGER NOT NULL DEFAULT 0,
                    match_status TEXT NOT NULL DEFAULT 'Unique',
                    best_similarity REAL NOT NULL DEFAULT 0.0,
                    parent_grievance_id INTEGER,
                    parent_reference_id TEXT,
                    duplicate_matches_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Open',
                    assigned_officer TEXT DEFAULT '',
                    resolution_notes TEXT DEFAULT '',
                    attachments_json TEXT NOT NULL DEFAULT '[]',
                    gps_latitude REAL,
                    gps_longitude REAL,
                    gps_accuracy_m REAL,
                    escalated INTEGER NOT NULL DEFAULT 0,
                    escalation_reason TEXT DEFAULT '',
                    escalation_level INTEGER NOT NULL DEFAULT 0,
                    citizen_rating INTEGER,
                    citizen_feedback TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS grievance_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    grievance_id INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS grievance_notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    grievance_id INTEGER NOT NULL,
                    reference_id TEXT NOT NULL,
                    recipient_name TEXT NOT NULL,
                    recipient_contact TEXT DEFAULT '',
                    channel TEXT NOT NULL DEFAULT 'Portal & SMS Alert',
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    is_read INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS email_otps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL,
                    otp_hash TEXT NOT NULL,
                    verification_token TEXT DEFAULT '',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    verified INTEGER NOT NULL DEFAULT 0,
                    used INTEGER NOT NULL DEFAULT 0,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(grievances)").fetchall()}
            migrations = {
                "attachments_json": "TEXT NOT NULL DEFAULT '[]'",
                "gps_latitude": "REAL",
                "gps_longitude": "REAL",
                "gps_accuracy_m": "REAL",
                "escalated": "INTEGER NOT NULL DEFAULT 0",
                "escalation_reason": "TEXT DEFAULT ''",
                "escalation_level": "INTEGER NOT NULL DEFAULT 0",
                "citizen_rating": "INTEGER",
                "citizen_feedback": "TEXT DEFAULT ''",
                "email_verified": "INTEGER NOT NULL DEFAULT 0",
            }
            for col_name, col_def in migrations.items():
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE grievances ADD COLUMN {col_name} {col_def}")
            conn.commit()

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM grievances").fetchone()
            return int(row["cnt"])

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["language_info"] = json.loads(d.pop("language_info_json"))
        d["top_predictions"] = json.loads(d.pop("top_predictions_json"))
        d["urgency_drivers"] = json.loads(d.pop("urgency_drivers_json"))
        d["entities"] = json.loads(d.pop("entities_json"))
        d["topic_keywords"] = json.loads(d.pop("topic_keywords_json"))
        d["duplicate_matches"] = json.loads(d.pop("duplicate_matches_json"))
        d["attachments"] = json.loads(d.pop("attachments_json", "[]") or "[]")
        d["citizen_contact_masked"] = mask_contact(d.get("citizen_contact"))
        d["citizen_contact"] = d["citizen_contact_masked"]
        if isinstance(d.get("entities"), dict) and d["entities"].get("phone_numbers"):
            d["entities"]["phone_numbers"] = [mask_contact(p) for p in d["entities"]["phone_numbers"]]
        d["is_duplicate"] = bool(d["is_duplicate"])
        d["escalated"] = bool(d.get("escalated", 0))
        d["email_verified"] = bool(d.get("email_verified", 0))
        d["escalation_level"] = int(d.get("escalation_level") or 0)
        level_labels = {
            0: "Designated Officer (Level 0)",
            1: "First Appellate Authority (Level 1)",
            2: "Second Appellate Authority (Level 2)",
        }
        d["appellate_authority"] = level_labels.get(d["escalation_level"], "Appellate Authority")

        # Dynamic SLA status
        try:
            due_dt = datetime.fromisoformat(d["sla_due_at"])
            now_dt = datetime.now(timezone.utc)
            if due_dt.tzinfo is None:
                due_dt = due_dt.replace(tzinfo=timezone.utc)
            rem_hours = round((due_dt - now_dt).total_seconds() / 3600.0, 1)
        except Exception:
            rem_hours = 0.0
        d["sla_remaining_hours"] = rem_hours
        d["is_sla_breached"] = (d["status"] != "Resolved") and (rem_hours < 0)
        return d

    def list_all(
        self,
        status: Optional[str] = None,
        category: Optional[str] = None,
        urgency_level: Optional[str] = None,
        language_code: Optional[str] = None,
        duplicates_only: bool = False,
        sla_breached_only: bool = False,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM grievances WHERE 1=1"
        params: List[Any] = []

        if status and status != "All":
            query += " AND status = ?"
            params.append(status)
        if category and category != "All":
            query += " AND category = ?"
            params.append(category)
        if urgency_level and urgency_level != "All":
            query += " AND urgency_level = ?"
            params.append(urgency_level)
        if language_code and language_code != "All":
            query += " AND language_code = ?"
            params.append(language_code)
        if duplicates_only:
            query += " AND (is_duplicate = 1 OR match_status = 'Related')"
        if search and search.strip():
            like = f"%{search.strip()}%"
            query += " AND (reference_id LIKE ? OR title LIKE ? OR description LIKE ? OR submitted_location LIKE ? OR citizen_name LIKE ? OR canonical_text LIKE ?)"
            params.extend([like, like, like, like, like, like])

        query += " ORDER BY escalated DESC, CASE urgency_level WHEN 'Critical' THEN 1 WHEN 'High' THEN 2 WHEN 'Medium' THEN 3 ELSE 4 END, urgency_score DESC, created_at DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        items = [self._row_to_dict(r) for r in rows]

        # Count how many duplicate reports point to each primary grievance
        parent_counts: Dict[int, int] = {}
        for item in items:
            pid = item.get("parent_grievance_id")
            if pid and item.get("is_duplicate"):
                parent_counts[int(pid)] = parent_counts.get(int(pid), 0) + 1
        for item in items:
            item["linked_duplicates_count"] = parent_counts.get(int(item["id"]), 0)

        if sla_breached_only:
            items = [i for i in items if i.get("is_sla_breached")]
        return items

    def get_history(self, grievance_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, grievance_id, action, actor, details, created_at FROM grievance_history WHERE grievance_id = ? ORDER BY id ASC",
                (grievance_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def _add_history(self, conn: sqlite3.Connection, grievance_id: int, action: str, actor: str, details: str, ts: datetime) -> None:
        conn.execute(
            "INSERT INTO grievance_history (grievance_id, action, actor, details, created_at) VALUES (?, ?, ?, ?, ?)",
            (grievance_id, action, actor, details, ts.isoformat()),
        )

    def _add_notification(
        self,
        conn: sqlite3.Connection,
        grievance_id: int,
        reference_id: str,
        recipient_name: str,
        recipient_contact: str,
        title: str,
        message: str,
        ts: datetime,
        channel: str = "Portal & SMS Alert",
    ) -> None:
        conn.execute(
            """
            INSERT INTO grievance_notifications (
                grievance_id, reference_id, recipient_name, recipient_contact,
                channel, title, message, is_read, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (grievance_id, reference_id, recipient_name, recipient_contact or "", channel, title, message, ts.isoformat()),
        )

    def list_notifications(
        self,
        reference_id: Optional[str] = None,
        contact: Optional[str] = None,
        unread_only: bool = False,
        limit: int = 40,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM grievance_notifications WHERE 1=1"
        params: List[Any] = []
        if reference_id and reference_id.strip():
            query += " AND UPPER(reference_id) = UPPER(?)"
            params.append(reference_id.strip())
        if contact and contact.strip():
            like = f"%{contact.strip()}%"
            query += " AND (recipient_contact LIKE ? OR recipient_name LIKE ? OR reference_id LIKE ?)"
            params.extend([like, like, like])
        if unread_only:
            query += " AND is_read = 0"
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        res = []
        for r in rows:
            item = dict(r)
            item["recipient_contact"] = mask_contact(item.get("recipient_contact"))
            item["is_read"] = bool(item["is_read"])
            res.append(item)
        return res

    def mark_notification_read(self, notif_id: Optional[int] = None) -> None:
        with self._connect() as conn:
            if notif_id is None:
                conn.execute("UPDATE grievance_notifications SET is_read = 1")
            else:
                conn.execute("UPDATE grievance_notifications SET is_read = 1 WHERE id = ?", (notif_id,))
            conn.commit()

    def get_by_id(self, grievance_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM grievances WHERE id = ?", (grievance_id,)).fetchone()
        if not row:
            return None
        d = self._row_to_dict(row)
        d["history"] = self.get_history(int(d["id"]))
        d["notifications"] = self.list_notifications(reference_id=d["reference_id"], limit=10)
        return d

    def get_by_reference_id(self, reference_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM grievances WHERE UPPER(reference_id) = UPPER(?)",
                (reference_id.strip(),),
            ).fetchone()
        if not row:
            return None
        d = self._row_to_dict(row)
        d["history"] = self.get_history(int(d["id"]))
        d["notifications"] = self.list_notifications(reference_id=d["reference_id"], limit=10)
        return d

    def _next_reference_id(self, conn: sqlite3.Connection) -> str:
        row = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 AS next_id FROM grievances").fetchone()
        next_num = int(row["next_id"])
        year = datetime.now(timezone.utc).year
        return f"GRV-{year}-{next_num:04d}"

    def create_grievance(
        self,
        payload: Dict[str, Any],
        analysis: Dict[str, Any],
        status: str = "Open",
        assigned_officer: str = "",
        resolution_notes: str = "",
        created_at: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        now = created_at or datetime.now(timezone.utc)
        sent = analysis["sentiment_urgency"]
        cls_info = analysis["classification"]
        lang = analysis["language"]
        topic = analysis["topic"]
        dups = analysis["duplicates"]
        sla_due = now + timedelta(hours=int(sent["sla_hours"]))

        with self._connect() as conn:
            ref_id = self._next_reference_id(conn)
            cur = conn.execute(
                """
                INSERT INTO grievances (
                    reference_id, citizen_name, citizen_contact, title, description, submitted_location,
                    language_code, language_name, language_info_json, canonical_text,
                    category, classification_confidence, department_code, department_office, department_desk, top_predictions_json,
                    polarity, sentiment_label, distress_score, urgency_score, urgency_level, sla_hours, sla_due_at, urgency_drivers_json,
                    entities_json, topic_id, topic_label, topic_keywords_json,
                    is_duplicate, match_status, best_similarity, parent_grievance_id, parent_reference_id, duplicate_matches_json,
                    status, assigned_officer, resolution_notes, attachments_json, gps_latitude, gps_longitude, gps_accuracy_m, email_verified, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ref_id,
                    payload["citizen_name"],
                    payload.get("citizen_contact", ""),
                    payload.get("title", ""),
                    payload["description"],
                    payload.get("submitted_location", ""),
                    lang["code"],
                    lang["name"],
                    json.dumps(lang, ensure_ascii=False),
                    analysis["canonical_text"],
                    cls_info["category"],
                    cls_info["confidence"],
                    cls_info["department_code"],
                    cls_info["department_office"],
                    cls_info["department_desk"],
                    json.dumps(cls_info["top_predictions"], ensure_ascii=False),
                    sent["polarity"],
                    sent["sentiment_label"],
                    sent["distress_score"],
                    sent["urgency_score"],
                    sent["urgency_level"],
                    sent["sla_hours"],
                    sla_due.isoformat(),
                    json.dumps(sent["urgency_drivers"], ensure_ascii=False),
                    json.dumps(analysis["entities"], ensure_ascii=False),
                    topic["topic_id"],
                    topic["topic_label"],
                    json.dumps(topic["keywords"], ensure_ascii=False),
                    1 if dups["is_duplicate"] else 0,
                    dups["match_status"],
                    dups["best_similarity"],
                    dups["parent_grievance_id"],
                    dups["parent_reference_id"],
                    json.dumps(dups["matches"], ensure_ascii=False),
                    status,
                    assigned_officer,
                    resolution_notes,
                    json.dumps(payload.get("attachments") or [], ensure_ascii=False),
                    payload.get("gps_latitude"),
                    payload.get("gps_longitude"),
                    payload.get("gps_accuracy_m"),
                    1 if payload.get("email_verified") else 0,
                    now.isoformat(),
                    now.isoformat(),
                ),
            )
            new_id = cur.lastrowid
            self._add_history(
                conn,
                int(new_id),
                "Grievance Registered",
                payload["citizen_name"],
                f"Filed in {lang['name']}. Routed to {cls_info['category']} ({cls_info['department_code']}) under {sent['urgency_level']} ({sent['sla_hours']}h SLA).",
                now,
            )
            if dups["is_duplicate"] and dups["parent_reference_id"]:
                self._add_history(
                    conn,
                    int(new_id),
                    "Duplicate Consolidated",
                    "Automated Dispatch Engine",
                    f"Linked with existing primary grievance {dups['parent_reference_id']}.",
                    now + timedelta(minutes=1),
                )
                # Boost master grievance urgency due to multi-citizen impact
                parent_row = conn.execute(
                    "SELECT id, reference_id, citizen_name, citizen_contact, urgency_score, urgency_level FROM grievances WHERE id = ?",
                    (dups["parent_grievance_id"],),
                ).fetchone()
                if parent_row:
                    new_score = min(99, int(parent_row["urgency_score"]) + 6)
                    new_level = "Critical" if new_score >= 76 else ("High" if new_score >= 50 else parent_row["urgency_level"])
                    conn.execute(
                        "UPDATE grievances SET urgency_score = ?, urgency_level = ?, updated_at = ? WHERE id = ?",
                        (new_score, new_level, now.isoformat(), parent_row["id"]),
                    )
                    self._add_history(
                        conn,
                        int(parent_row["id"]),
                        "Multi-Citizen Report Consolidated",
                        "Automated Dispatch Engine",
                        f"Additional citizen report {ref_id} linked; priority score raised to {new_score}/100 ({new_level}).",
                        now + timedelta(minutes=1),
                    )
                    self._add_notification(
                        conn,
                        int(parent_row["id"]),
                        parent_row["reference_id"],
                        parent_row["citizen_name"],
                        parent_row["citizen_contact"] or "",
                        f"Priority Boosted ({parent_row['reference_id']})",
                        f"Another citizen reported the same issue ({ref_id}). Priority escalated to {new_level} for faster dispatch.",
                        now + timedelta(minutes=1),
                    )

            if status != "Open":
                self._add_history(
                    conn,
                    int(new_id),
                    f"Auto-Dispatched ({status})",
                    assigned_officer or "Department Nodal Officer",
                    resolution_notes or f"Assigned to {assigned_officer or 'field unit'} for immediate action.",
                    now + timedelta(minutes=2),
                )

            # Citizen Acknowledgement & Dispatch Notification
            officer_note = f" Assigned to {assigned_officer}." if assigned_officer else ""
            dup_note = f" Linked to active ticket {dups['parent_reference_id']}." if dups["is_duplicate"] and dups["parent_reference_id"] else ""
            self._add_notification(
                conn,
                int(new_id),
                ref_id,
                payload["citizen_name"],
                payload.get("citizen_contact", ""),
                f"Grievance Registered ({ref_id})",
                f"Routed to {cls_info['category']} ({sent['urgency_level']} — {sent['sla_hours']}h SLA).{officer_note}{dup_note}",
                now + timedelta(minutes=2),
            )
            conn.commit()
        return self.get_by_id(int(new_id))  # type: ignore[return-value]

    def update_grievance(self, grievance_id: int, updates: Dict[str, Any], actor: str = "Department Nodal Officer") -> Optional[Dict[str, Any]]:
        existing = self.get_by_id(grievance_id)
        if not existing:
            return None

        allowed = {
            "status", "category", "urgency_level", "assigned_officer",
            "resolution_notes", "parent_grievance_id", "department_code",
            "department_office", "department_desk", "escalated", "escalation_reason",
            "escalation_level", "citizen_rating", "citizen_feedback",
        }
        fields = {k: v for k, v in updates.items() if k in allowed and v is not None}

        if "parent_grievance_id" in updates and updates["parent_grievance_id"] is not None:
            parent = self.get_by_id(int(updates["parent_grievance_id"]))
            if parent:
                fields["is_duplicate"] = 1
                fields["match_status"] = "Duplicate"
                fields["parent_reference_id"] = parent["reference_id"]

        if not fields:
            return existing

        now = datetime.now(timezone.utc)
        fields["updated_at"] = now.isoformat()
        set_clause = ", ".join(f"{k} = ?" for k in fields)
        values = list(fields.values()) + [grievance_id]

        with self._connect() as conn:
            conn.execute(f"UPDATE grievances SET {set_clause} WHERE id = ?", values)
            notes_parts: List[str] = []
            if "status" in fields and fields["status"] != existing["status"]:
                notes_parts.append(f"Status: {existing['status']} -> {fields['status']}")
            if "category" in fields and fields["category"] != existing["category"]:
                notes_parts.append(f"Transferred to {fields['category']}")
            if "assigned_officer" in fields and fields["assigned_officer"] != existing.get("assigned_officer"):
                notes_parts.append(f"Officer: {fields['assigned_officer']}")
            if fields.get("escalated") and fields.get("escalation_level"):
                notes_parts.append(f"Escalated to Level {fields['escalation_level']} Appellate Authority")
            if fields.get("resolution_notes"):
                notes_parts.append(str(fields["resolution_notes"]))
            if fields.get("citizen_feedback"):
                notes_parts.append(f"Citizen Rating {fields.get('citizen_rating', '')}/5: {fields['citizen_feedback']}")

            if notes_parts:
                action_title = "Citizen Feedback" if "citizen_rating" in fields else (
                    "Escalated to Appellate Authority" if fields.get("escalated") and not existing.get("escalated") else "Dispatch / ATR Update"
                )
                summary_msg = " | ".join(notes_parts)
                self._add_history(conn, grievance_id, action_title, actor, summary_msg, now)
                self._add_notification(
                    conn,
                    grievance_id,
                    existing["reference_id"],
                    existing["citizen_name"],
                    existing.get("citizen_contact") or "",
                    f"Update on {existing['reference_id']}: {fields.get('status', existing['status'])}",
                    summary_msg,
                    now,
                )
                # If master grievance was resolved, also notify all linked duplicate complainants
                if fields.get("status") == "Resolved":
                    linked_dups = conn.execute(
                        "SELECT id, reference_id, citizen_name, citizen_contact FROM grievances WHERE parent_grievance_id = ?",
                        (grievance_id,),
                    ).fetchall()
                    for ld in linked_dups:
                        self._add_notification(
                            conn,
                            int(ld["id"]),
                            ld["reference_id"],
                            ld["citizen_name"],
                            ld["citizen_contact"] or "",
                            f"Linked Issue Resolved ({existing['reference_id']})",
                            f"Primary grievance {existing['reference_id']} has been resolved: {fields.get('resolution_notes') or 'Work completed by department.'}",
                            now,
                        )
            conn.commit()
        return self.get_by_id(grievance_id)

    def run_sla_auto_escalation(self) -> int:
        """Promote any active overdue grievances that haven't been escalated yet."""
        items = self.list_all(sla_breached_only=True)
        escalated_count = 0
        now = datetime.now(timezone.utc)
        for item in items:
            if int(item.get("escalation_level") or 0) == 0 and item["status"] != "Resolved":
                self.update_grievance(
                    int(item["id"]),
                    {
                        "escalated": 1,
                        "escalation_level": 1,
                        "escalation_reason": f"Auto-escalated by SLA Watchdog after exceeding {item['sla_hours']}h target.",
                    },
                    actor="Automated SLA Watchdog",
                )
                escalated_count += 1
        return escalated_count

    def update_topic_assignments(self, records: List[Dict[str, Any]], assignments: List[Dict[str, Any]]) -> None:
        with self._connect() as conn:
            for rec, topic in zip(records, assignments):
                conn.execute(
                    "UPDATE grievances SET topic_id = ?, topic_label = ?, topic_keywords_json = ? WHERE id = ?",
                    (topic["topic_id"], topic["topic_label"], json.dumps(topic["keywords"]), rec["id"]),
                )
            conn.commit()

    def seed_if_empty(self, analyzer: GrievanceNLPAnalyzer) -> List[Dict[str, Any]]:
        if self.count() > 0:
            records = self.list_all()
            topics = analyzer.refit_topics(records)
            if topics:
                self.update_topic_assignments(records, analyzer.topic_modeler.doc_topic_assignments)
            return topics

        now = datetime.now(timezone.utc)
        # Insert oldest first so newer duplicates naturally match earlier master complaints
        ordered = sorted(SEED_GRIEVANCES, key=lambda x: x["hours_ago"], reverse=True)
        for item in ordered:
            existing = self.list_all()
            analysis = analyzer.analyze(
                text=item["description"],
                title=item["title"],
                submitted_location=item["submitted_location"],
                existing_records=existing,
                gps_latitude=item.get("gps_latitude"),
                gps_longitude=item.get("gps_longitude"),
            )
            created_ts = now - timedelta(hours=int(item["hours_ago"]))
            self.create_grievance(
                payload=item,
                analysis=analysis,
                status=item["status"],
                assigned_officer=item.get("assigned_officer", ""),
                resolution_notes=item.get("resolution_notes", ""),
                created_at=created_ts,
            )

        all_records = self.list_all()
        topics = analyzer.refit_topics(all_records)
        if topics:
            self.update_topic_assignments(all_records, analyzer.topic_modeler.doc_topic_assignments)
        return topics

    def create_email_otp(self, email: str, otp_hash: str, ttl_seconds: int = 600) -> int:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(seconds=ttl_seconds)
        clean_email = email.strip().lower()
        with self._connect() as conn:
            conn.execute(
                "UPDATE email_otps SET used = 1 WHERE email = ? AND used = 0",
                (clean_email,),
            )
            cur = conn.execute(
                """
                INSERT INTO email_otps (email, otp_hash, verification_token, attempts, verified, used, expires_at, created_at)
                VALUES (?, ?, '', 0, 0, 0, ?, ?)
                """,
                (clean_email, otp_hash, expires.isoformat(), now.isoformat()),
            )
            conn.commit()
            return int(cur.lastrowid)

    def delete_email_otp(self, otp_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM email_otps WHERE id = ?", (otp_id,))
            conn.commit()

    def verify_email_otp(self, email: str, otp_hash: str) -> Tuple[bool, str, Optional[str]]:
        clean_email = email.strip().lower()
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM email_otps WHERE email = ? AND used = 0 ORDER BY id DESC LIMIT 1",
                (clean_email,),
            ).fetchone()
            if not row:
                return False, "No active OTP found for this email. Request a new code.", None
            if int(row["attempts"]) >= 5:
                conn.execute("UPDATE email_otps SET used = 1 WHERE id = ?", (row["id"],))
                conn.commit()
                return False, "Too many failed attempts. Please request a new OTP.", None

            exp = datetime.fromisoformat(row["expires_at"])
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            if now > exp:
                conn.execute("UPDATE email_otps SET used = 1 WHERE id = ?", (row["id"],))
                conn.commit()
                return False, "OTP has expired. Please request a new verification code.", None

            if not hmac.compare_digest(row["otp_hash"], otp_hash):
                new_attempts = int(row["attempts"]) + 1
                conn.execute(
                    "UPDATE email_otps SET attempts = ? WHERE id = ?",
                    (new_attempts, row["id"]),
                )
                conn.commit()
                rem = max(0, 5 - new_attempts)
                return False, f"Invalid OTP code. {rem} attempt(s) remaining.", None

            token = secrets.token_urlsafe(32)
            conn.execute(
                "UPDATE email_otps SET verified = 1, verification_token = ? WHERE id = ?",
                (token, row["id"]),
            )
            conn.commit()
            return True, "verified", token

    def consume_otp_token(self, email: str, token: str) -> bool:
        clean_email = email.strip().lower()
        clean_tok = (token or "").strip()
        if not clean_email or not clean_tok:
            return False
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM email_otps
                WHERE email = ? AND verification_token = ? AND verified = 1 AND used = 0
                ORDER BY id DESC LIMIT 1
                """,
                (clean_email, clean_tok),
            ).fetchone()
            if not row:
                return False
            exp = datetime.fromisoformat(row["expires_at"])
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            if now > exp:
                return False
            conn.execute("UPDATE email_otps SET used = 1 WHERE id = ?", (row["id"],))
            conn.commit()
            return True
