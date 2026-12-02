"""Google SMTP email delivery and cryptographic OTP helpers."""

from __future__ import annotations

import hashlib
import html
import os
import re
import secrets
import smtplib
import ssl
from email.message import EmailMessage
from typing import Dict, Tuple


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_FILE_PATH = os.path.join(BASE_DIR, ".env")

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def _read_dotenv() -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not os.path.isfile(ENV_FILE_PATH):
        return values
    try:
        with open(ENV_FILE_PATH, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k:
                    values[k] = v
    except Exception:
        return {}
    return values


def get_smtp_config() -> Dict[str, str]:
    """Load SMTP settings dynamically from environment variables with .env fallback."""
    dotenv = _read_dotenv()
    host = (os.environ.get("SMTP_HOST") or dotenv.get("SMTP_HOST") or "smtp.gmail.com").strip()
    port = (os.environ.get("SMTP_PORT") or dotenv.get("SMTP_PORT") or "587").strip()
    user = (os.environ.get("SMTP_USER") or dotenv.get("SMTP_USER") or "").strip()
    raw_pwd = os.environ.get("SMTP_PASSWORD") or dotenv.get("SMTP_PASSWORD") or ""
    # Google App Passwords are often copied with spaces every 4 chars
    password = re.sub(r"\s+", "", raw_pwd)
    from_name = (os.environ.get("SMTP_FROM_NAME") or dotenv.get("SMTP_FROM_NAME") or "Public Grievance Redressal Portal").strip()
    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "from_name": from_name,
    }


def is_smtp_configured() -> bool:
    cfg = get_smtp_config()
    return bool(cfg["user"] and cfg["password"] and is_valid_email(cfg["user"]))


def is_valid_email(email: str) -> bool:
    return bool(EMAIL_RE.match((email or "").strip()))


def generate_otp_code() -> str:
    return f"{secrets.randbelow(1000000):06d}"


def hash_otp(email: str, otp_code: str) -> str:
    normalized = f"{email.strip().lower()}::{otp_code.strip()}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def send_otp_email(to_email: str, otp_code: str, citizen_name: str = "Citizen") -> Tuple[bool, str]:
    """Send 6-digit verification OTP to the complainant using Google SMTP (STARTTLS or SSL)."""
    cfg = get_smtp_config()
    if not is_smtp_configured():
        return False, "Google SMTP credentials are not configured. Set SMTP_USER and SMTP_PASSWORD (Gmail App Password) in .env."

    clean_to = to_email.strip()
    safe_name = (citizen_name or "Citizen").strip()
    msg = EmailMessage()
    msg["Subject"] = f"Public Grievance Portal — Verification Code (OTP): {otp_code}"
    msg["From"] = f"{cfg['from_name']} <{cfg['user']}>"
    msg["To"] = clean_to

    plain_body = (
        f"Dear {safe_name},\n\n"
        f"Your 6-digit One-Time Password (OTP) to register your grievance on the Public Grievance Redressal Portal is:\n\n"
        f"    {otp_code}\n\n"
        f"This code is valid for 10 minutes. Do not share this OTP with anyone.\n\n"
        f"If you did not initiate this grievance submission, please ignore this email.\n\n"
        f"Regards,\n"
        f"{cfg['from_name']}\n"
        f"Helpline: 1902 / 1533\n"
    )
    html_body = f"""
    <div style="font-family:Segoe UI,Arial,sans-serif;max-width:520px;margin:0 auto;border:1px solid #d9e2ec;border-top:4px solid #1d3557;background:#ffffff;padding:20px;">
      <div style="font-size:12px;color:#5a6577;text-transform:uppercase;letter-spacing:0.04em;font-weight:700;">Directorate of Public Grievances</div>
      <h2 style="margin:6px 0 12px 0;color:#162436;font-size:18px;">Citizen Grievance Email Verification</h2>
      <p style="font-size:14px;color:#1f2937;line-height:1.5;">Dear <strong>{html.escape(safe_name)}</strong>,</p>
      <p style="font-size:14px;color:#1f2937;line-height:1.5;">
        Please enter the following 6-digit verification code (OTP) to complete registration of your grievance:
      </p>
      <div style="margin:18px 0;padding:14px;background:#f4f8fd;border:1px solid #c3d3e6;text-align:center;">
        <span style="font-size:28px;font-weight:700;letter-spacing:6px;color:#1d3557;font-family:monospace;">{otp_code}</span>
      </div>
      <p style="font-size:12.5px;color:#4b5563;line-height:1.5;">
        This OTP is valid for <strong>10 minutes</strong>. Never share this verification code with anyone.
      </p>
      <hr style="border:none;border-top:1px solid #e5e7eb;margin:16px 0;" />
      <p style="font-size:11.5px;color:#6b7280;margin:0;">{cfg['from_name']} &bull; 24x7 Citizen Helpline: 1902 / 1533</p>
    </div>
    """
    msg.set_content(plain_body)
    msg.add_alternative(html_body, subtype="html")

    port = int(cfg["port"] or 587)
    context = ssl.create_default_context()
    try:
        if port == 465:
            with smtplib.SMTP_SSL(cfg["host"], port, timeout=15, context=context) as server:
                server.ehlo()
                server.login(cfg["user"], cfg["password"])
                server.send_message(msg)
        else:
            with smtplib.SMTP(cfg["host"], port, timeout=15) as server:
                server.ehlo()
                server.starttls(context=context)
                server.ehlo()
                server.login(cfg["user"], cfg["password"])
                server.send_message(msg)
        return True, "sent_smtp"
    except smtplib.SMTPAuthenticationError:
        return (
            False,
            "Gmail SMTP authentication failed. Check that SMTP_USER is your Gmail address and SMTP_PASSWORD is a valid 16-character Google App Password (not your regular Gmail password).",
        )
    except Exception as exc:
        return False, f"Failed to send OTP via {cfg['host']}:{port}: {exc}"
