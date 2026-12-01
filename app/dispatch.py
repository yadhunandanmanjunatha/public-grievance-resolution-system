"""Automated Department Duty Roster & Fast Dispatch Routing."""

from __future__ import annotations

from typing import Dict, List


DUTY_ROSTER: Dict[str, List[str]] = {
    "Water Supply & Sewerage": [
        "K. Venkatesh (Asst. Engineer, WSSB)",
        "R. Savitha (Hydraulic Inspector, WSSB)",
    ],
    "Roads & Public Works": [
        "M. Srinivas (Asst. Executive Engineer, PWD)",
        "S. Deshpande (Road Maintenance Inspector)",
    ],
    "Electricity & Street Lighting": [
        "S. Karthik (Junior Engineer, Grid Ops)",
        "A. K. Verma (Substation Duty Officer)",
    ],
    "Sanitation & Solid Waste": [
        "R. Meena (Senior Sanitary Inspector)",
        "P. Narayanan (Ward Conservancy Officer)",
    ],
    "Public Health & Hospitals": [
        "Dr. P. Rao (District Medical Nodal Officer)",
        "Dr. S. Kulkarni (Epidemic & PHC Coordinator)",
    ],
    "Public Transport & Traffic": [
        "Insp. N. Kulkarni (Traffic Signal Cell)",
        "D. Subramanian (Depot Operations Supervisor)",
    ],
    "Public Safety & Enforcement": [
        "V. Patil (Zonal Enforcement Inspector)",
        "SI R. Gowda (Civic Patrol Liaison)",
    ],
    "Revenue, Ration & Civic Records": [
        "T. Lakshmi (Tahsildar / Citizen Services)",
        "Vigilance Desk (Revenue Directorate)",
    ],
}


def select_duty_officer(category: str, ward_hint: str = "") -> str:
    """Select an appropriate duty officer deterministically based on department & ward."""
    officers = DUTY_ROSTER.get(category) or ["Central Control Duty Officer"]
    idx = sum(ord(ch) for ch in (ward_hint or "")) % len(officers)
    return officers[idx]


def initial_dispatch_status(urgency_level: str) -> str:
    """Fast-track Critical emergencies directly to In Progress; others to Assigned."""
    if urgency_level == "Critical":
        return "In Progress"
    return "Assigned"
