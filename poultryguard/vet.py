"""Veterinary notification & farm-visit booking (mock integration).

Implements PDF requirement #6 (notify the vet remotely and book a farm visit
through the system).  For the proof of concept notifications are written to the
case log and an outbox file; swap `_send` for an email/SMS/WhatsApp gateway in
production.
"""
from __future__ import annotations
import json
import time
from datetime import datetime, timedelta

from . import config


OUTBOX = config.CASES_DIR / "vet_outbox.jsonl"


def _send(payload: dict):
    """Mock transport: append to an outbox file. Replace with real gateway."""
    with open(OUTBOX, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def notify_vet(db, case_id: int, vet_name: str = "On-call Vet",
               channel: str = "auto") -> str:
    case = db.get_case(case_id)
    msg = (f"[PoultryGuard] Suspected mortality — Case #{case_id}, "
           f"{case.get('farm_id')}/{case.get('house_id')}, Zone {case.get('zone')}, "
           f"age {case.get('age_days')}d, detected {case.get('detected_time')}. "
           f"Please review the attached case file.")
    report_text = ""
    rp = case.get("report_path") or ""
    if rp:
        try:
            from pathlib import Path
            if Path(rp).exists():
                report_text = Path(rp).read_text(encoding="utf-8")
        except Exception:
            report_text = ""
    _send({
        "ts": time.time(),
        "type": "notification",
        "channel": channel,
        "case_id": case_id,
        "to": vet_name,
        "message": msg,
        "snapshot_path": case.get("snapshot_path", ""),
        "clip_path": case.get("clip_path", ""),
        "report_path": rp,
        "report_text": report_text,
    })
    db.add_action(case_id, "notified", detail=f"via {channel}: {msg}", vet_name=vet_name)
    db.update_case(case_id, status="vet_notified")
    return msg


def next_slots(n: int = 3, start_hours: int = 2):
    base = datetime.now() + timedelta(hours=start_hours)
    return [(base + timedelta(hours=4 * i)).strftime("%Y-%m-%d %H:%M") for i in range(n)]


def book_visit(db, case_id: int, slot: str, vet_name: str = "On-call Vet") -> str:
    _send({"ts": time.time(), "type": "booking", "case_id": case_id,
           "to": vet_name, "slot": slot})
    db.add_action(case_id, "booked", detail=f"Farm visit booked for {slot}", vet_name=vet_name)
    db.update_case(case_id, status="visit_booked")
    return f"Visit booked for {slot} with {vet_name}"


def review_case(db, case_id: int, vet_name: str = "On-call Vet", note: str = "") -> str:
    """Step 14 - veterinary case review of the AI-compiled file."""
    db.add_action(case_id, "review", detail=note or "Vet reviewed the AI case file", vet_name=vet_name)
    db.update_case(case_id, status="under_review")
    return "Case marked as reviewed by the veterinarian"


def record_examination(db, case_id: int, findings: str, vet_name: str = "On-call Vet") -> str:
    """Step 16 - on-site veterinary examination."""
    db.add_action(case_id, "examination", detail=findings, vet_name=vet_name)
    db.update_case(case_id, status="examined")
    return "On-site examination recorded"


def schedule_follow_up(db, case_id: int, when: str, note: str = "", vet_name: str = "On-call Vet") -> str:
    """Step 19 - follow-up monitoring after treatment."""
    _send({"ts": time.time(), "type": "follow_up", "case_id": case_id, "to": vet_name, "when": when})
    db.add_action(case_id, "follow_up", detail=f"Follow-up on {when}. {note}".strip(), vet_name=vet_name)
    db.update_case(case_id, status="follow_up")
    return f"Follow-up monitoring scheduled for {when}"


def log_intervention(db, case_id: int, action: str, detail: str, vet_name: str = "Dr. Vet") -> str:
    """Steps 17-18 - log diagnosis, treatment, medication, vaccination, lab sample, or biosecurity."""
    db.add_action(case_id, action, detail=detail, vet_name=vet_name)
    if action == "diagnosis":
        db.update_case(case_id, status="examined")
    return f"Logged {action}: {detail}"


def close_case(db, case_id: int, vet_name: str = "Dr. Vet", note: str = "") -> str:
    """Step 20 - close case and update database."""
    detail = note.strip() or "Case closed and database updated"
    db.add_action(case_id, "closed", detail=detail, vet_name=vet_name)
    db.update_case(case_id, status="closed")
    return f"Case #{case_id} closed"
