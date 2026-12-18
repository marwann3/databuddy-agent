"""Ticket management tools: create a data request ticket and check its status.

Tickets are stored in a small JSON file, so no database is needed. Use them when a user
needs something the dataset cannot answer (for example profit, which needs cost data).
"""
import json
from datetime import datetime

from src import config

VALID_PRIORITIES = ["low", "medium", "high"]
VALID_STATUSES = ["open", "in_progress", "resolved"]
SLA_DAYS = {"high": 2, "medium": 5, "low": 10}  # target working days, see knowledge base


def _read() -> list:
    path = config.TICKETS_PATH
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _write(tickets: list) -> None:
    config.TICKETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.TICKETS_PATH.write_text(json.dumps(tickets, indent=2, ensure_ascii=False), encoding="utf-8")


def _describe(t: dict) -> str:
    return (f"{t['id']} | status: {t['status']} | priority: {t['priority']} | "
            f"title: {t['title']} | created: {t['created_at']} | "
            f"target: {SLA_DAYS[t['priority']]} working days\nDescription: {t['description']}")


def create_ticket(title: str, description: str, priority: str = "medium",
                  requester: str = "business user") -> str:
    """Create a data request ticket for the data team. Use it only after you know a clear
    title, a description of what is needed and the priority (low, medium or high).
    Returns the new ticket id, for example DB-0001."""
    title, description = (title or "").strip(), (description or "").strip()
    priority = (priority or "").strip().lower()
    if not title or not description:
        return "Error: a ticket needs both a title and a description. Ask the user for the missing part."
    if priority not in VALID_PRIORITIES:
        return f"Error: priority '{priority}' is invalid. Use one of: {VALID_PRIORITIES}"
    tickets = _read()
    ticket = {"id": f"DB-{len(tickets) + 1:04d}", "title": title, "description": description,
              "priority": priority, "status": "open", "requester": requester,
              "created_at": datetime.now().isoformat(timespec="seconds")}
    tickets.append(ticket)
    _write(tickets)
    return (f"Ticket {ticket['id']} created. Priority: {priority} "
            f"(target resolution: {SLA_DAYS[priority]} working days). Status: open.")


def get_ticket_status(ticket_id: str) -> str:
    """Look up one ticket by its id (format DB-0001) and report its status, priority and details."""
    wanted = (ticket_id or "").strip().upper()
    tickets = _read()
    for t in tickets:
        if t["id"] == wanted:
            return _describe(t)
    ids = [t["id"] for t in tickets]
    return f"Error: ticket '{ticket_id}' was not found. Existing ticket ids: {ids}"


def list_tickets(status: str = "") -> str:
    """List tickets, optionally only those with a given status (open, in_progress, resolved)."""
    status = (status or "").strip().lower()
    if status and status not in VALID_STATUSES:
        return f"Error: status '{status}' is invalid. Use one of: {VALID_STATUSES} or leave it empty."
    tickets = [t for t in _read() if not status or t["status"] == status]
    if not tickets:
        return "No tickets found."
    return f"{len(tickets)} ticket(s):\n" + "\n".join(
        f"{t['id']} | {t['status']} | {t['priority']} | {t['title']}" for t in tickets)


# --- helpers that are NOT given to agents (used by the demo and the evaluation) ---------
def update_ticket_status(ticket_id: str, status: str) -> str:
    """Simulate the data team working on a ticket."""
    if status not in VALID_STATUSES:
        return f"Error: status must be one of {VALID_STATUSES}"
    tickets = _read()
    for t in tickets:
        if t["id"] == ticket_id.strip().upper():
            t["status"] = status
            _write(tickets)
            return f"{t['id']} is now {status}."
    return f"Error: ticket '{ticket_id}' was not found."


def reset_tickets(seed_demo_ticket: bool = False) -> None:
    """Empty the ticket store; optionally add DB-0001 (in progress) so status checks have data."""
    _write([])
    if seed_demo_ticket:
        create_ticket("Add product cost column to sales data",
                      "Finance needs unit cost per product to calculate profit margin.",
                      "high", requester="finance team")
        update_ticket_status("DB-0001", "in_progress")


def count_tickets() -> int:
    return len(_read())


TICKET_TOOLS = [create_ticket, get_ticket_status, list_tickets]
