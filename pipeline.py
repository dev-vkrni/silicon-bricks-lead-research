import argparse
import sys
import time

from db import get_connection, init_db
from enrich import run_enrich
from import_leads import import_leads
from research import run_research

# Statuses a lead reaches after being drafted. The funnel counts a lead at every stage
# it has passed, so a "sent" lead also counts as drafted and approved.
DRAFTED_OR_LATER = ("drafted", "approved", "sent", "replied")
APPROVED_OR_LATER = ("approved", "sent", "replied")
SENT_OR_LATER = ("sent", "replied")

BLOCKED_NOTE = "blocked by robots.txt"   # research.py writes this note, leaving the status as it was


# Count leads matching a WHERE clause.
def count(conn, where, params=()):
    return conn.execute(f"SELECT COUNT(*) FROM leads WHERE {where}", params).fetchone()[0]


# "status IN (?, ?, ...)" plus its parameters.
def status_in(statuses):
    return f"status IN ({', '.join('?' for _ in statuses)})", statuses


# Turn seconds into "1h 02m 03s", "2m 05s" or "4.2s".
def format_duration(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


# Print how many leads reached each stage, with the share of all leads.
def print_funnel(run_seconds):
    conn = get_connection()
    total = count(conn, "1 = 1")
    fetch_failed = count(conn, "status = 'fetch_failed'")
    blocked = count(conn, "notes = ? AND status IS NOT 'fetch_failed'", (BLOCKED_NOTE,))

    lines = [
        ("Total leads", total, ""),
        ("Researched", count(conn, "researched_at IS NOT NULL"), ""),
        ("Fetch failed / blocked", fetch_failed + blocked,
         f"({fetch_failed} failed, {blocked} blocked)"),
        ("Needs manual research", count(conn, "status = 'needs_manual_research'"), ""),
        ("Low fit", count(conn, "status = 'low_fit'"), ""),
        ("Drafted", count(conn, *status_in(DRAFTED_OR_LATER)), ""),
        ("Approved", count(conn, *status_in(APPROVED_OR_LATER)), ""),
        ("Sent", count(conn, *status_in(SENT_OR_LATER)), ""),
        ("Replied", count(conn, "status = 'replied'"), ""),
    ]
    conn.close()

    print()
    print("=" * 50)
    print("FUNNEL REPORT")
    print("=" * 50)
    for label, number, extra in lines:
        percent = f"{number / total * 100:5.1f}%" if total else "    -"
        print(f"{label:<24} {number:>5}  {percent}  {extra}".rstrip())
    print("-" * 50)
    print(f"Total run time: {format_duration(run_seconds)}")


# Print a heading before each step.
def step_heading(number, title):
    print()
    print("=" * 50)
    print(f"STEP {number}: {title}")
    print("=" * 50)


# Read the options and run import -> research -> enrich, then print the funnel report.
def main():
    parser = argparse.ArgumentParser(description="Run the full lead workflow: import, research, enrich.")
    parser.add_argument("--limit", type=int, help="research and enrich at most this many leads each")
    parser.add_argument("--skip-research", action="store_true", help="skip the website research step")
    parser.add_argument("--skip-enrich", action="store_true", help="skip the Gemini enrich step")
    args = parser.parse_args()

    # The Windows console cannot show some characters; print "?" instead of crashing.
    sys.stdout.reconfigure(errors="replace")

    start = time.perf_counter()
    enrich_ok = True
    init_db()

    # The report is printed even if a step crashes or you press Ctrl+C, since every lead
    # is saved as soon as it is processed.
    try:
        step_heading(1, "Import leads.csv")
        import_leads()

        step_heading(2, "Research leads")
        if args.skip_research:
            print("Skipped (--skip-research).")
        else:
            run_research(limit=args.limit)

        step_heading(3, "Enrich researched leads")
        if args.skip_enrich:
            print("Skipped (--skip-enrich).")
        else:
            enrich_ok = run_enrich(limit=args.limit)
    finally:
        print_funnel(time.perf_counter() - start)

    if not enrich_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
