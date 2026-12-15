"""
Export a read-only snapshot of the leads for the public demo dashboard.

Run it with:
    python export_demo.py

It writes demo/leads_demo.csv with every column except page_text
(the raw scraped source text is not published).
"""

from pathlib import Path

import pandas as pd

import db

DEMO_CSV = Path(__file__).parent / "demo" / "leads_demo.csv"


def main():
    conn = db.get_connection()
    leads = pd.read_sql_query("SELECT * FROM leads", conn)
    conn.close()

    leads = leads.drop(columns=["page_text"], errors="ignore")

    DEMO_CSV.parent.mkdir(exist_ok=True)
    leads.to_csv(DEMO_CSV, index=False)
    print(f"Exported {len(leads)} leads to {DEMO_CSV}")


if __name__ == "__main__":
    main()
