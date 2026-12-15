import sqlite3
from pathlib import Path

# The database file lives next to this script, in the project folder.
DB_PATH = Path(__file__).parent / "leads.db"


# Open a connection to the database. Rows can be read like dictionaries: row["company"].
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# Create the "leads" table if it does not exist yet.
def init_db():
    conn = get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS leads (
            id               INTEGER PRIMARY KEY,
            company          TEXT NOT NULL,
            website          TEXT NOT NULL,
            domain           TEXT NOT NULL UNIQUE,
            city             TEXT,
            category         TEXT,
            source_url       TEXT,
            page_text        TEXT,
            research_summary TEXT,
            fit_score        INTEGER,
            score_reason     TEXT,
            angle            TEXT,
            email_subject    TEXT,
            email_draft      TEXT,
            status           TEXT DEFAULT 'new',
            follow_up_date   TEXT,
            notes            TEXT,
            researched_at    TEXT,
            created_at       TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()


# Turn a URL into a clean domain for duplicate checks.
# Example: "https://www.MahimaGroup.com/about/" -> "mahimagroup.com"
def normalize_domain(url):
    domain = url.strip().lower()

    # Remove the http:// or https:// at the start
    for prefix in ("https://", "http://"):
        if domain.startswith(prefix):
            domain = domain[len(prefix):]

    # Remove "www." at the start
    if domain.startswith("www."):
        domain = domain[len("www."):]

    # Keep only the part before the first "/" (drops any path and trailing slash)
    domain = domain.split("/")[0]

    return domain
