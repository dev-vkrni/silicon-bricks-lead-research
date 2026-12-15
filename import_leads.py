import sqlite3

import pandas as pd

from db import get_connection, init_db, normalize_domain

CSV_FILE = "leads.csv"
NUM_COLUMNS = 5  # company, website, city, category, source_url


# Some URLs contain commas (e.g. Wikipedia links), which splits one row into too
# many fields. Glue the extra pieces back onto the last column (source_url).
def fix_extra_commas(fields):
    last = NUM_COLUMNS - 1
    return fields[:last] + [",".join(fields[last:])]


# Read a cell as clean text. Empty cells (NaN in pandas) become "".
def clean(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


# Load leads.csv into the database, skipping invalid rows and duplicate domains.
def import_leads():
    init_db()
    df = pd.read_csv(CSV_FILE, engine="python", on_bad_lines=fix_extra_commas)

    inserted = 0
    duplicates = 0
    invalid = 0

    conn = get_connection()

    for index, row in df.iterrows():
        company = clean(row.get("company"))
        website = clean(row.get("website"))

        # Skip rows without a company or website, and say which row it was.
        # (+2 because the CSV header is line 1 and pandas starts counting at 0)
        if company == "" or website == "":
            print(f"Skipping CSV line {index + 2}: missing company or website")
            invalid += 1
            continue

        domain = normalize_domain(website)
        if domain == "":
            print(f"Skipping CSV line {index + 2}: could not read a domain from '{website}'")
            invalid += 1
            continue

        try:
            conn.execute(
                """
                INSERT INTO leads (company, website, domain, city, category, source_url)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    company,
                    website,
                    domain,
                    clean(row.get("city")),
                    clean(row.get("category")),
                    clean(row.get("source_url")),
                ),
            )
            inserted += 1
        except sqlite3.IntegrityError:
            # The domain is already in the database (it has a UNIQUE rule).
            duplicates += 1

    conn.commit()
    total = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
    conn.close()

    print()
    print(f"Rows read:               {len(df)}")
    print(f"Inserted:                {inserted}")
    print(f"Skipped as duplicates:   {duplicates}")
    print(f"Skipped as invalid:      {invalid}")
    print(f"Total leads in database: {total}")


if __name__ == "__main__":
    import_leads()
