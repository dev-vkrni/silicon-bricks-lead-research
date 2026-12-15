import sys
import db

# Avoid crashes on symbols the Windows console can't show
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

rows = db.get_connection().execute(
    "SELECT company, fit_score, score_reason, angle, email_subject, email_draft "
    "FROM leads WHERE status = 'drafted'"
).fetchall()

for r in rows:
    print("=" * 60)
    for key in r.keys():
        print(f"{key.upper()}:\n{r[key]}\n")
