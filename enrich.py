import argparse
import json
import os
import sys
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from db import get_connection, init_db

# Same model as test_gemini.py.
MODEL = "gemini-3.5-flash"

SILICON_BRICKS_OFFER = "Silicon Bricks converts 2D building drawings into 3D models and interactive walkthroughs that developers can use to pre-sell or pre-lease projects before construction is finished."
SENDER_SIGNATURE = "[Your Name]\nSilicon Bricks"

DELAY_SECONDS = 2          # pause between two Gemini calls
MIN_PAGE_CHARS = 300       # below this, there is not enough text to qualify a lead

# If page_text contains any of these, we probably saved a bot-check or "loading" page.
BAD_PAGE_PHRASES = ("verifying", "please wait while your request", "enable javascript")

# Every field Gemini must return.
REQUIRED_FIELDS = ("research_summary", "fit_score", "score_reason", "angle",
                   "email_subject", "email_draft")


# Check whether page_text is usable. Returns a reason string if it is not, or None if it is fine.
def bad_input_reason(page_text):
    text = page_text or ""
    if len(text) < MIN_PAGE_CHARS:
        return f"page text too short ({len(text)} chars)"
    lowered = text.lower()
    for phrase in BAD_PAGE_PHRASES:
        if phrase in lowered:
            return f'page text looks like a bot-check/loading page (contains "{phrase}")'
    return None


# Build the instructions we send to Gemini for one lead.
def build_prompt(lead):
    return f"""You are helping Silicon Bricks qualify a sales lead and draft a first outreach email.

OUR OFFER:
{SILICON_BRICKS_OFFER}

LEAD:
Company: {lead['company']}
Category: {lead['category'] or 'unknown'}

WEBSITE TEXT (the only source of facts you may use):
<<<
{lead['page_text']}
>>>

RULES:
- Use ONLY the website text above. If something is not in the text, do not claim it.
- If there is not enough evidence for a field, write "insufficient info" for that field.
- Never invent clients, prices, results, statistics or any other facts.

Return a JSON object with exactly these fields:

"research_summary": 2-3 sentences on what the company does, using only facts in the text.

"fit_score": an integer from 1 to 10, using this rubric:
  +3 if it has under-construction, upcoming or newly launched projects (pre-sales need)
  +2 if it sells or leases units to buyers or tenants who must visualise spaces
  +2 if it runs multiple or large-scale projects
  +1 if it already markets projects visually (renders, videos, virtual tours)
  Score low if it only operates finished buildings.

"score_reason": a string with one line per rubric point awarded, each with a short quote from the website text as evidence. Example line: +3 upcoming projects: "launching soon in Whitefield"

"angle": one specific, factual personalisation hook (for example a named project from the text).

"email_subject": under 8 words, specific to this company, no hype words.

"email_draft": under 120 words. Plain, friendly and specific. It must mention the angle, explain our offer in one sentence, and end with a low-pressure question. Sign off with exactly:
{SENDER_SIGNATURE}
"""


# Ask Gemini about one lead and return its answer as a Python dictionary.
def ask_gemini(client, lead):
    response = client.models.generate_content(
        model=MODEL,
        contents=build_prompt(lead),
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    if not response.text:
        raise ValueError("Gemini returned an empty response")
    return json.loads(response.text)   # raises an error if the text is not valid JSON


# Check Gemini's answer and tidy it up. Raises ValueError if something is wrong.
def validate_result(result):
    if not isinstance(result, dict):
        raise ValueError("response is not a JSON object")

    missing = [field for field in REQUIRED_FIELDS if field not in result]
    if missing:
        raise ValueError(f"missing fields: {', '.join(missing)}")

    # fit_score must be a whole number from 1 to 10 (accept "7" as well as 7).
    score = result["fit_score"]
    if isinstance(score, str) and score.strip().isdigit():
        score = int(score.strip())
    if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 10:
        raise ValueError(f"fit_score must be an integer 1-10, got {result['fit_score']!r}")
    result["fit_score"] = score

    # Gemini sometimes returns score_reason as a list of lines: join them into one text.
    if isinstance(result["score_reason"], list):
        result["score_reason"] = "\n".join(str(line) for line in result["score_reason"])

    # Every other field must be non-empty text.
    for field in REQUIRED_FIELDS:
        if field == "fit_score":
            continue
        value = result[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} is empty or not text")
        result[field] = value.strip()

    # Make sure the email is signed off correctly.
    if not result["email_draft"].endswith(SENDER_SIGNATURE):
        result["email_draft"] += "\n\n" + SENDER_SIGNATURE

    return result


# Save Gemini's fields for one lead and mark it as drafted.
def save_draft(conn, lead_id, result):
    conn.execute(
        """
        UPDATE leads
        SET research_summary = ?, fit_score = ?, score_reason = ?, angle = ?,
            email_subject = ?, email_draft = ?, status = 'drafted', notes = NULL
        WHERE id = ?
        """,
        (result["research_summary"], result["fit_score"], result["score_reason"],
         result["angle"], result["email_subject"], result["email_draft"], lead_id),
    )
    conn.commit()


# Set a lead's status and write why in notes (used for skips and failures).
def save_status(conn, lead_id, status, notes):
    conn.execute("UPDATE leads SET status = ?, notes = ? WHERE id = ?", (status, notes, lead_id))
    conn.commit()


# Print the final summary table: company, status, fit score and email subject.
def print_table(conn, lead_ids):
    print()
    print(f"{'Company':<28} {'Status':<22} {'Score':>5}  Email subject")
    print("-" * 95)
    for lead_id in lead_ids:
        row = conn.execute(
            "SELECT company, status, fit_score, email_subject FROM leads WHERE id = ?",
            (lead_id,),
        ).fetchone()
        score = "" if row["fit_score"] is None else str(row["fit_score"])
        print(f"{row['company'][:28]:<28} {row['status'] or '':<22} {score:>5}  {row['email_subject'] or ''}")


# Read the command line options, pick the leads, and qualify each one with Gemini.
def main():
    parser = argparse.ArgumentParser(description="Qualify researched leads and draft outreach with Gemini.")
    parser.add_argument("--limit", type=int, help="process only this many leads")
    parser.add_argument("--force", action="store_true",
                        help="re-process every researched lead, not only status 'researched'")
    args = parser.parse_args()

    # The Windows console cannot show some characters; print "?" instead of crashing.
    sys.stdout.reconfigure(errors="replace")

    # Read the API key from .env and stop with a clear message if it's missing (never print it).
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY is not set. Add it to your .env file.")
        sys.exit(1)
    client = genai.Client(api_key=api_key)

    init_db()
    conn = get_connection()

    # Normally only status 'researched'; with --force, every lead that was researched before.
    query = "SELECT id, company, category, page_text FROM leads"
    if args.force:
        query += " WHERE researched_at IS NOT NULL"
    else:
        query += " WHERE status = 'researched'"
    query += " ORDER BY id"
    leads = conn.execute(query).fetchall()
    if args.limit is not None:
        leads = leads[:args.limit]

    if not leads:
        print("No leads to enrich. Run research.py first, or use --force to redo researched leads.")
        conn.close()
        return

    called_ai_before = False
    for number, lead in enumerate(leads, start=1):
        print(f"[{number}/{len(leads)}] {lead['company']}")

        # Guard: don't send junk text to the AI.
        reason = bad_input_reason(lead["page_text"])
        if reason:
            save_status(conn, lead["id"], "needs_manual_research", reason)
            print(f"    -> needs_manual_research ({reason})")
            continue

        # Wait between Gemini calls so we don't hit rate limits.
        if called_ai_before:
            time.sleep(DELAY_SECONDS)
        called_ai_before = True

        try:
            result = validate_result(ask_gemini(client, lead))
        except Exception as error:
            # Bad JSON, missing fields, API errors: record it and move on to the next lead.
            message = f"AI failed: {type(error).__name__}: {str(error)[:200]}"
            save_status(conn, lead["id"], "ai_failed", message)
            print(f"    -> ai_failed ({message})")
            continue

        save_draft(conn, lead["id"], result)
        print(f"    -> drafted (fit score {result['fit_score']})")

    print_table(conn, [lead["id"] for lead in leads])
    conn.close()


if __name__ == "__main__":
    main()
