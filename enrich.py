import argparse
import json
import os
import re
import sys
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from db import get_connection, init_db

# The HTTP library google-genai uses raises these when a request times out.
# Depending on the install it is httpx or its fork httpx2, so accept either.
TIMEOUT_ERRORS = [TimeoutError]
try:
    import httpx
    TIMEOUT_ERRORS.append(httpx.TimeoutException)
except ImportError:
    pass
try:
    import httpx2
    TIMEOUT_ERRORS.append(httpx2.TimeoutException)
except ImportError:
    pass
TIMEOUT_ERRORS = tuple(TIMEOUT_ERRORS)

# Model name comes from GEMINI_MODEL in .env (same as test_gemini.py).
load_dotenv()
DEFAULT_MODEL = "gemini-3.5-flash"
MODEL = os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
REQUEST_TIMEOUT_SECONDS = 60   # a Gemini call with no answer by then is retried

SILICON_BRICKS_OFFER = "Silicon Bricks converts 2D building drawings into 3D models and interactive walkthroughs that developers can use to pre-sell or pre-lease projects before construction is finished."
SENDER_SIGNATURE = "[Your Name]\nSilicon Bricks"

DELAY_SECONDS = 2          # pause between two Gemini calls
MIN_PAGE_CHARS = 300       # below this, there is not enough text to qualify a lead
MIN_FIT_SCORE = 4          # below this, save the research but don't draft an email

# Temporary Gemini errors (503 UNAVAILABLE, 429 rate limit, timeouts) are retried after these waits.
RETRY_CODES = (429, 503)
RETRY_WAITS = (10, 20, 40)

# If page_text contains any of these, we probably saved a bot-check or "loading" page.
BAD_PAGE_PHRASES = ("verifying", "please wait while your request", "enable javascript")

# Every field Gemini must return. fit_score and score_reason are worked out in code from "evidence".
REQUIRED_FIELDS = ("research_summary", "evidence", "angle", "email_subject", "email_draft")
TEXT_FIELDS = ("research_summary", "angle")          # must be non-empty text
EMAIL_FIELDS = ("email_subject", "email_draft")      # must be text; may be empty for weak leads

# Scoring rubric: criterion key -> (points, label shown in score_reason).
# Gemini only says WHICH criteria apply and quotes evidence; the points are added up here.
SCORE_RULES = {
    "named_project_in_progress":  (3, "named project under construction/upcoming/new launch"),
    "sells_or_leases_units":      (2, "sells or leases units"),
    "multiple_or_large_projects": (2, "multiple or large-scale projects"),
    "markets_visually":           (1, "already markets visually"),
    "mostly_completed_inventory": (-2, "mostly completed / ready-to-move inventory"),
    "only_operates_finished_building": (-3, "only operates a finished building"),
}

# Criteria whose quote must name a specific project (checked the same way for both).
NAMED_PROJECT_CRITERIA = ("named_project_in_progress", "mostly_completed_inventory")

# For mostly_completed_inventory, the quote must also describe the project with one of these.
COMPLETED_WORDS = ("completed", "complete", "ready to move", "ready to occupy",
                   "possessed", "possession", "handed over")

# A "project name" made only of these words is a menu label, not a real project.
GENERIC_PROJECT_WORDS = {
    "construction", "updates", "update", "upcoming", "ongoing", "new", "launch", "launches",
    "project", "projects", "completed", "current", "our", "latest", "featured", "residential",
    "commercial", "properties", "property", "the", "all", "view", "status", "gallery", "and", "&",
}

# Words that show "multiple or large-scale" with a number, when no digit is used.
NUMBER_WORDS = {
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "fifteen", "twenty", "thirty", "forty", "fifty", "hundred", "hundreds", "thousand",
    "thousands", "dozen", "dozens", "million", "lakh", "lakhs", "crore", "acre", "acres",
}

# Email rules checked in code.
GREETING = "Hi there,"
MAX_EMAIL_WORDS = 90
MIN_SUBJECT_WORDS = 3
MAX_SUBJECT_WORDS = 6
BANNED_PHRASES = ("i noticed", "i was reviewing", "quick look", "would you be open",
                  "leverage", "revolutionize", "cutting-edge", "game-changer",
                  "find it challenging", "find it difficult", "might find it")
# Matched as whole words only (case-insensitive), so "free" does not flag "freehold".
BANNED_WHOLE_WORDS = ("free", "no cost", "discount", "guarantee", "i saw that")
BANNED_WHOLE_WORD_PATTERNS = [
    (phrase, re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", re.IGNORECASE))
    for phrase in BANNED_WHOLE_WORDS
]
OFFER_COPY_RUN = 6         # this many words in a row from SILICON_BRICKS_OFFER = copied verbatim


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
# fix_note is added on the retry, to say what was wrong with the first draft.
def build_prompt(lead, fix_note=None):
    banned = ", ".join(f'"{p}"' for p in BANNED_PHRASES + BANNED_WHOLE_WORDS)
    prompt = f"""You are helping Silicon Bricks qualify a sales lead and draft a first outreach email.

WHAT WE OFFER (background only, do not copy this wording):
{SILICON_BRICKS_OFFER}

LEAD:
Company: {lead['company']}
Category: {lead['category'] or 'unknown'}

WEBSITE TEXT (the only source of facts you may use):
<<<
{lead['page_text']}
>>>

GENERAL RULES:
- Use ONLY the website text above. If something is not in the text, do not claim it.
- Never invent clients, prices, results, statistics, people or any other facts.
- If there is not enough evidence for research_summary or angle, write "insufficient info". If angle is "insufficient info", leave email_subject and email_draft as empty strings.

Return a JSON object with exactly these fields:

"research_summary": 2-3 sentences on what the company does, using only facts in the text.

"evidence": a list of scoring criteria that apply, each as an object:
  {{"criterion": <one key below>, "quote": <exact words copied from the website text>, "project_name": <only for named_project_in_progress and mostly_completed_inventory>}}
  Criterion keys:
  - "named_project_in_progress": the text names a SPECIFIC project (a proper name such as "Skyline Towers") and says it is under construction, upcoming or newly launched. Menu labels or generic phrases like "Construction Updates", "Ongoing Projects" or "New Launches" do NOT count. The quote must contain the project name and its status. Put the name in "project_name".
  - "sells_or_leases_units": the company sells or leases apartments, villas, plots, offices or shops to buyers or tenants.
  - "multiple_or_large_projects": the quote must contain a number (e.g. "25 projects", "2 million sq ft", "40 acres") or a list of several named projects. A vague claim like "many projects" does not count.
  - "markets_visually": the text mentions renders, videos, virtual tours, 3D views or walkthroughs.
  - "mostly_completed_inventory": the text names a SPECIFIC project and describes it as completed, ready to move or already possessed/handed over. The quote must contain the project name and that status; put the name in "project_name". Generic marketing phrases like "guaranteed possessions" or "ready-to-move homes" without a project name do NOT count.
  - "only_operates_finished_building": it only runs a finished building (for example a mall operator) with no new development. Never use this together with named_project_in_progress.
  Quote rules: copy the words EXACTLY as they appear in the text (same spelling and word order), at most 25 words, no paraphrasing. If there is no clear quote for a criterion, leave that criterion out. An empty list is fine. Use each criterion at most once.

"angle": one specific fact from the text to open the email with: a named project plus a concrete detail about it (its stage, its location, or something buyers said). Not just a project name.

"email_subject": 3-6 words, led by the project name or the specific detail. Lowercase is fine. Must not contain "3D walkthroughs". No hype words.

"email_draft": the email body, UNDER {MAX_EMAIL_WORDS} WORDS, written like this:
  Line 1: exactly "{GREETING}" (never use a person's name from the text).
  Then a specific observation about the angle: the named project or fact plus its concrete detail.
  Then why that situation might make it harder for buyers to picture spaces that are not built yet. Make this specific to the project's type and its audience (for example: office tenants planning a fit-out, luxury buyers judging finishes and views, plot buyers imagining the finished layout) instead of a generic sentence that would fit any developer. Phrase it as a question or a possibility ("might", "could"), never as a claim about their business.
  Then what we do, in your own fresh words (do not copy the offer sentence above).
  Then a low-effort ask, such as offering to turn one floor plan from that project into a sample walkthrough.
  Do NOT make any offer, promise or commitment other than suggesting that sample walkthrough (no pricing, discounts, guarantees, deadlines or results).
  Do NOT add a sign-off or signature; we add it ourselves.
  Never use these phrases: {banned}.
"""
    if fix_note:
        prompt += f"\nIMPORTANT, YOUR PREVIOUS ANSWER BROKE SOME RULES:\n{fix_note}\nReturn the full JSON again with these problems fixed. Keep following every rule above.\n"
    return prompt


# Call Gemini, waiting and retrying on temporary errors (503 UNAVAILABLE, 429 rate limit,
# no answer within REQUEST_TIMEOUT_SECONDS). Any other error is raised straight away.
def generate_with_retry(client, prompt):
    last_attempt = len(RETRY_WAITS)
    for attempt in range(last_attempt + 1):
        try:
            return client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
        except errors.APIError as error:
            if error.code not in RETRY_CODES or attempt == last_attempt:
                raise
            problem = f"Gemini error {error.code}"
        except TIMEOUT_ERRORS as error:
            if attempt == last_attempt:
                raise TimeoutError(
                    f"Gemini did not answer within {REQUEST_TIMEOUT_SECONDS}s "
                    f"({last_attempt + 1} attempts)") from error
            problem = f"no answer within {REQUEST_TIMEOUT_SECONDS}s"
        wait = RETRY_WAITS[attempt]
        print(f"    -> {problem}, waiting {wait}s and retrying")
        time.sleep(wait)


# Ask Gemini about one lead and return its answer as a Python dictionary.
def ask_gemini(client, lead, fix_note=None):
    response = generate_with_retry(client, build_prompt(lead, fix_note))
    if not response.text:
        raise ValueError("Gemini returned an empty response")
    return json.loads(response.text)   # raises an error if the text is not valid JSON


# Lowercase and reduce text to plain words, so quotes can be matched despite punctuation,
# curly quotes or line breaks.
def plain_words(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


# True if the quote really appears in the page text. "..." in a quote marks skipped words:
# each piece must then appear on its own.
def quote_in_text(quote, page_plain):
    pieces = [plain_words(piece) for piece in re.split(r"\.\.\.|…", quote)]
    pieces = [piece for piece in pieces if piece]
    return bool(pieces) and all(f" {piece} " in f" {page_plain} " for piece in pieces)


# Check that the quote names a specific project. Returns None if fine, otherwise the reason.
def project_name_problem(quote, project_name):
    name_words = plain_words(project_name).split()
    if not name_words:
        return "no project name"
    if all(word in GENERIC_PROJECT_WORDS for word in name_words):
        return f'"{project_name}" is a generic label, not a project name'
    if plain_words(project_name) not in plain_words(quote):
        return "project name not in quote"
    return None


# Check one evidence entry. Returns None if it is acceptable, otherwise why it was dropped.
def evidence_problem(criterion, quote, project_name, page_plain):
    if not quote:
        return "no quote"
    if not quote_in_text(quote, page_plain):
        return "quote not found in page text"
    if criterion in NAMED_PROJECT_CRITERIA:
        problem = project_name_problem(quote, project_name)
        if problem:
            return problem
    if criterion == "mostly_completed_inventory":
        quote_plain = f" {plain_words(quote)} "
        if not any(f" {word} " in quote_plain for word in COMPLETED_WORDS):
            return "quote does not describe the project as completed/ready to move/possessed"
    if criterion == "multiple_or_large_projects":
        words = set(plain_words(quote).split())
        if not re.search(r"\d", quote) and not words & NUMBER_WORDS and "," not in quote:
            return "no number or named list"
    return None


# Turn Gemini's evidence list into (fit_score, score_reason, dropped).
# Only evidence whose quote is really in the page text earns points.
def score_from_evidence(evidence, page_text):
    if not isinstance(evidence, list):
        raise ValueError("evidence must be a list")
    page_plain = plain_words(page_text)

    accepted = {}      # criterion -> quote
    dropped = []       # "criterion (reason)"
    for item in evidence:
        if not isinstance(item, dict):
            continue
        criterion = str(item.get("criterion", "")).strip()
        quote = str(item.get("quote") or "").strip().strip('"“”')
        if criterion not in SCORE_RULES or criterion in accepted:
            continue
        problem = evidence_problem(criterion, quote, item.get("project_name") or "", page_plain)
        if problem:
            dropped.append(f"{criterion} ({problem})")
        else:
            accepted[criterion] = quote

    # Avoid contradictions and double penalties.
    if "named_project_in_progress" in accepted:
        accepted.pop("only_operates_finished_building", None)
        # A developer with an active project is still selling, so no "mostly completed" penalty.
        if accepted.pop("mostly_completed_inventory", None) is not None:
            dropped.append("-2 ignored, active project exists")
    if "only_operates_finished_building" in accepted:
        accepted.pop("mostly_completed_inventory", None)

    total = 0
    lines = []
    for criterion, (points, label) in SCORE_RULES.items():   # keep rubric order
        if criterion in accepted:
            total += points
            lines.append(f'{points:+d} {label}: "{accepted[criterion]}"')
    if not lines:
        lines.append("No points: no clear evidence in the website text.")

    score = max(1, min(10, total))
    return score, "\n".join(lines), dropped


# Check Gemini's answer, tidy it up and work out the score. Raises ValueError if something is wrong.
# Returns (result, dropped_evidence).
def validate_result(result, page_text):
    if not isinstance(result, dict):
        raise ValueError("response is not a JSON object")

    missing = [field for field in REQUIRED_FIELDS if field not in result]
    if missing:
        raise ValueError(f"missing fields: {', '.join(missing)}")

    # Every text field must be non-empty text.
    for field in TEXT_FIELDS:
        value = result[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} is empty or not text")
        result[field] = value.strip()
    for field in EMAIL_FIELDS:
        value = result[field]
        if value is None:
            value = ""
        if not isinstance(value, str):
            raise ValueError(f"{field} is not text")
        result[field] = value.strip()

    # Tidy the subject: no "Subject:" prefix, no wrapping quotes.
    subject = re.sub(r"^subject:\s*", "", result["email_subject"], flags=re.IGNORECASE)
    result["email_subject"] = subject.strip().strip('"“”').strip()

    # Gemini was told not to sign off; remove the signature if it added one anyway.
    body = result["email_draft"]
    if body.endswith(SENDER_SIGNATURE):
        body = body[: -len(SENDER_SIGNATURE)].rstrip()
    result["email_draft"] = body

    score, reason, dropped = score_from_evidence(result["evidence"], page_text)
    result["fit_score"] = score
    result["score_reason"] = reason
    return result, dropped


# Count words the simple way: anything between spaces.
def count_words(text):
    return len(text.split())


# Check the email against the rules. Returns a list of problems (empty if all is fine).
# result["email_draft"] is the body only, without the signature.
def email_problems(result):
    subject = result["email_subject"]
    body = result["email_draft"]
    problems = []

    subject_words = count_words(subject)
    if subject_words > MAX_SUBJECT_WORDS:
        problems.append(f"subject has {subject_words} words (max {MAX_SUBJECT_WORDS})")
    elif subject_words < MIN_SUBJECT_WORDS:
        problems.append(f"subject has {subject_words} words (min {MIN_SUBJECT_WORDS})")
    if "3d walkthrough" in subject.lower():
        problems.append('subject contains "3D walkthroughs"')

    body_words = count_words(body)
    if body_words > MAX_EMAIL_WORDS:
        problems.append(f"email has {body_words} words (max {MAX_EMAIL_WORDS}, excluding signature)")

    if not body.startswith(GREETING):
        problems.append(f'email does not start with "{GREETING}"')

    text = f"{subject}\n{body}".lower()
    found = [phrase for phrase in BANNED_PHRASES if phrase in text]
    found += [phrase for phrase, pattern in BANNED_WHOLE_WORD_PATTERNS if pattern.search(text)]
    if found:
        problems.append("banned phrase: " + ", ".join(f'"{phrase}"' for phrase in found))

    # Copied the offer sentence? Look for a long run of its words in the email.
    offer_words = plain_words(SILICON_BRICKS_OFFER).split()
    body_plain = f" {plain_words(body)} "
    for i in range(len(offer_words) - OFFER_COPY_RUN + 1):
        if f" {' '.join(offer_words[i:i + OFFER_COPY_RUN])} " in body_plain:
            problems.append("copies the offer sentence word for word")
            break

    return problems


# The note sent on the retry: what was wrong, and the draft that was wrong.
def build_fix_note(problems, result):
    lines = [f"- {problem}" for problem in problems]
    lines.append(f'Previous subject: {result["email_subject"]}')
    lines.append(f'Previous email:\n{result["email_draft"]}')
    return "\n".join(lines)


# Save Gemini's fields for one lead and mark it as drafted.
def save_draft(conn, lead_id, result, notes=None):
    email = result["email_draft"] + "\n\n" + SENDER_SIGNATURE
    conn.execute(
        """
        UPDATE leads
        SET research_summary = ?, fit_score = ?, score_reason = ?, angle = ?,
            email_subject = ?, email_draft = ?, status = 'drafted', notes = ?
        WHERE id = ?
        """,
        (result["research_summary"], result["fit_score"], result["score_reason"],
         result["angle"], result["email_subject"], email, notes, lead_id),
    )
    conn.commit()


# Why a lead is too weak to email, or None if it is worth drafting.
def low_fit_reason(result):
    if plain_words(result["angle"]) == "insufficient info":
        return 'angle is "insufficient info"'
    if result["fit_score"] < MIN_FIT_SCORE:
        return f"fit score {result['fit_score']} is below {MIN_FIT_SCORE}"
    return None


# Save the research and score for a weak lead, with no email, and mark it low_fit.
def save_low_fit(conn, lead_id, result, notes):
    conn.execute(
        """
        UPDATE leads
        SET research_summary = ?, fit_score = ?, score_reason = ?, angle = ?,
            email_subject = NULL, email_draft = NULL, status = 'low_fit', notes = ?
        WHERE id = ?
        """,
        (result["research_summary"], result["fit_score"], result["score_reason"],
         result["angle"], notes, lead_id),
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


# Ask Gemini about one lead, check the answer and save the result.
def enrich_lead(conn, client, lead):
    try:
        result, dropped = validate_result(ask_gemini(client, lead), lead["page_text"])
    except Exception as error:
        # Bad JSON, missing fields, API errors: record it and move on to the next lead.
        message = f"AI failed: {type(error).__name__}: {str(error)[:200]}"
        save_status(conn, lead["id"], "ai_failed", message)
        print(f"    -> ai_failed ({message})")
        return

    # Email breaks a rule: retry once, telling Gemini what to fix.
    # Weak leads get no email, so their email is not checked or retried.
    problems = [] if low_fit_reason(result) else email_problems(result)
    if problems:
        print(f"    -> retrying ({'; '.join(problems)})")
        time.sleep(DELAY_SECONDS)
        try:
            fix_note = build_fix_note(problems, result)
            result, dropped = validate_result(ask_gemini(client, lead, fix_note), lead["page_text"])
            problems = email_problems(result)
        except Exception as error:
            # The retry itself failed: keep the first draft and its problems.
            print(f"    -> retry failed ({type(error).__name__}: {str(error)[:200]}), keeping first draft")

    # Weak lead (judged on the final score): keep the research and score, but no email.
    weak = low_fit_reason(result)
    if weak:
        notes = f"low fit: {weak}"
        if dropped:
            notes += " | evidence not counted: " + "; ".join(dropped)
        save_low_fit(conn, lead["id"], result, notes)
        print(f"    -> low_fit ({weak})")
        return

    notes = []
    if problems:
        notes.append("needs edit: " + "; ".join(problems))
    if dropped:
        notes.append("evidence not counted: " + "; ".join(dropped))
    save_draft(conn, lead["id"], result, " | ".join(notes) or None)

    status = f"fit score {result['fit_score']}"
    if problems:
        status += ", needs edit"
    print(f"    -> drafted ({status})")


# Pick the leads and qualify each one with Gemini. limit: at most this many leads;
# force: re-process every researched lead. Returns False if the API key is missing, else True.
def run_enrich(limit=None, force=False):
    # Read the API key from .env and stop with a clear message if it's missing (never print it).
    # (.env was already loaded at import time, for GEMINI_MODEL.)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY is not set. Add it to your .env file.")
        return False
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),  # milliseconds
    )
    print(f"Using model {MODEL}")

    init_db()
    conn = get_connection()

    # Normally status 'researched' or 'ai_failed'; with --force, every lead that was researched before.
    query = "SELECT id, company, category, page_text FROM leads"
    if force:
        query += " WHERE researched_at IS NOT NULL"
    else:
        query += " WHERE status IN ('researched', 'ai_failed')"
    query += " ORDER BY id"
    leads = conn.execute(query).fetchall()
    if limit is not None:
        leads = leads[:limit]

    if not leads:
        print("No leads to enrich. Run research.py first, or use --force to redo researched leads.")
        conn.close()
        return True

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
            enrich_lead(conn, client, lead)
        except Exception as error:
            # Anything unexpected (database error, bug): report it and go on to the next lead.
            message = f"failed: {type(error).__name__}: {str(error)[:200]}"
            print(f"    -> {message}, moving on")
            try:
                save_status(conn, lead["id"], "ai_failed", message)
            except Exception:
                pass

    print_table(conn, [lead["id"] for lead in leads])
    conn.close()
    return True


# Read the command line options and run the enrichment.
def main():
    parser = argparse.ArgumentParser(description="Qualify researched leads and draft outreach with Gemini.")
    parser.add_argument("--limit", type=int, help="process only this many leads")
    parser.add_argument("--force", action="store_true",
                        help="re-process every researched lead, not only status 'researched' or 'ai_failed'")
    args = parser.parse_args()

    # The Windows console cannot show some characters; print "?" instead of crashing.
    sys.stdout.reconfigure(errors="replace")

    if not run_enrich(limit=args.limit, force=args.force):
        sys.exit(1)


if __name__ == "__main__":
    main()
