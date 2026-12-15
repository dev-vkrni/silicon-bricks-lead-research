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

# The offer comes from the Silicon Bricks job posting (GTM Engineer Intern role page).
SILICON_BRICKS_OFFER = ("Silicon Bricks turns building drawings into 3D models for property developers, "
                        "malls and contractors. Our offer: a first 3D render of your project in 24 hours, free.")
# The email's closing ask: the only offer an email may make. {project} is the angle's project name.
CLOSING_ASK = "send us one drawing of {project} and get a first 3D render within 24 hours, free."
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

# Leads a person has approved, sent or had a reply on. --force never re-drafts these,
# so edits a human made and approved are never overwritten.
PROTECTED_STATUSES = ("approved", "sent", "replied")

# The only fields an email retry may change. Evidence, fit_score, score_reason and
# research_summary always come from the first answer.
RETRY_FIELDS = ("email_subject", "email_draft", "angle", "angle_in_target_city", "angle_project_name")

# Scores in this range are close to the cut-off, so a person should check them.
# app.py looks for BORDERLINE_NOTE in notes; keep the two in step.
BORDERLINE_SCORES = (3, 4, 5)
BORDERLINE_NOTE = "borderline score - human review"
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
# Matched as whole words only (case-insensitive), so "guarantee" does not flag "guaranteed".
# "free" is allowed, but only inside CLOSING_ASK (see OFFER_WORD_PATTERNS).
BANNED_WHOLE_WORDS = ("no cost", "discount", "guarantee", "i saw that")
BANNED_WHOLE_WORD_PATTERNS = [
    (phrase, re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", re.IGNORECASE))
    for phrase in BANNED_WHOLE_WORDS
]
# Signs of an offer. Outside CLOSING_ASK, none may appear in the subject or body,
# so the email makes no offer other than the closing ask.
OFFER_WORD_PATTERNS = [
    (label, re.compile(pattern, re.IGNORECASE)) for label, pattern in (
        ("free", r"(?<!\w)free(?!\w)"),
        ("complimentary", r"(?<!\w)complimentary(?!\w)"),
        ("no charge", r"(?<!\w)no charge(?!\w)"),
        ("trial", r"(?<!\w)trials?(?!\w)"),
        ("sample", r"(?<!\w)samples?(?!\w)"),
        ("demo", r"(?<!\w)demos?(?!\w)"),
        ("pilot", r"(?<!\w)pilots?(?!\w)"),
        ("price", r"(?<!\w)pric(e|es|ing)(?!\w)"),
        ("rupee amount", r"₹|(?<!\w)rs\.?\s*\d"),
        ("deadline", r"(?<!\w)within \d+|(?<!\w)\d+\s*(hours?|hrs?|days?|weeks?)(?!\w)"),
    )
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
    city = lead_city(lead)
    if city:
        campaign = (f"CAMPAIGN: this is an outreach campaign for real-estate developers in {city}.\n"
                    f"Only projects in {city} matter. A project the text places in another city "
                    f"is out of scope for the angle and the email.")
        angle_rule = (f"The project must be in {city}, or one whose location the text does not give. "
                      f"Never pick a project the text places in another city. If the text only names "
                      f'projects in other cities, write "insufficient info".')
        first_line_place = f" in {city}"
        in_city_rule = (f'"yes" if the text places the project in {city}, "no" if it places it in another city, '
                        f'"unknown" if the text gives no location for it. Neighbourhoods and localities inside '
                        f'{city} count as "yes" (for example, for Jaipur: Mansarovar, Vaishali Nagar, '
                        f'Malviya Nagar, Jagatpura).')
    else:
        campaign = "CAMPAIGN: the target city for this lead is unknown, so any project location is fine."
        angle_rule = ""
        first_line_place = ""
        in_city_rule = 'always "unknown" (the target city is unknown).'

    prompt = f"""You are helping Silicon Bricks qualify a sales lead and draft a first outreach email.

WHAT WE DO AND OUR OFFER (background only, do not copy this wording):
{SILICON_BRICKS_OFFER}

LEAD:
Company: {lead['company']}
Category: {lead['category'] or 'unknown'}
City: {city or 'unknown'}

{campaign}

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
  {{"criterion": <one key below>, "quote": <exact words copied from the website text>, "project_name": <only for named_project_in_progress and mostly_completed_inventory>, "project_in_target_city": <only for named_project_in_progress: one of "yes", "no" or "unknown">}}
  project_in_target_city is {in_city_rule}
  Criterion keys:
  - "named_project_in_progress": the text names a SPECIFIC project (a proper name such as "Skyline Towers") and says it is under construction, upcoming or newly launched. Menu labels or generic phrases like "Construction Updates", "Ongoing Projects" or "New Launches" do NOT count. The quote must contain the project name and its status. Put the name in "project_name".
  - "sells_or_leases_units": the company sells or leases apartments, villas, plots, offices or shops to buyers or tenants.
  - "multiple_or_large_projects": the quote must contain a number (e.g. "25 projects", "2 million sq ft", "40 acres") or a list of several named projects. A vague claim like "many projects" does not count.
  - "markets_visually": the text mentions renders, videos, virtual tours, 3D views or walkthroughs.
  - "mostly_completed_inventory": the text names a SPECIFIC project and describes it as completed, ready to move or already possessed/handed over. The quote must contain the project name and that status; put the name in "project_name". Generic marketing phrases like "guaranteed possessions" or "ready-to-move homes" without a project name do NOT count.
  - "only_operates_finished_building": it only runs a finished building (for example a mall operator) with no new development. Never use this together with named_project_in_progress.
  Quote rules: copy the words EXACTLY as they appear in the text (same spelling and word order), at most 25 words, no paraphrasing. If there is no clear quote for a criterion, leave that criterion out. An empty list is fine. Use each criterion at most once.

"angle": one specific fact from the text to open the email with: a named project plus a concrete detail about it (its stage, its location, or something buyers said). Not just a project name. {angle_rule}

"angle_in_target_city": one of "yes", "no" or "unknown" for the angle's project: {in_city_rule} Use "unknown" if angle is "insufficient info".

"angle_project_name": the name of the angle's project, spelled exactly as in the angle. Empty string if angle is "insufficient info".

"email_subject": 3-6 words, led by the project name or the specific detail. Lowercase is fine. Must not contain "3D walkthroughs". No hype words.

"email_draft": the email body, UNDER {MAX_EMAIL_WORDS} WORDS, written like this:
  Line 1: exactly "{GREETING}" (never use a person's name from the text).
  Then a specific observation about the angle: the named project or fact plus its concrete detail. This first line after the greeting must be about the angle's project{first_line_place}, never a project in another city.
  Then why that situation might make it harder for buyers to picture spaces that are not built yet. Make this specific to the project's type and its audience (for example: office tenants planning a fit-out, luxury buyers judging finishes and views, plot buyers imagining the finished layout) instead of a generic sentence that would fit any developer. Phrase it as a question or a possibility ("might", "could"), never as a claim about their business.
  Then what we do, in your own fresh words (do not copy the sentence above).
  End with this exact closing ask as the last sentence, with angle_project_name in place of <project>:
  "{CLOSING_ASK.format(project='<project>')}"
  You may put a few words in front of it (for example "If it helps, "), but keep the ask word for word.
  Do NOT make any offer, promise or commitment other than that closing ask: no other free item, sample, demo, trial, pricing, discount, guarantee, deadline or result. Do not mention the offer in the subject.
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
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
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


# The lead's target city, or "" if it has none.
def lead_city(lead):
    return (lead["city"] or "").strip()


# Gemini's "yes" / "no" / "unknown" answer on whether a project is in the target city.
# Anything else (missing, empty, other text) counts as "unknown".
def in_city_answer(value):
    answer = str(value or "").strip().lower()
    return answer if answer in ("yes", "no") else "unknown"


# True only if Gemini said the project is NOT in the target city. With no target city, never.
def outside_city(value, city):
    return bool(city) and in_city_answer(value) == "no"


# Turn Gemini's evidence list into (fit_score, score_reason, dropped).
# Only evidence whose quote is really in the page text earns points.
def score_from_evidence(evidence, page_text, city=""):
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
        project_name = item.get("project_name") or ""
        problem = evidence_problem(criterion, quote, project_name, page_plain)
        if problem:
            dropped.append(f"{criterion} ({problem})")
            continue
        # The +3 only counts for a project in the target city, or one with no location given.
        if criterion == "named_project_in_progress":
            if outside_city(item.get("project_in_target_city"), city):
                dropped.append(f"project outside {city} ({project_name})")
                continue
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
def validate_result(result, page_text, city=""):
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

    # The angle's project name, used in the closing ask. Optional: empty if missing.
    name = result.get("angle_project_name")
    result["angle_project_name"] = name.strip() if isinstance(name, str) else ""

    # Whether the angle's project is in the target city: "yes", "no" or "unknown".
    result["angle_in_target_city"] = in_city_answer(result.get("angle_in_target_city"))

    score, reason, dropped = score_from_evidence(result["evidence"], page_text, city)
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

    problems += offer_problems(result)
    return problems


# Check the closing ask and that the email makes no other offer.
# Returns a list of problems (empty if all is fine).
def offer_problems(result):
    subject = result["email_subject"]
    body = result["email_draft"]
    project = result.get("angle_project_name", "")
    problems = []

    if not project:
        problems.append("angle_project_name is missing, so the closing ask cannot name the project")
        rest = body
    else:
        if plain_words(project) not in plain_words(result["angle"]):
            problems.append(f'angle_project_name "{project}" is not in the angle')
        ask = CLOSING_ASK.format(project=project)
        # The ask must be the last sentence, word for word (its first letter may be a capital).
        ending = body[-len(ask):]
        if ending[:1].lower() + ending[1:] != ask:
            problems.append(f'email does not end with the exact closing ask: "{ask}"')
        rest = body[:-len(ask)] if ending.lower() == ask.lower() else body

    # Outside the closing ask, nothing may look like an offer.
    found = [label for label, pattern in OFFER_WORD_PATTERNS
             if pattern.search(subject) or pattern.search(rest)]
    if found:
        problems.append("makes an offer other than the closing ask: " + ", ".join(f'"{w}"' for w in found))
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
def low_fit_reason(result, city=""):
    if plain_words(result["angle"]) == "insufficient info":
        return 'angle is "insufficient info"'
    if outside_city(result.get("angle_in_target_city"), city):
        return f"angle project is not in {city}"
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
# An ai_failed lead has no email, so an old draft from a previous run is cleared.
def save_status(conn, lead_id, status, notes):
    if status == "ai_failed":
        conn.execute(
            "UPDATE leads SET status = ?, notes = ?, email_subject = NULL, email_draft = NULL WHERE id = ?",
            (status, notes, lead_id))
    else:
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


# True if the final fit score is close to the cut-off and needs a person to check it.
def is_borderline(result):
    return result["fit_score"] in BORDERLINE_SCORES


# Ask Gemini about one lead, check the answer and save the result.
def enrich_lead(conn, client, lead):
    city = lead_city(lead)
    try:
        result, dropped = validate_result(ask_gemini(client, lead), lead["page_text"], city)
    except Exception as error:
        # Bad JSON, missing fields, API errors: record it and move on to the next lead.
        message = f"AI failed: {type(error).__name__}: {str(error)[:200]}"
        save_status(conn, lead["id"], "ai_failed", message)
        print(f"    -> ai_failed ({message})")
        return

    # Email breaks a rule: retry once, telling Gemini what to fix.
    # Weak leads get no email, so their email is not checked or retried.
    problems = [] if low_fit_reason(result, city) else email_problems(result)
    if problems:
        print(f"    -> retrying ({'; '.join(problems)})")
        time.sleep(DELAY_SECONDS)
        try:
            fix_note = build_fix_note(problems, result)
            retry, _ = validate_result(ask_gemini(client, lead, fix_note), lead["page_text"], city)
            # The retry is only about email wording: take the email and the angle from it, and keep
            # the first answer's research, evidence and score (and its dropped evidence), so a
            # retry can never change the score. angle_in_target_city describes the angle, so it
            # comes with it.
            for field in RETRY_FIELDS:
                result[field] = retry[field]
            problems = email_problems(result)
        except Exception as error:
            # The retry itself failed: keep the first draft and its problems.
            print(f"    -> retry failed ({type(error).__name__}: {str(error)[:200]}), keeping first draft")

    # Weak lead (judged on the final score): keep the research and score, but no email.
    weak = low_fit_reason(result, city)
    if weak:
        notes = f"low fit: {weak}"
        if dropped:
            notes += " | evidence not counted: " + "; ".join(dropped)
        if is_borderline(result):
            notes += " | " + BORDERLINE_NOTE
        save_low_fit(conn, lead["id"], result, notes)
        print(f"    -> low_fit ({weak}{', borderline' if is_borderline(result) else ''})")
        return

    notes = []
    if problems:
        notes.append("needs edit: " + "; ".join(problems))
    if dropped:
        notes.append("evidence not counted: " + "; ".join(dropped))
    if is_borderline(result):
        notes.append(BORDERLINE_NOTE)
    save_draft(conn, lead["id"], result, " | ".join(notes) or None)

    status = f"fit score {result['fit_score']}"
    if problems:
        status += ", needs edit"
    if is_borderline(result):
        status += ", borderline"
    print(f"    -> drafted ({status})")


# Pick the leads and qualify each one with Gemini. limit: at most this many leads;
# force: re-process every researched lead except approved/sent/replied ones. Returns False if the API key is missing, else True.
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

    # Normally status 'researched' or 'ai_failed'; with --force, every lead that was researched
    # before, except ones a person has approved, sent or had a reply on (never overwrite those).
    query = "SELECT id, company, city, category, page_text FROM leads"
    params = ()
    if force:
        placeholders = ", ".join("?" for _ in PROTECTED_STATUSES)
        query += f" WHERE researched_at IS NOT NULL AND status NOT IN ({placeholders})"
        params = PROTECTED_STATUSES
    else:
        query += " WHERE status IN ('researched', 'ai_failed')"
    query += " ORDER BY id"
    leads = conn.execute(query, params).fetchall()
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
                        help="re-process every researched lead, not only status 'researched' or 'ai_failed' "
                             "(approved, sent and replied leads are always skipped)")
    args = parser.parse_args()

    # The Windows console cannot show some characters; print "?" instead of crashing.
    sys.stdout.reconfigure(errors="replace")

    if not run_enrich(limit=args.limit, force=args.force):
        sys.exit(1)


if __name__ == "__main__":
    main()
