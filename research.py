import argparse
import sys
import time
from datetime import datetime
from urllib.parse import urljoin, urldefrag, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from db import get_connection, init_db, normalize_domain

USER_AGENT = "SiliconBricksLeadResearch/0.1 (student project)"
TIMEOUT_SECONDS = 15
DELAY_SECONDS = 2           # pause between two requests to the same site
MAX_EXTRA_PAGES = 2         # pages to fetch besides the homepage
MAX_TEXT_CHARS = 8000       # cap on the combined page_text
THIN_CONTENT_CHARS = 300    # below this, the site probably needs JavaScript
LINK_KEYWORDS = ("about", "project", "commercial", "residential")

# Files we never want to download as "pages".
SKIP_EXTENSIONS = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg",
                   ".zip", ".mp4", ".mp3", ".doc", ".docx", ".xls", ".xlsx")

# One shared session reuses connections and always sends our User-Agent.
session = requests.Session()
session.headers["User-Agent"] = USER_AGENT

# Remembers when we last contacted each site, so we can wait between requests.
last_request_time = {}

# Remembers each site's robots.txt rules, so we download it only once per site.
robots_cache = {}


# Make sure a website address starts with http:// or https://.
def add_scheme(url):
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return url


# Download a URL, first waiting so we never hit the same site twice within 2 seconds.
def polite_get(url):
    site = normalize_domain(url)
    last_time = last_request_time.get(site)
    if last_time is not None:
        wait = DELAY_SECONDS - (time.time() - last_time)
        if wait > 0:
            time.sleep(wait)

    try:
        return session.get(url, timeout=TIMEOUT_SECONDS)
    finally:
        # Record the time even if the request failed, so retries are also spaced out.
        last_request_time[site] = time.time()


# Download and read a site's robots.txt (once per site), and return its rules.
# If robots.txt does not exist, everything is allowed.
def get_robots_rules(url):
    parts = urlparse(url)
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"

    if robots_url in robots_cache:
        return robots_cache[robots_url]

    rules = RobotFileParser()
    rules.set_url(robots_url)

    # We download robots.txt with requests (not rules.read()) so that it also
    # uses our User-Agent and timeout. Errors here are handled by the caller.
    response = polite_get(robots_url)
    if response.status_code in (401, 403):
        rules.disallow_all = True        # the site refuses us: treat as "keep out"
    elif response.status_code >= 400:
        rules.allow_all = True           # no robots.txt: everything is allowed
    else:
        rules.parse(response.text.splitlines())

    robots_cache[robots_url] = rules
    return rules


# Return True if robots.txt allows our user agent to fetch this URL.
def allowed_by_robots(url):
    return get_robots_rules(url).can_fetch(USER_AGENT, url)


# Fetch a page and return (final_url, soup). Raises an error for bad responses.
def fetch_page(url):
    response = polite_get(url)
    response.raise_for_status()   # turns 404, 500, etc. into an error

    content_type = response.headers.get("Content-Type", "")
    if "html" not in content_type.lower():
        raise ValueError(f"not an HTML page ({content_type or 'unknown type'})")

    # Passing the raw bytes lets BeautifulSoup work out the text encoding itself.
    soup = BeautifulSoup(response.content, "html.parser")
    return response.url, soup


# Find up to 2 links on the same site whose URL or text mentions about/project/etc.
def find_extra_links(soup, page_url, site_domain):
    found = []
    seen = {urldefrag(page_url)[0].rstrip("/")}   # never re-fetch the homepage

    for link in soup.find_all("a", href=True):
        # Turn relative links like "/about-us" into full URLs and drop "#section" parts.
        full_url = urldefrag(urljoin(page_url, link["href"]))[0]
        if not full_url.startswith(("http://", "https://")):
            continue                     # skips mailto:, tel:, javascript: links
        if normalize_domain(full_url) != site_domain:
            continue                     # a different website
        if urlparse(full_url).path.lower().endswith(SKIP_EXTENSIONS):
            continue                     # a PDF, image, etc.

        key = full_url.rstrip("/")
        if key in seen:
            continue

        url_and_text = (full_url + " " + link.get_text(" ")).lower()
        if any(keyword in url_and_text for keyword in LINK_KEYWORDS):
            found.append(full_url)
            seen.add(key)
            if len(found) == MAX_EXTRA_PAGES:
                break

    return found


# Get the readable text of a page, without menus, footers, scripts and styles.
def extract_visible_text(soup):
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(" ")
    return " ".join(text.split())   # collapse all runs of whitespace into one space


# Turn an error into a short message that fits in the notes column.
def short_error(error):
    if isinstance(error, requests.exceptions.Timeout):
        return "fetch failed: timeout"
    if isinstance(error, requests.exceptions.SSLError):
        return "fetch failed: SSL error"
    if isinstance(error, requests.exceptions.ConnectionError):
        return "fetch failed: connection error"
    if isinstance(error, requests.exceptions.HTTPError):
        return f"fetch failed: HTTP {error.response.status_code}"
    return f"fetch failed: {str(error)[:80]}"


# Research one lead: fetch its pages and return (status, page_text, notes).
# status is "researched", "blocked" or "fetch_failed".
def research_lead(lead):
    homepage = add_scheme(lead["website"])

    try:
        if not allowed_by_robots(homepage):
            return "blocked", None, "blocked by robots.txt"

        final_url, soup = fetch_page(homepage)
    except Exception as error:
        return "fetch_failed", None, short_error(error)

    # The homepage may have redirected (e.g. to "www."), so use its final domain.
    site_domain = normalize_domain(final_url)
    extra_links = find_extra_links(soup, final_url, site_domain)

    # Collect (url, text) for the homepage plus any extra pages that work.
    pages = [(final_url, extract_visible_text(soup))]
    for url in extra_links:
        try:
            if not allowed_by_robots(url):
                print(f"    skipped (robots.txt): {url}")
                continue
            page_url, page_soup = fetch_page(url)
            pages.append((page_url, extract_visible_text(page_soup)))
            print(f"    also read: {page_url}")
        except Exception as error:
            # A broken extra page is not a reason to fail the whole lead.
            print(f"    could not read {url}: {short_error(error)}")

    # Each page starts on its own "[SOURCE: <url>]" line.
    blocks = [f"[SOURCE: {url}]\n{text}" for url, text in pages]
    page_text = "\n\n".join(blocks)[:MAX_TEXT_CHARS]

    visible_chars = sum(len(text) for url, text in pages)
    if visible_chars < THIN_CONTENT_CHARS:
        notes = "thin content - site may load with JavaScript"
    else:
        notes = None   # clear any old note from an earlier run

    return "researched", page_text, notes


# Save the result of one lead to the database.
def save_result(conn, lead_id, status, page_text, notes):
    if status == "researched":
        conn.execute(
            """
            UPDATE leads
            SET page_text = ?, researched_at = ?, status = 'researched', notes = ?
            WHERE id = ?
            """,
            (page_text, datetime.now().isoformat(timespec="seconds"), notes, lead_id),
        )
    elif status == "fetch_failed":
        conn.execute(
            "UPDATE leads SET status = 'fetch_failed', notes = ? WHERE id = ?",
            (notes, lead_id),
        )
    else:
        # Blocked by robots.txt: only record why, and leave the status as it was.
        conn.execute("UPDATE leads SET notes = ? WHERE id = ?", (notes, lead_id))
    conn.commit()   # save after every lead, so progress is kept if we stop early


# Print the final summary table: company, status, characters and notes.
def print_table(conn, lead_ids):
    print()
    print(f"{'Company':<28} {'Status':<14} {'Chars':>6}  Notes")
    print("-" * 90)
    for lead_id in lead_ids:
        row = conn.execute(
            "SELECT company, status, page_text, notes FROM leads WHERE id = ?",
            (lead_id,),
        ).fetchone()
        chars = len(row["page_text"] or "")
        print(f"{row['company'][:28]:<28} {row['status'] or '':<14} {chars:>6}  {row['notes'] or ''}")


# Pick the leads to research and process them. limit: at most this many leads;
# force: re-research every lead, not only those without page text.
def run_research(limit=None, force=False):
    init_db()
    conn = get_connection()

    query = "SELECT id, company, website FROM leads"
    if not force:
        query += " WHERE page_text IS NULL OR page_text = ''"
    query += " ORDER BY id"
    leads = conn.execute(query).fetchall()
    if limit is not None:
        leads = leads[:limit]

    if not leads:
        print("No leads to research. Use --force to research every lead again.")
        conn.close()
        return

    for number, lead in enumerate(leads, start=1):
        print(f"[{number}/{len(leads)}] {lead['company']} - {lead['website']}")
        status, page_text, notes = research_lead(lead)
        save_result(conn, lead["id"], status, page_text, notes)
        print(f"    -> {status}" + (f" ({notes})" if notes else ""))

    print_table(conn, [lead["id"] for lead in leads])
    conn.close()


# Read the command line options and run the research.
def main():
    parser = argparse.ArgumentParser(description="Collect public website text for each lead.")
    parser.add_argument("--limit", type=int, help="process only this many leads")
    parser.add_argument("--force", action="store_true", help="re-research every lead")
    args = parser.parse_args()

    # The Windows console cannot show some characters (e.g. "◆"); print "?" instead of crashing.
    sys.stdout.reconfigure(errors="replace")

    run_research(limit=args.limit, force=args.force)


if __name__ == "__main__":
    main()
