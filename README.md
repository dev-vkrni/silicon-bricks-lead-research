# Silicon Bricks Lead Research

An AI-assisted outbound research and personalisation tool for Silicon Bricks. It finds evidence on property developers' websites, scores each lead and drafts a short email for a human to review.

This is an independent student project. It is not affiliated with Silicon Bricks or General Machines, and no emails were ever sent.

## Live demo

https://silicon-bricks-lead-research-gkfklcx4hzhuc8zahv54kx.streamlit.app/

The demo is a read-only snapshot. It can take about 20 seconds to wake up.

## The problem

Silicon Bricks has a strong offer: a first 3D render of a project in 24 hours, free. What it lacks is a growth system to get that offer in front of the right people.

The right people are developers who pre-sell projects that are not built yet. Their buyers have to picture something that doesn't exist, so a 3D render is directly useful to them.

## How it works

```
leads.csv            hand-sourced list: company, website, city, category, source URL
  -> import          import_leads.py  loads rows into SQLite (leads.db), skips duplicate domains
  -> research        research.py      fetches the homepage + up to 2 about/project pages
  -> enrich          enrich.py        Gemini extracts evidence; Python scores it and checks the draft
  -> dashboard       app.py           Streamlit: filter, review, edit, add manual research
  -> export          app.py           CSV / Excel download; export_demo.py writes the demo snapshot
```

`python pipeline.py` runs import, research and enrich in one go and prints a funnel report.

## Design decisions

**The LLM extracts evidence; Python computes the score.** Gemini only says which criteria apply and quotes the website text for each one. The points are fixed in code (`SCORE_RULES` in `enrich.py`): +3 for a named project under construction or newly launched, +2 for selling or leasing units, +2 for multiple or large projects, +1 for already marketing visually, -2 for mostly completed inventory and -3 for only operating a finished building. Every quote is checked to exist in the fetched text. If it doesn't, the evidence is dropped and the reason is written to the lead's notes.

**No fabrication.** Drafts are written only from the fetched page text. The Silicon Bricks offer is fixed in code, and every email ends with the same closing ask. The checks in `enrich.py` reject drafts that make any other offer (discounts, trials, guarantees), copy the offer text word for word, or use banned phrases. A failing draft gets one retry, and the retry can only change the email, never the score. A lead whose angle is "insufficient info" or whose score is below 4 gets no email.

**Targeting.** Each lead has a campaign city. A named project that the text places in a different city earns no points, and an email angle about a project in another city marks the lead `low_fit`.

**Human in the loop.** Manual research added in the dashboard is only saved if it has a source URL. Scores of 3 to 5 are flagged "borderline score - human review". The code never sets a lead to `approved`; only a person can, from the dashboard. Nothing is ever sent. `--force` re-runs skip leads marked approved, sent or replied, so human edits are never overwritten.

**Responsible research.** `research.py` checks robots.txt before every page, uses an honest user agent and waits 2 seconds between requests to the same site. Bot-check or "enable JavaScript" pages are never bypassed. The lead is marked `needs_manual_research` instead. The public demo leaves out the raw website text (`page_text`).

**Reliability.** Gemini calls are retried on 503 and 429 errors and on timeouts (waits of 10, 20 and 40 seconds), with a 60-second request timeout. Page fetches time out after 15 seconds. When one lead fails it is marked `fetch_failed` or `ai_failed` and the run moves on. Every lead is saved as soon as it is processed. The model is set by `GEMINI_MODEL` in `.env`.

## Results

From `demo/leads_demo.csv` (all leads are in Jaipur):

| | Leads |
|---|---|
| Total | 16 |
| Drafted (email ready for review) | 12 |
| Low fit (no email) | 4 |
| Borderline, flagged for review (score 3-5) | 5 (4 drafted, 1 low fit) |

The first 7 leads were chosen by hand. A second batch of 22 candidates was sourced from launch news and property portals; only 9 had a verifiable official website and were kept (one candidate's 'official' site turned out to belong to a different company in Punjab).

## Known limitations

- When evidence is weak, scores can change between runs because the model may pick different quotes.
- The code checks that a quote exists in the source text, but not that it really supports the rubric item. For example, a quote can be real but only loosely related to "sells or leases units".
- Sites that build their content with JavaScript return little text. They need manual research in the dashboard.
- Drafts still follow a similar structure and need a human edit before anyone would send them.

## What I'd build next

- Sending from a warmed-up domain with SPF, DKIM and DMARC set up
- Reply tracking, and reply rate by segment (category, city, score)
- A/B tests on subject lines
- Follow-up sequences, using the existing `follow_up_date` field

## Run it locally (Windows PowerShell)

```powershell
git clone https://github.com/dev-vkrni/silicon-bricks-lead-research.git
cd silicon-bricks-lead-research
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-3.5-flash
```

Then run the pipeline and open the dashboard:

```powershell
python pipeline.py
streamlit run app.py
```

`pipeline.py` accepts `--limit N`, `--skip-research` and `--skip-enrich`. If there is no `leads.db`, the dashboard opens the read-only demo snapshot.

## Built with

Python, SQLite, Streamlit, pandas, BeautifulSoup, the Google Gemini API, and Claude Code (which I used to write the code).
