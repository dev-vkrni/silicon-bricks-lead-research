"""
Streamlit dashboard for the Silicon Bricks lead tool.

Run it with:
    streamlit run app.py

It reads leads.db fresh on every run (through db.py) and never sends email.

Demo mode (read-only, for public deployment) is on when leads.db does not
exist or DEMO_MODE=1. It then reads demo/leads_demo.csv (made by export_demo.py)
and hides everything that edits data.
"""

import datetime
import os
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

import db


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Every status a lead can have. Used in the status selectbox.
STATUS_OPTIONS = [
    "new",
    "researched",
    "drafted",
    "approved",
    "sent",
    "replied",
    "low_fit",
    "needs_manual_research",
    "fetch_failed",
    "ai_failed",
]

# Statuses that mean a lead passed qualification and moved on to an email.
QUALIFIED_STATUSES = ["drafted", "approved", "sent", "replied"]

# Columns shown in the lead table. "review" shows a warning icon on borderline leads.
TABLE_COLUMNS = ["review", "company", "category", "city", "status", "fit_score", "email_subject"]

# enrich.py adds this to notes when the fit score is 3, 4 or 5 (same text as BORDERLINE_NOTE there).
# Deleting it from a lead's notes clears the warning, e.g. once a person has reviewed it.
BORDERLINE_NOTE = "borderline score - human review"
BORDERLINE_ICON = "⚠️"

# Read-only public demo: no database, or DEMO_MODE=1.
DEMO_CSV = Path(__file__).parent / "demo" / "leads_demo.csv"
DEMO_MODE = not db.DB_PATH.exists() or os.environ.get("DEMO_MODE") == "1"
DEMO_BANNER = (
    "Demo mode: a read-only snapshot. This is an independent student project, "
    "not affiliated with Silicon Bricks or General Machines. Drafts were never sent."
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

# Load all leads from the database into a pandas DataFrame.
# In demo mode, load the snapshot CSV instead (it has no page_text column).
def load_leads():
    if DEMO_MODE:
        df = pd.read_csv(DEMO_CSV)
    else:
        db.init_db()  # makes sure the table exists, so an empty database still works
        conn = db.get_connection()
        df = pd.read_sql_query("SELECT * FROM leads", conn)
        conn.close()
    # Whole numbers everywhere; nullable Int64 keeps unscored leads empty instead of NaN/0.
    df["fit_score"] = pd.to_numeric(df["fit_score"], errors="coerce").round().astype("Int64")
    return df


# True for cells that hold real text (not None and not just spaces).
def is_filled(column):
    return column.fillna("").astype(str).str.strip() != ""


# Turn None / NaN into an empty string, so text widgets always get text.
def as_text(value):
    if value is None or pd.isna(value):
        return ""
    return str(value)


# Turn a stored "YYYY-MM-DD" string into a date, or None if empty or invalid.
def as_date(value):
    text = as_text(value).strip()
    if not text:
        return None
    try:
        return datetime.date.fromisoformat(text[:10])
    except ValueError:
        return None


# Blank text is saved as NULL, so "not empty" checks stay accurate.
def blank_to_none(text):
    text = text.strip()
    return text if text else None


# Save the edited fields of one lead back to the database.
# A lead saved as low_fit loses its email subject and draft.
def save_lead(lead_id, email_subject, email_draft, status, follow_up_date, notes):
    if status == "low_fit":
        email_subject, email_draft = "", ""
    conn = db.get_connection()
    conn.execute(
        """
        UPDATE leads
        SET email_subject = ?, email_draft = ?, status = ?, follow_up_date = ?, notes = ?
        WHERE id = ?
        """,
        (
            blank_to_none(email_subject),
            blank_to_none(email_draft),
            status,
            follow_up_date.isoformat() if follow_up_date else None,
            blank_to_none(notes),
            lead_id,
        ),
    )
    conn.commit()
    conn.close()


# Statuses whose page_text is unusable (e.g. a bot-check page), so manual research replaces it.
REPLACE_TEXT_STATUSES = ("needs_manual_research", "fetch_failed", "low_fit")


# Add manually verified research to a lead and queue it for enrich.py again.
def save_manual_research(lead_id, status, old_page_text, facts, source_url):
    block = f"[SOURCE: manual - {source_url}]\n{facts}"
    old_text = old_page_text.strip()
    if status in REPLACE_TEXT_STATUSES or not old_text:
        page_text = block
    else:
        page_text = f"{old_text}\n{block}"
    conn = db.get_connection()
    conn.execute(
        """
        UPDATE leads
        SET page_text = ?, status = 'researched', email_subject = NULL, email_draft = NULL,
            notes = 'manual research added'
        WHERE id = ?
        """,
        (page_text, lead_id),
    )
    conn.commit()
    conn.close()


# Count leads per value of a column, for the bar charts.
def count_by(df, column):
    counts = df[column].fillna("(none)").replace("", "(none)").value_counts()
    return counts.rename("leads")


# Build an Excel file in memory and return its bytes.
def to_excel_bytes(df):
    buffer = BytesIO()
    df.to_excel(buffer, index=False, engine="openpyxl")
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# 1. Title and banner
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Silicon Bricks Leads", layout="wide")
if DEMO_MODE:
    st.warning(DEMO_BANNER)
st.title("Silicon Bricks - Lead Research & Outreach")
st.info("Drafts only. This tool never sends email.")

if DEMO_MODE and not DEMO_CSV.exists():
    st.error("Demo data not found. Run export_demo.py to create demo/leads_demo.csv.")
    st.stop()

leads = load_leads()

if leads.empty:
    if DEMO_MODE:
        st.warning("The demo snapshot has no leads.")
    else:
        st.warning("No leads in the database yet. Run import_leads.py to add some.")
    st.stop()

# Leads with no score count as 0 for filtering and metrics.
leads["score_for_filter"] = leads["fit_score"].fillna(0)

# Borderline leads: enrich.py flagged them in notes for a human to check.
leads["borderline"] = leads["notes"].fillna("").astype(str).str.contains(BORDERLINE_NOTE, regex=False)
leads["review"] = leads["borderline"].map({True: BORDERLINE_ICON, False: ""})


# ---------------------------------------------------------------------------
# 2. Sidebar filters
# ---------------------------------------------------------------------------

st.sidebar.header("Filters")

all_statuses = sorted(leads["status"].dropna().unique())
all_categories = sorted(leads["category"].dropna().unique())

chosen_statuses = st.sidebar.multiselect(
    "Status", all_statuses, help="Leave empty to show all statuses."
)
chosen_categories = st.sidebar.multiselect(
    "Category", all_categories, help="Leave empty to show all categories."
)
min_score = st.sidebar.slider(
    "Minimum fit score", min_value=0, max_value=10, value=0,
    help="Leads with no score count as 0.",
)

# Apply the filters one by one.
filtered = leads
if chosen_statuses:
    filtered = filtered[filtered["status"].isin(chosen_statuses)]
if chosen_categories:
    filtered = filtered[filtered["category"].isin(chosen_categories)]
filtered = filtered[filtered["score_for_filter"] >= min_score]

st.sidebar.caption(f"Showing {len(filtered)} of {len(leads)} leads")


# ---------------------------------------------------------------------------
# 3. Metrics row (for the filtered leads)
# ---------------------------------------------------------------------------

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Total leads", len(filtered))
col2.metric("Researched", int(is_filled(filtered["researched_at"]).sum()))
is_qualified = filtered["status"].isin(QUALIFIED_STATUSES)
col3.metric("Qualified", int(is_qualified.sum()))
col4.metric("Emails drafted", int((is_qualified & is_filled(filtered["email_draft"])).sum()))
col5.metric("Needs manual research", int((filtered["status"] == "needs_manual_research").sum()))
col6.metric("Borderline (needs review)", int(filtered["borderline"].sum()))


# ---------------------------------------------------------------------------
# 4. Charts
# ---------------------------------------------------------------------------

if filtered.empty:
    st.info("No leads match these filters.")
else:
    chart1, chart2, chart3 = st.columns(3)
    with chart1:
        st.subheader("By status")
        st.bar_chart(count_by(filtered, "status"))
    with chart2:
        st.subheader("By category")
        st.bar_chart(count_by(filtered, "category"))
    with chart3:
        st.subheader("By city")
        st.bar_chart(count_by(filtered, "city"))


# ---------------------------------------------------------------------------
# 5. Lead table (highest fit score first, unscored leads last)
# ---------------------------------------------------------------------------

st.header("Leads")
sorted_leads = filtered.sort_values("fit_score", ascending=False, na_position="last")
st.dataframe(sorted_leads[TABLE_COLUMNS], hide_index=True)


# ---------------------------------------------------------------------------
# 6. Lead detail and editing
# ---------------------------------------------------------------------------

st.header("Lead detail")

# Show the message from the last save (it survives the page refresh below).
if "save_message" in st.session_state:
    st.success(st.session_state.pop("save_message"))

if sorted_leads.empty:
    st.info("No leads to show. Change the filters to see more.")
else:
    # Pick by id (company names might repeat), but show the company name.
    names = dict(zip(sorted_leads["id"], sorted_leads["company"]))
    lead_id = st.selectbox("Company", list(names), format_func=lambda i: names[i])
    lead = sorted_leads[sorted_leads["id"] == lead_id].iloc[0]

    # Read-only information
    website = as_text(lead["website"])
    link = website if website.startswith("http") else "https://" + website
    st.markdown(f"**Website:** [{website}]({link})")
    st.markdown(f"**Research summary:** {as_text(lead['research_summary']) or '-'}")
    st.markdown(f"**Score reason:** {as_text(lead['score_reason']) or '-'}")
    st.markdown(f"**Angle:** {as_text(lead['angle']) or '-'}")
    st.markdown(f"**Notes:** {as_text(lead['notes']) or '-'}")

    with st.expander("Source text the AI used", expanded=False):
        if DEMO_MODE:
            st.text("Not included in the public demo. Evidence quotes are in the score reason.")
        else:
            st.text(as_text(lead["page_text"]) or "No page text saved.")

    if DEMO_MODE:
        # Read-only: the editable fields as plain text, no manual research, no saving.
        st.subheader("Email draft")
        st.markdown(f"**Email subject:** {as_text(lead['email_subject']) or '-'}")
        st.text(as_text(lead["email_draft"]) or "No draft.")
        st.markdown(f"**Status:** {as_text(lead['status']) or '-'}")
        follow_up = as_date(lead["follow_up_date"])
        st.markdown(f"**Follow-up date:** {follow_up.isoformat() if follow_up else '-'}")
    else:
        with st.expander("Add manual research", expanded=False):
            facts = st.text_area(
                "Facts you verified (from public sources)", key=f"facts_{lead_id}"
            )
            source_url = st.text_input("Source URL", key=f"source_{lead_id}")
            if st.button("Save research", key=f"save_research_{lead_id}"):
                if not facts.strip() or not source_url.strip():
                    st.error("Fill in both the facts and the source URL.")
                else:
                    save_manual_research(
                        int(lead_id), as_text(lead["status"]), as_text(lead["page_text"]),
                        facts.strip(), source_url.strip(),
                    )
                    st.session_state["save_message"] = (
                        f"Saved manual research for {lead['company']}. "
                        "Now run: python enrich.py"
                    )
                    st.rerun()

        # Editable fields. Each key includes the lead id, so switching
        # leads shows that lead's own values.
        st.subheader("Edit")
        email_subject = st.text_input(
            "Email subject", as_text(lead["email_subject"]), key=f"subject_{lead_id}"
        )
        email_draft = st.text_area(
            "Email draft", as_text(lead["email_draft"]), height=350, key=f"draft_{lead_id}"
        )

        # Keep an unexpected stored status selectable instead of crashing.
        current_status = as_text(lead["status"]) or "new"
        status_choices = STATUS_OPTIONS if current_status in STATUS_OPTIONS else STATUS_OPTIONS + [current_status]
        status = st.selectbox(
            "Status", status_choices, index=status_choices.index(current_status), key=f"status_{lead_id}"
        )

        follow_up_date = st.date_input(
            "Follow-up date (optional)", value=as_date(lead["follow_up_date"]), key=f"follow_{lead_id}"
        )
        notes = st.text_area("Notes", as_text(lead["notes"]), key=f"notes_{lead_id}")

        if st.button("Save changes", type="primary"):
            save_lead(int(lead_id), email_subject, email_draft, status, follow_up_date, notes)
            if status == "low_fit":
                # Drop the edit boxes' old text so they show the cleared subject and draft.
                st.session_state.pop(f"subject_{lead_id}", None)
                st.session_state.pop(f"draft_{lead_id}", None)
            st.session_state["save_message"] = f"Saved changes for {lead['company']}."
            st.rerun()  # reload so the table, charts and metrics show the new values


# ---------------------------------------------------------------------------
# 7. Export the filtered leads (without page_text)
# ---------------------------------------------------------------------------

st.header("Export")
export = sorted_leads.drop(
    columns=["page_text", "score_for_filter", "borderline", "review"], errors="ignore"
)
today = datetime.date.today().isoformat()

download1, download2 = st.columns(2)
download1.download_button(
    "Download CSV",
    data=export.to_csv(index=False).encode("utf-8"),
    file_name=f"leads_{today}.csv",
    mime="text/csv",
    disabled=export.empty,
)
download2.download_button(
    "Download Excel",
    data=to_excel_bytes(export),
    file_name=f"leads_{today}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    disabled=export.empty,
)
