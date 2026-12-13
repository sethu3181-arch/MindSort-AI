"""
MindSort AI - adaptive Gmail folders (multi-user version, PostgreSQL).

Every card and training example is scoped to its user.
Nothing here writes to Gmail.
"""

import html
import re
from datetime import date, datetime, timedelta
from urllib.parse import quote

_connect = None


# ------------------------------------------------------------
# 0. DATABASE INITIALIZATION
# ------------------------------------------------------------

def init(connect_db):
    """Create folder cards and training tables without deleting data."""
    global _connect
    _connect = connect_db

    conn = _connect()
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS folder_cards (
                id BIGSERIAL PRIMARY KEY,
                user_id BIGINT,
                gmail_account TEXT DEFAULT '',
                gmail_message_id TEXT DEFAULT '',
                subject TEXT,
                sender TEXT,
                folder TEXT,
                key_points TEXT,
                open_date TEXT,
                close_date TEXT,
                received_at TEXT,
                link TEXT,
                search_text TEXT,
                is_corrected INTEGER DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS training_examples (
                id BIGSERIAL PRIMARY KEY,
                user_id BIGINT NOT NULL,
                example_text TEXT NOT NULL,
                target_folder TEXT NOT NULL,
                source TEXT DEFAULT 'correction',
                created_at TEXT
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_training_user ON training_examples(user_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_folder_user ON folder_cards(user_id)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS custom_folders (
                user_id BIGINT NOT NULL,
                folder_name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, folder_name)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS hidden_default_folders (
                user_id BIGINT NOT NULL,
                folder_name TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, folder_name)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS folder_instructions (
                user_id BIGINT NOT NULL,
                folder_name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, folder_name)
            )
        """)
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_folder_card_unique
            ON folder_cards(user_id, gmail_account, gmail_message_id)
        """)
        # Gmail read / starred status (NULL = unknown, e.g. imported before this feature).
        conn.execute("ALTER TABLE folder_cards ADD COLUMN IF NOT EXISTS is_read BOOLEAN")
        conn.execute("ALTER TABLE folder_cards ADD COLUMN IF NOT EXISTS is_starred BOOLEAN")
        conn.commit()
    finally:
        conn.close()


# ------------------------------------------------------------
# 1. ADAPTIVE FOLDERS
# ------------------------------------------------------------

FOLDER_RULES = {
    "Hackathon": [
        "hackathon", "hack-a-thon", "buildathon", "devpost",
        "devfolio", "unstop", "coding competition",
        "innovation challenge", "hackathon registration",
        "problem statement", "prototype competition",
        "ideathon", "datathon", "codeathon", "hack",
        "challenge", "competition", "prize pool", "shortlisted",
        "round 1", "round 2", "team formation", "mentors",
        "pitch", "demo day", "mlh", "idea submission",
        "build a solution", "innovation", "participants"
    ],

    "Study": [
        "assignment", "assignments", "exam", "examination",
        "semester", "syllabus", "lecture", "lectures",
        "course", "courses", "coursework", "homework",
        "professor", "university", "college", "quiz",
        "timetable", "internal marks", "lab record",

        "study material", "learning material", "learning resources",
        "course material", "academic material", "lecture notes",
        "class notes", "study notes", "revision notes",
        "textbook", "text books", "reference book",
        "reading material", "academic resources",
        "educational resources",

        "online course", "online learning", "e-learning",
        "coursera", "udemy", "edx", "nptel",
        "swayam", "khan academy", "skillshare",
        "course enrollment", "course enrolment",
        "course completion", "course certificate",
        "learning platform", "training course",

        "class schedule", "class announcement",
        "academic calendar", "academic notice",
        "class test", "internal assessment",
        "question paper", "previous year questions",
        "practical exam", "lab examination",
        "lab assignment", "project submission",
        "record submission", "attendance",
        "student portal", "faculty", "department",

        "tutorial", "tutorials", "certification",
        "certificate course", "educational webinar",
        "training materials", "training module",
        "training session", "lesson", "lessons",
        "learning path", "practice test",
        "mock test", "workbook", "workshop materials",
        "download notes", "download study material",
        "course reminder", "assignment submission",
        "exam schedule", "exam results"
    ],

    "Work": [
        "meeting", "standup", "sprint", "client",
        "stakeholder", "agenda", "action items",
        "quarterly", "jira", "confluence",
        "pull request", "deployment", "onboarding",
        "project update", "performance review"
    ],

    "Jobs & Career": [
        "interview", "recruiter", "job opening",
        "your application", "offer letter", "hiring",
        "resume", "candidate", "naukri",
        "linkedin", "position", "job opportunity",
        "career opportunity", "placement drive",
        "campus placement", "internship opportunity",
        "job application"
    ],

    "Finance & Bills": [
        "invoice", "payment", "bill", "receipt",
        "statement", "due date", "emi",
        "subscription", "refund", "transaction",
        "payslip", "salary", "tax"
    ],

    "Events": [
        "webinar", "workshop", "conference",
        "meetup", "seminar", "summit", "rsvp",
        "masterclass", "bootcamp", "event"
    ],

    "Travel": [
        "flight", "itinerary", "pnr", "hotel",
        "boarding pass", "train", "booking"
    ],

    "Orders & Shopping": [
        "order", "shipped", "delivered",
        "delivery", "tracking", "amazon", "flipkart"
    ],

    # Strict list: no generic "password" / "sign in", because course
    # platforms use those words in almost every email.
    "Security & Accounts": [
        "verification code", "otp", "one-time password",
        "security alert", "new login", "two-factor",
        "unauthorized access", "suspicious login",
        "account recovery", "password reset", "reset your password",
        "login attempt", "account verification", "security notice"
    ],

    "Newsletters & Promotions": [
        "unsubscribe", "newsletter", "% off",
        "discount", "promo", "sale"
    ],
}

WEIGHT = {
    "Newsletters & Promotions": 0.5,
    "Hackathon": 1.5,
}

# The sender's address is a strong clue
SENDER_HINTS = {
    "Hackathon": ["devpost", "devfolio", "unstop", "hackerearth",
                  "mlh.io", "hack2skill", "dorahacks", "kaggle"],
    "Study": ["coursera", "udemy", "edx", "nptel", "swayam",
              "khanacademy", "skillshare", ".edu", ".ac.in"],
}

SECURITY_SUBJECT_TERMS = [
    "unauthorized access", "suspicious login", "security alert",
    "password reset", "new login", "account recovery",
    "verification code", "two-factor authentication"
]

STUDY_SUBJECT_TERMS = [
    "assignment", "study material", "course material",
    "lecture notes", "class notes", "study notes",
    "online course", "course completion",
    "course certificate", "exam", "syllabus",
    "homework", "tutorial", "learning resources",
    "academic notice", "training material",
    "question paper", "course enrollment",
    "course enrolment", "certification"
]

STOP_WORDS = {
    "the", "and", "for", "you", "your", "are",
    "with", "this", "that", "from", "have",
    "has", "will", "our", "about", "please",
    "dear", "hello", "regards", "there",
    "their", "they", "would", "could"
}

MIN_SCORE = 2


def folder_catalog(user_id=None):
    """Visible built-in and custom folders, with user-specific instructions."""
    hidden=set(); custom=[]; descriptions={}
    if user_id and _connect:
        hidden={r["folder_name"] for r in _rows(
            "SELECT folder_name FROM hidden_default_folders WHERE user_id = %s", (user_id,))}
        custom=[(r["folder_name"], r["description"] or "") for r in _rows(
            "SELECT folder_name, description FROM custom_folders WHERE user_id = %s ORDER BY folder_name", (user_id,))]
        descriptions=folder_descriptions(user_id)
    defaults=[(n, descriptions.get(n, "Default folder")) for n in FOLDER_RULES if n not in hidden]
    return defaults + custom + [("Uncategorized","Emails that do not fit another category")]

def folder_descriptions(user_id=None):
    if not user_id or not _connect: return {}
    custom={r["folder_name"]:r["description"] or "" for r in _rows(
        "SELECT folder_name, description FROM custom_folders WHERE user_id = %s", (user_id,))}
    defaults={r["folder_name"]:r["description"] or "" for r in _rows(
        "SELECT folder_name, description FROM folder_instructions WHERE user_id = %s", (user_id,))}
    custom.update(defaults)
    return custom



def save_custom_folder(user_id, name, description):
    if not user_id: return "Please log in again."
    name=(name or "").strip(); description=(description or "").strip()
    if len(name)<2 or len(name)>40: return "Folder names must be 2–40 characters."
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 &_()\-]{1,39}", name):
        return "Use letters, numbers, spaces, hyphens, underscores, or parentheses in the name."
    if name.lower()=="uncategorized": return "Uncategorized cannot be trained as a regular folder."
    if not description: return "Please describe what emails belong in this folder."
    if len(description)>1000: return "Training instructions must be 1,000 characters or fewer."
    conn=_connect()
    try:
        if name in FOLDER_RULES:
            conn.execute("INSERT INTO folder_instructions (user_id,folder_name,description) VALUES (%s,%s,%s) ON CONFLICT (user_id,folder_name) DO UPDATE SET description=EXCLUDED.description, updated_at=CURRENT_TIMESTAMP",(user_id,name,description))
        else:
            conn.execute("INSERT INTO custom_folders (user_id,folder_name,description) VALUES (%s,%s,%s) ON CONFLICT (user_id,folder_name) DO UPDATE SET description=EXCLUDED.description",(user_id,name,description))
        conn.execute("DELETE FROM hidden_default_folders WHERE user_id=%s AND folder_name=%s",(user_id,name))
        conn.commit()
    finally: conn.close()
    return f"Saved training for **{name}**. Groq will use these instructions when sorting emails."


def delete_folder(user_id, name):
    if not user_id: return "Please log in again."
    name=(name or "").strip()
    if not name or name=="Uncategorized": return "Uncategorized cannot be deleted."
    conn=_connect()
    try:
        if name in FOLDER_RULES:
            conn.execute("INSERT INTO hidden_default_folders (user_id,folder_name) VALUES (%s,%s) ON CONFLICT DO NOTHING",(user_id,name))
            conn.execute("DELETE FROM folder_instructions WHERE user_id=%s AND folder_name=%s",(user_id,name))
        else:
            cur=conn.execute("DELETE FROM custom_folders WHERE user_id=%s AND folder_name=%s",(user_id,name))
            if cur.rowcount==0: return "Folder not found in your account."
            conn.execute("DELETE FROM training_examples WHERE user_id=%s AND target_folder=%s",(user_id,name))
        conn.execute("UPDATE folder_cards SET folder='Uncategorized',is_corrected=0 WHERE user_id=%s AND folder=%s",(user_id,name))
        conn.commit()
    finally: conn.close()
    return f"Folder **{name}** deleted. Its emails were kept and moved to Uncategorized."


def visible_folder_names(user_id=None):
    return [name for name,_description in folder_catalog(user_id)]



def _hits(text, keywords):
    """Count keyword matches using word boundaries."""
    total = 0
    for keyword in keywords:
        pattern = r"\b" + re.escape(keyword.lower()) + r"\b"
        if re.search(pattern, text, re.I):
            total += 1
    return total


def classify_folder(subject, body, user_id=None, examples=None, sender=""):
    """
    Classify an email using folder rules, the sender, and the user's
    own saved training examples.
    """

    subject = (subject or "").lower()
    body = (body or "").lower()[:3000]
    sender = (sender or "").lower()
    full_text = subject + " " + body

    scores = {}

    for folder, words in FOLDER_RULES.items():
        subject_score = _hits(subject, words)
        body_score = _hits(body, words)
        score = (3 * subject_score + body_score) * WEIGHT.get(folder, 1)
        scores[folder] = score

    # Sender hint
    for folder_name, hints in SENDER_HINTS.items():
        if any(h in sender for h in hints):
            scores[folder_name] = scores.get(folder_name, 0) + 4

    # Security only wins when the subject itself is a security message
    if any(t in subject for t in SECURITY_SUBJECT_TERMS):
        scores["Security & Accounts"] = max(
            scores.get("Security & Accounts", 0), 5
        )
    else:
        scores["Security & Accounts"] = scores.get("Security & Accounts", 0) * 0.5

    # Study subject terms
    if any(term in subject for term in STUDY_SUBJECT_TERMS):
        scores["Study"] = max(scores.get("Study", 0), 4)

    # Learn from this user's own corrections only.
    if examples is None and user_id and _connect:
        examples = _rows(
            """
            SELECT example_text, target_folder
            FROM training_examples
            WHERE user_id = %s
            """,
            (user_id,)
        )

    if examples:
        current_words = {
            word for word in re.findall(r"[a-z0-9]{3,}", full_text)
            if word not in STOP_WORDS
        }

        for example in examples:
            target = example["target_folder"]

            if target not in visible_folder_names(user_id):
                continue

            example_words = {
                word for word in re.findall(
                    r"[a-z0-9]{3,}",
                    (example["example_text"] or "").lower()
                )
                if word not in STOP_WORDS
            }

            if not current_words or not example_words:
                continue

            overlap = current_words.intersection(example_words)

            if len(overlap) >= 2:
                similarity = len(overlap) / max(1, len(example_words) ** 0.5)
                learned_score = 2.5 + similarity * 2
                scores[target] = max(scores.get(target, 0), learned_score)

    if not scores:
        return "Uncategorized"

    best = max(scores, key=scores.get)
    return best if scores[best] >= MIN_SCORE else "Uncategorized"


# ------------------------------------------------------------
# 2. DATE DETECTION
# ------------------------------------------------------------

MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4,
    "may": 5, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12
}

MON = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)

DMY = re.compile(
    rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m>{MON})\b\.?"
    rf"(?:,?\s+(?P<y>\d{{4}}))?",
    re.I
)

MDY = re.compile(
    rf"\b(?P<m>{MON})\b\.?\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b"
    rf"(?:,?\s+(?P<y>\d{{4}}))?",
    re.I
)

ISO = re.compile(r"\b(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})\b")

SHORT_RANGE = re.compile(
    rf"\b(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\s*(?:-|–|—|to|till|until)\s*"
    rf"(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<m>{MON})\b\.?"
    rf"(?:,?\s+(?P<y>\d{{4}}))?",
    re.I
)

JOINER = re.compile(r"^\s*(?:-|–|—|to|till|until|through)\s*$", re.I)

OPEN_WORDS = [
    "opens", "open from", "opening", "starts",
    "start date", "begins", "commences", "from", "launch"
]

CLOSE_WORDS = [
    "deadline", "last date", "closes", "closing",
    "close on", "due", "ends", "end date",
    "submit by", "submissions by", "register by",
    "registrations by", "apply by", "on or before",
    "until", "before"
]


def _make_date(day, month, year, received):
    try:
        month = (
            MONTHS[month.lower()[:3]]
            if isinstance(month, str)
            else month
        )

        if year:
            return date(int(year), month, int(day))

        d = date(received.year, month, int(day))

        if d < received - timedelta(days=30):
            d = date(received.year + 1, month, int(day))

        return d

    except (ValueError, KeyError):
        return None


def find_dates(text, received):
    """Returns sorted list of (start, end, date, short_range_start_date_or_None)."""

    found, taken = [], []

    def free(a, b):
        return all(b <= s or a >= e for s, e in taken)

    for m in SHORT_RANGE.finditer(text):
        end = _make_date(m["d"], m["m"], m["y"], received)
        start = _make_date(m["d1"], m["m"], m["y"], received)

        if end and start and free(m.start(), m.end()):
            found.append((m.start(), m.end(), end, start))
            taken.append((m.start(), m.end()))

    for rx in (DMY, MDY):
        for m in rx.finditer(text):
            d = _make_date(m["d"], m["m"], m["y"], received)

            if d and free(m.start(), m.end()):
                found.append((m.start(), m.end(), d, None))
                taken.append((m.start(), m.end()))

    for m in ISO.finditer(text):
        try:
            d = date(int(m["y"]), int(m["mo"]), int(m["d"]))
        except ValueError:
            continue

        if free(m.start(), m.end()):
            found.append((m.start(), m.end(), d, None))
            taken.append((m.start(), m.end()))

    return sorted(found, key=lambda x: x[0])


def _nearest(window, words):
    return max((window.rfind(word) for word in words), default=-1)


def detect_open_close(text, received):
    """Returns (open_iso or None, close_iso or None). Only dates found in the text."""

    text = text or ""
    items = find_dates(text, received)

    opens, closes = [], []
    i = 0

    while i < len(items):
        s, e, d, range_start = items[i]

        if range_start:
            opens.append(range_start)
            closes.append(d)

        elif (
            i + 1 < len(items)
            and JOINER.match(text[e:items[i + 1][0]])
        ):
            opens.append(d)
            closes.append(items[i + 1][2])
            i += 1

        else:
            window = text[max(0, s - 50):s].lower()
            o = _nearest(window, OPEN_WORDS)
            c = _nearest(window, CLOSE_WORDS)

            if c > o:
                closes.append(d)
            elif o > c:
                opens.append(d)

        i += 1

    today = date.today()
    upcoming = [d for d in closes if d >= today]

    close = (
        min(upcoming)
        if upcoming
        else (max(closes) if closes else None)
    )
    opening = min(opens) if opens else None

    return (
        opening.isoformat() if opening else None,
        close.isoformat() if close else None
    )


# ------------------------------------------------------------
# 3. KEY POINTS
# ------------------------------------------------------------

ACTION_WORDS = [
    "register", "registration", "submit", "submission",
    "deadline", "apply", "join", "eligible",
    "eligibility", "prize", "invited", "required",
    "must", "open", "exam", "assignment",
    "meeting", "payment", "due", "participants",
    "finalist", "team", "venue", "schedule",
    "fee", "certificate", "attend", "bring"
]


def extract_key_points(body, limit=3):
    lines = []

    for line in (body or "").splitlines():
        low = line.strip().lower()

        if (
            not low
            or low.startswith(">")
            or "unsubscribe" in low
            or "view in browser" in low
        ):
            continue

        if re.fullmatch(r"\S*https?://\S+", low):
            continue

        lines.append(line.strip())

    text = " ".join(lines)
    parts = re.split(r"(?<=[.!?])\s+|\s[•\-*]\s", text)

    cands = []

    for p in parts:
        p = p.strip(" -•*\t")

        if (
            25 <= len(p) <= 300
            and not re.match(
                r"(hi|hello|dear|thanks|regards|best)\b",
                p.lower()
            )
        ):
            cands.append(p)

    scored = [
        (sum(word in c.lower() for word in ACTION_WORDS), i, c)
        for i, c in enumerate(cands)
    ]

    top = sorted(
        [s for s in scored if s[0] > 0],
        key=lambda s: (-s[0], s[1])
    )[:limit]

    chosen = (
        [c for _, _, c in sorted(top, key=lambda s: s[1])]
        or cands[:2]
    )

    return [
        c if len(c) <= 160 else c[:157].rstrip() + "…"
        for c in chosen
    ]


# ------------------------------------------------------------
# 4. SAVE A CARD
# ------------------------------------------------------------

def save_folder_card(
    cursor,
    user_id,
    account,
    message_id,
    subject,
    sender,
    body,
    received,
    folder_override=None,
    is_read=None,
    is_starred=None,
):
    """Save a Gmail email without duplicating an existing card.

    When the import pipeline has already completed semantic AI classification,
    use that exact folder decision instead of running the older local keyword
    classifier a second time.

    is_read / is_starred come from Gmail's labels at import time
    (None = unknown).
    """

    body = body or ""
    full_text = f"{subject}\n{body}"

    open_iso, close_iso = detect_open_close(full_text, received.date())
    selected_folder = (folder_override or "").strip()
    if not selected_folder:
        selected_folder = classify_folder(subject, body, user_id, sender=sender)
    if not selected_folder:
        selected_folder = "Uncategorized"

    link = (
        f"https://mail.google.com/mail/u/"
        f"?authuser={quote(account)}#all/{message_id}"
    )

    cursor.execute("""
        INSERT INTO folder_cards
        (
            user_id, gmail_account, gmail_message_id,
            subject, sender, folder, key_points,
            open_date, close_date, received_at,
            link, search_text, is_read, is_starred
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT DO NOTHING
    """, (
        user_id,
        account,
        message_id,
        subject,
        sender,
        selected_folder,
        "\n".join(extract_key_points(body)),
        open_iso,
        close_iso,
        received.isoformat(),
        link,
        body[:1500],
        is_read,
        is_starred,
    ))


# ------------------------------------------------------------
# 5. PERSONAL TRAINING CENTER
# ------------------------------------------------------------

def training_card_choices(user_id):
    """Return searchable, distinct email choices for the signed-in user."""
    if not user_id:
        return []

    rows = _rows("""
        SELECT id, subject, sender, folder, received_at
        FROM folder_cards
        WHERE user_id = %s
        ORDER BY received_at DESC
        LIMIT 500
    """, (user_id,))

    choices = []
    for r in rows:
        subject = (r["subject"] or "(No subject)").strip()
        sender = (r["sender"] or "Unknown sender").strip()
        folder = (r["folder"] or "Uncategorized").strip()
        received = str(r["received_at"] or "")[:10]
        # Include the ID to distinguish emails with identical subjects/senders.
        label = f"{subject} | {sender} | {folder} | {received} | #{r['id']}"
        choices.append((label, str(r["id"])))
    return choices


def get_training_card(user_id, card_id):
    """Show one selected email, only if it belongs to this user."""

    if not user_id or not card_id:
        return "Choose an email first."

    try:
        card_id = int(card_id)
    except (TypeError, ValueError):
        return "Please choose a valid email."

    rows = _rows("""
        SELECT subject, sender, folder, search_text, key_points
        FROM folder_cards
        WHERE id = %s AND user_id = %s
        LIMIT 1
    """, (card_id, user_id))

    if not rows:
        return "Email not found in your account."

    r = rows[0]

    return (
        f"### {r['subject'] or '(No subject)'}\n\n"
        f"**From:** {r['sender'] or 'Unknown sender'}\n\n"
        f"**Current folder:** {r['folder'] or 'Uncategorized'}\n\n"
        f"**Email text:**\n\n"
        f"{(r['search_text'] or '')[:1500]}\n\n"
        f"**Key points:**\n\n"
        f"{r['key_points'] or 'No key points detected.'}"
    )


def correct_card(user_id, card_id, target_folder):
    """Save a private correction and update that user's selected card."""

    allowed = visible_folder_names(user_id)

    if not user_id:
        return "Please log in again."

    if target_folder not in allowed:
        return "Please choose a valid folder."

    try:
        card_id = int(card_id)
    except (TypeError, ValueError):
        return "Please select an email first."

    conn = _connect()
    try:
        row = conn.execute("""
            SELECT subject, search_text
            FROM folder_cards
            WHERE id = %s AND user_id = %s
        """, (card_id, user_id)).fetchone()

        if not row:
            return "That email was not found in your account."

        subject = row["subject"] or ""
        body = row["search_text"] or ""
        example_text = (subject + " " + body).strip()[:2000]

        conn.execute("""
            UPDATE folder_cards
            SET folder = %s, is_corrected = 1
            WHERE id = %s AND user_id = %s
        """, (target_folder, card_id, user_id))

        conn.execute("""
            INSERT INTO training_examples
            (user_id, example_text, target_folder, source, created_at)
            VALUES (%s, %s, %s, 'correction', %s)
        """, (
            user_id,
            example_text,
            target_folder,
            datetime.now().isoformat(timespec="seconds")
        ))

        conn.commit()
    finally:
        conn.close()

    return (
        f"Correction saved! This email is now in **{target_folder}**.\n\n"
        "Your personal classifier can use this example for future emails. "
        "It is not shared with other accounts."
    )


def reclassify_user_cards(user_id):
    """Reclassify this user's old cards, but never overwrite corrections."""

    if not user_id:
        return "Please log in again."

    examples = _rows("""
        SELECT example_text, target_folder
        FROM training_examples
        WHERE user_id = %s
    """, (user_id,))

    conn = _connect()
    changed = 0
    try:
        rows = conn.execute("""
            SELECT id, subject, sender, search_text, folder
            FROM folder_cards
            WHERE user_id = %s AND COALESCE(is_corrected, 0) = 0
        """, (user_id,)).fetchall()

        for r in rows:
            new_folder = classify_folder(
                r["subject"], r["search_text"], user_id, examples,
                sender=r["sender"]
            )

            if new_folder == r["folder"]:
                continue

            cur = conn.execute("""
                UPDATE folder_cards
                SET folder = %s
                WHERE id = %s AND user_id = %s
                  AND COALESCE(is_corrected, 0) = 0
            """, (new_folder, r["id"], user_id))
            changed += cur.rowcount

        conn.commit()
    finally:
        conn.close()

    return (
        f"Reclassification complete. Updated {changed} of your emails. "
        "Your manually corrected emails were protected."
    )


def training_summary(user_id):
    """Show the number of private examples saved for this user."""

    if not user_id:
        return "Please log in again."

    rows = _rows("""
        SELECT target_folder, COUNT(*) AS total
        FROM training_examples
        WHERE user_id = %s
        GROUP BY target_folder
        ORDER BY total DESC
    """, (user_id,))

    if not rows:
        return (
            "No personal training examples yet. "
            "Correct an email to begin."
        )

    total = sum(r["total"] for r in rows)

    details = "\n".join(
        f"- **{r['target_folder']}:** {r['total']} example(s)"
        for r in rows
    )

    return (
        f"### Your personal learning examples: {total}\n\n"
        f"{details}"
    )


# ------------------------------------------------------------
# 6. READING FOLDERS AND DRAWING CARDS
# ------------------------------------------------------------

SORT_OPTIONS = [
    "Recent",
    "New",
    "Old",
]

# Gmail-style status filter shown on the Mail page.
STATUS_OPTIONS = ["All", "Read", "Unread", "Starred", "Unstarred"]


def _rows(sql, params=()):
    conn = _connect()
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def has_card(cursor, user_id, account, message_id):
    return cursor.execute(
        """
        SELECT 1 AS found
        FROM folder_cards
        WHERE user_id = %s
          AND gmail_account = %s
          AND gmail_message_id = %s
        """,
        (user_id, account, message_id)
    ).fetchone() is not None


def list_accounts(user_id):
    """List connected Gmail addresses plus any legacy imported accounts."""
    if not user_id:
        return []

    rows = _rows(
        """
        SELECT DISTINCT account_name
        FROM (
            SELECT email AS account_name
            FROM gmail_connections
            WHERE user_id = %s AND COALESCE(email, '') <> ''
            UNION
            SELECT gmail_account AS account_name
            FROM folder_cards
            WHERE user_id = %s AND COALESCE(gmail_account, '') <> ''
        ) AS all_accounts
        ORDER BY account_name
        """,
        (user_id, user_id),
    )
    return [r["account_name"] for r in rows]


def folder_choices(user_id, account):
    if not user_id or not account:
        return []

    rows = _rows(
        """
        SELECT folder, COUNT(*) AS n
        FROM folder_cards
        WHERE user_id = %s
          AND gmail_account = %s
        GROUP BY folder
        """,
        (user_id, account)
    )

    counts = {str(r["folder"]): int(r["n"]) for r in rows}
    return [f"{name} ({counts.get(name, 0)})" for name in visible_folder_names(user_id)]


def _fmt(iso):
    if not iso:
        return "Not mentioned"

    d = date.fromisoformat(iso)
    return f"{d.day} {d:%B %Y}"


def _badge(close_iso):
    if not close_iso:
        return ""

    left = (date.fromisoformat(close_iso) - date.today()).days

    if left < 0:
        return '<span class="ms-badge ms-closed">Closed</span>'

    if left == 0:
        return '<span class="ms-badge ms-soon">Closes today</span>'

    cls = "ms-soon" if left <= 3 else "ms-open"

    return (
        f'<span class="ms-badge {cls}">'
        f'{left} day{"s" if left != 1 else ""} left'
        f'</span>'
    )


STYLE = """<style>
.ms-grid{
    display:grid;
    grid-template-columns:repeat(auto-fill,minmax(320px,1fr));
    gap:14px
}
.ms-card{
    border:1px solid var(--border-color-primary);
    border-radius:10px;
    padding:14px;
    background:var(--background-fill-secondary);
    color:var(--body-text-color)
}
.ms-head{
    display:flex;
    justify-content:space-between;
    gap:8px;
    align-items:flex-start
}
.ms-title{
    font-weight:600;
    font-size:1.02em;
    color:var(--body-text-color);
    text-decoration:none
}
.ms-title.ms-unread{font-weight:800}
.ms-star{color:#e0a100;margin-right:4px}
.ms-title:hover{text-decoration:underline}
.ms-from{
    font-size:.82em;
    opacity:.7;
    margin:4px 0 8px
}
.ms-card ul{
    margin:0 0 10px 18px;
    padding:0;
    font-size:.9em
}
.ms-card li{margin-bottom:4px}
.ms-dates{
    display:grid;
    grid-template-columns:1fr 1fr;
    gap:8px
}
.ms-box{
    border:1px solid var(--border-color-primary);
    border-radius:8px;
    padding:8px;
    font-size:.88em;
    background:var(--background-fill-primary)
}
.ms-box span{
    display:block;
    font-size:.78em;
    opacity:.7;
    margin-bottom:2px
}
.ms-badge{
    font-size:.75em;
    padding:2px 8px;
    border-radius:999px;
    white-space:nowrap;
    border:1px solid currentColor
}
.ms-open{color:#1a7f4b}
.ms-soon{color:#b45309}
.ms-closed{color:#9a3333}
.ms-empty{padding:18px;opacity:.7}
</style>"""


def message_html(text):
    return STYLE + f'<div class="ms-empty">{html.escape(text)}</div>'


def render_folder(user_id, account, folder_label, keyword, sort_by, status_filter="All"):
    if not user_id or not account or not folder_label:
        return STYLE + (
            '<div class="ms-empty">'
            'Choose an account and a folder to see its emails.'
            '</div>'
        )

    folder = folder_label.rsplit(" (", 1)[0]

    rows = [
        dict(r)
        for r in _rows(
            """
            SELECT *
            FROM folder_cards
            WHERE user_id = %s
              AND gmail_account = %s
              AND folder = %s
            """,
            (user_id, account, folder)
        )
    ]

    kw = (keyword or "").strip().lower()

    if kw:
        rows = [
            r for r in rows
            if kw in " ".join([
                r["subject"] or "",
                r["sender"] or "",
                r["key_points"] or "",
                r["search_text"] or ""
            ]).lower()
        ]

    # Gmail-style status filter. Emails imported before read/starred tracking
    # existed have NULL flags: they show under "All" only.
    if status_filter == "Read":
        rows = [r for r in rows if r.get("is_read") is True]
    elif status_filter == "Unread":
        rows = [r for r in rows if r.get("is_read") is False]
    elif status_filter == "Starred":
        rows = [r for r in rows if r.get("is_starred") is True]
    elif status_filter == "Unstarred":
        rows = [r for r in rows if r.get("is_starred") is False]

    # Recent = latest received mail; New = latest imported card; Old = earliest
    # imported card. Missing dates are kept at the bottom in all three modes.
    if sort_by == "Old":
        dated = sorted(rows, key=lambda r: (r.get("id") or 0))
    elif sort_by == "New":
        dated = sorted(rows, key=lambda r: (r.get("id") or 0), reverse=True)
    else:
        dated = sorted(
            [r for r in rows if r.get("received_at")],
            key=lambda r: r.get("received_at") or "",
            reverse=True,
        )
        dated += [r for r in rows if not r.get("received_at")]
    rows = dated

    if not rows:
        return STYLE + (
            '<div class="ms-empty">'
            'No emails match in this folder.'
            '</div>'
        )

    cards = []

    for r in rows:
        points = [p for p in (r["key_points"] or "").split("\n") if p]

        lis = "".join(
            f"<li>{html.escape(p)}</li>" for p in points
        ) or "<li>No key points detected</li>"

        received = (r["received_at"] or "")[:10]
        title_class = "ms-title ms-unread" if r.get("is_read") is False else "ms-title"
        star = '<span class="ms-star" title="Starred">★</span>' if r.get("is_starred") is True else ""

        cards.append(f"""
<div class="ms-card">
  <div class="ms-head">
    <a class="{title_class}"
       href="{html.escape(r['link'] or '#')}"
       target="_blank"
       rel="noopener">
       {star}{html.escape(r['subject'] or '(No subject)')}
    </a>
    {_badge(r['close_date'])}
  </div>
  <div class="ms-from">
    {html.escape(r['sender'] or '')}
    · received {html.escape(received)}
  </div>
  <ul>{lis}</ul>
  <div class="ms-dates">
    <div class="ms-box">
      <span>Opening date</span>
      {_fmt(r['open_date'])}
    </div>
    <div class="ms-box">
      <span>Closing date</span>
      {_fmt(r['close_date'])}
    </div>
  </div>
</div>
""")

    return STYLE + f'<div class="ms-grid">{"".join(cards)}</div>'
