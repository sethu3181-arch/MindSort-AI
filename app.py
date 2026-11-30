# ============================================================
# MINDSORT AI - MULTI-USER VERSION (PostgreSQL / Neon)
# ============================================================
# Required files:
#   app.py, database.py, mindsort_auth.py, mindsort_folders.py
#
# Required Render environment variables:
#   DATABASE_URL
#   MINDSORT_SECRET_KEY
#   GOOGLE_CLIENT_ID
#   GOOGLE_CLIENT_SECRET
#   GROQ_API_KEY
#
# Optional:
#   MINDSORT_INVITE_CODE
#
# Product behavior:
#   - Gmail import organizes/categorizes only. It never summarizes.
#   - Groq summarization runs only when the user clicks Summarize.
#   - Messages, tasks, folder cards and training examples are user-scoped.
#   - Gmail access is read-only.
# ============================================================

import base64
import json
import os
import re
import secrets
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, date
from zoneinfo import ZoneInfo
from html import escape

import gradio as gr
import pandas as pd
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from groq import Groq
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from starlette.middleware.sessions import SessionMiddleware

import mindsort_auth as auth
import mindsort_folders as folders
from database import connect_db, read_df


# ============================================================
# 1. CONFIGURATION
# ============================================================

MAX_MESSAGE_LENGTH = 5000
GROQ_MODEL = "openai/gpt-oss-20b"

# Change this value to: violet, ocean, emerald, or sunset.
# You can also set MINDSORT_VISUAL_THEME in Render environment variables.
VISUAL_THEME = os.environ.get("MINDSORT_VISUAL_THEME", "violet").strip().lower()

GOOGLE_REDIRECT_URI = (
    "https://mindsort-ai.onrender.com/oauth2callback"
)
GMAIL_SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly"
]
GMAIL_SLOTS = ("Gmail account 1", "Gmail account 2")
INDIA_TZ = ZoneInfo("Asia/Kolkata")


def local_today():
    return datetime.now(INDIA_TZ).date()

LOGIN_AGAIN = (
    "Your session has ended. Please refresh the page and log in again."
)

pending_oauth = {}
gmail_connections = {}


# ============================================================
# 2. DATABASE INITIALIZATION
# ============================================================

def setup_database():
    """Create the messages table and safely add newer columns."""
    conn = connect_db()

    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id BIGSERIAL PRIMARY KEY,
                user_id BIGINT,
                message TEXT,
                category TEXT,
                is_task TEXT,
                deadline TEXT,
                priority TEXT DEFAULT 'Normal',
                completed INTEGER DEFAULT 0,
                created_at TEXT,
                gmail_account TEXT,
                gmail_message_id TEXT
            )
        """)

        # Safe migrations for databases created by an earlier app version.
        migrations = [
            "ALTER TABLE messages ADD COLUMN IF NOT EXISTS user_id BIGINT",
            "ALTER TABLE messages ADD COLUMN IF NOT EXISTS message TEXT",
            "ALTER TABLE messages ADD COLUMN IF NOT EXISTS category TEXT",
            "ALTER TABLE messages ADD COLUMN IF NOT EXISTS is_task TEXT",
            "ALTER TABLE messages ADD COLUMN IF NOT EXISTS deadline TEXT",
            "ALTER TABLE messages ADD COLUMN IF NOT EXISTS priority TEXT DEFAULT 'Normal'",
            "ALTER TABLE messages ADD COLUMN IF NOT EXISTS completed INTEGER DEFAULT 0",
            "ALTER TABLE messages ADD COLUMN IF NOT EXISTS created_at TEXT",
            "ALTER TABLE messages ADD COLUMN IF NOT EXISTS gmail_account TEXT",
            "ALTER TABLE messages ADD COLUMN IF NOT EXISTS gmail_message_id TEXT",
        ]

        for statement in migrations:
            conn.execute(statement)

        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_gmail_message_user
            ON messages(user_id, gmail_account, gmail_message_id)
            WHERE gmail_message_id IS NOT NULL
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_user
            ON messages(user_id)
        """)

        # Personal task manager: separate from email-detected tasks.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_tasks (
                id BIGSERIAL PRIMARY KEY,
                user_id BIGINT NOT NULL,
                title TEXT NOT NULL,
                description TEXT DEFAULT '',
                category TEXT NOT NULL DEFAULT 'Other',
                priority TEXT NOT NULL DEFAULT 'Normal',
                due_date DATE,
                status TEXT NOT NULL DEFAULT 'Pending',
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_user_tasks_owner_due
            ON user_tasks(user_id, due_date, status)
        """)

        # Notifications are generated idempotently for each task/deadline.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS task_notifications (
                id BIGSERIAL PRIMARY KEY,
                user_id BIGINT NOT NULL,
                task_id BIGINT NOT NULL REFERENCES user_tasks(id) ON DELETE CASCADE,
                notification_type TEXT NOT NULL,
                due_date DATE NOT NULL,
                message TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                is_read BOOLEAN NOT NULL DEFAULT FALSE,
                UNIQUE(task_id, notification_type, due_date)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_task_notifications_owner
            ON task_notifications(user_id, is_read, created_at DESC)
        """)

        conn.commit()

    finally:
        conn.close()


print("STARTUP: connecting to database...", flush=True)
try:
    setup_database()
    print("STARTUP: setup_database OK", flush=True)
    auth.init(connect_db)
    print("STARTUP: auth.init OK", flush=True)
    folders.init(connect_db)
    print("STARTUP: folders.init OK", flush=True)
except Exception as startup_error:
    import traceback
    print("STARTUP FAILED:", repr(startup_error), flush=True)
    traceback.print_exc()
    raise


# ============================================================
# 3. USER SESSION HELPERS
# ============================================================

def current_user_id(request):
    """
    Return the authenticated user ID.

    Gradio supplies its own Request wrapper. The underlying Starlette
    request contains the signed session cookie. auth.session_user_id()
    validates that session against the users table.
    """
    try:
        starlette_request = getattr(request, "request", request)
        return auth.session_user_id(starlette_request)
    except Exception:
        return None


def current_username(request):
    try:
        starlette_request = getattr(request, "request", request)
        username = starlette_request.session.get("username")
        return username or ""
    except Exception:
        return ""


# ============================================================
# 4. AI CLASSIFICATION MODEL
# ============================================================

training_messages = [
    "Complete mathematics homework",
    "Submit physics assignment",
    "Prepare for chemistry exam",
    "Download class notes",
    "Study for semester examination",
    "Register for AI hackathon",
    "Submit hackathon project",
    "Attend hackathon team meeting",
    "Prepare project presentation",
    "Join coding competition",
    "Attend technical workshop",
    "Pay electricity bill",
    "Buy groceries",
    "Attend family function",
    "Prepare monthly report",
    "Attend office meeting",
    "Complete company project",
]

training_labels = [
    "Study", "Study", "Study", "Study", "Study",
    "Hackathon", "Hackathon", "Hackathon", "Hackathon",
    "Events", "Events",
    "Home", "Home", "Home",
    "Work", "Work", "Work",
]

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", MultinomialNB()),
])

model.fit(training_messages, training_labels)


def classify_message(message):
    """Classify a message and return its predicted category and confidence."""
    clean_message = (message or "").strip()

    if not clean_message:
        return "Uncategorized", 0.0

    prediction = model.predict([clean_message])[0]
    probabilities = model.predict_proba([clean_message])[0]
    confidence = max(probabilities)

    return prediction, round(float(confidence) * 100, 2)


# ============================================================
# 5. PRIORITY, TASK AND DEADLINE DETECTION
# ============================================================

def detect_priority(message):
    text = (message or "").lower()

    if any(word in text for word in [
        "urgent", "asap", "immediately", "critical"
    ]):
        return "High"

    if any(word in text for word in [
        "tomorrow", "important", "soon", "upcoming"
    ]):
        return "Medium"

    if any(word in text for word in [
        "optional", "whenever", "later", "no hurry"
    ]):
        return "Low"

    return "Normal"


def detect_task(message):
    words = [
        "complete", "submit", "prepare", "attend",
        "register", "pay", "buy", "finish",
        "download", "meeting", "deadline",
    ]
    text = (message or "").lower()
    return "Yes" if any(word in text for word in words) else "No"


def detect_deadline(message):
    text = (message or "").lower()

    if "tomorrow" in text:
        return (
            datetime.now() + timedelta(days=1)
        ).strftime("%Y-%m-%d")

    if "today" in text:
        return datetime.now().strftime("%Y-%m-%d")

    return "Not specified"


# ============================================================
# 6. GROQ SUMMARIZATION
# ============================================================

def summarize_with_groq(message):
    """
    Generate a summary only when explicitly requested by the user.
    This function is not called during Gmail import or classification.
    """
    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "Groq API key is missing. Add GROQ_API_KEY "
            "in Render environment variables."
        )

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the optional summarization engine of MindSort AI. "
                    "Read the entire message carefully. Create a concise, "
                    "meaningful summary in simple language. Preserve names, "
                    "dates, deadlines, requirements and decisions. Identify "
                    "action items when present. Do not invent facts. Use clear "
                    "Markdown headings and bullet points."
                ),
            },
            {
                "role": "user",
                "content": "Summarize this message:\n\n" + message,
            },
        ],
        max_completion_tokens=800,
        reasoning_effort="low",
    )

    summary = response.choices[0].message.content

    if not summary or not summary.strip():
        raise RuntimeError("Groq returned an empty summary.")

    return summary.strip()


# ============================================================
# 6A. GROQ-POWERED EMAIL FOLDER CLASSIFICATION
# ============================================================

# Keep the existing rule-based/personalized classifier as a safe fallback.
# The wrapper below is installed into mindsort_folders so Gmail imports,
# manual organization and the Training Center's reclassification all use
# the same Groq + per-user learning decision.
_original_folder_classifier = folders.classify_folder


def _user_correction_match(subject, body, user_id):
    """Return a strongly matching folder from THIS user's corrections only."""
    if not user_id:
        return None

    try:
        conn = connect_db()
        try:
            examples = conn.execute(
                """
                SELECT example_text, target_folder
                FROM training_examples
                WHERE user_id = %s AND source = 'correction'
                ORDER BY id DESC
                LIMIT 300
                """,
                (user_id,),
            ).fetchall()
        finally:
            conn.close()
    except Exception as error:
        print("MINDSORT PERSONAL LEARNING LOOKUP ERROR:", repr(error), flush=True)
        return None

    current_text = f"{subject or ''} {body or ''}".lower()
    stop_words = {
        "the", "and", "for", "you", "your", "are", "with", "this",
        "that", "from", "have", "has", "will", "our", "about",
        "please", "dear", "hello", "regards", "there", "they",
    }
    current_words = {
        w for w in re.findall(r"[a-z0-9]{3,}", current_text)
        if w not in stop_words
    }
    if not current_words:
        return None

    best_folder = None
    best_score = 0.0
    allowed = set(folders.FOLDER_RULES) | {"Uncategorized"}

    for example in examples:
        target = example["target_folder"]
        if target not in allowed:
            continue
        example_words = {
            w for w in re.findall(
                r"[a-z0-9]{3,}", (example["example_text"] or "").lower()
            ) if w not in stop_words
        }
        if not example_words:
            continue
        overlap = current_words.intersection(example_words)
        if len(overlap) < 2:
            continue
        similarity = len(overlap) / max(1, len(example_words) ** 0.5)
        # Require a meaningful match so one shared generic word cannot
        # override Groq's semantic decision.
        if similarity >= 0.65 and similarity > best_score:
            best_score = similarity
            best_folder = target

    return best_folder


# Folder decisions computed in parallel during a Gmail import. They live in
# thread-local storage, so they are only visible to the import that made them.
_precomputed = threading.local()


def _folder_cache_key(subject, body):
    return ((subject or "").strip(), (body or "").strip()[:3000])


def classify_email_folder_with_groq(
    subject, body, user_id=None, examples=None, sender=""
):
    """Use Groq for semantic folder selection, then honor strong private corrections."""
    subject = (subject or "").strip()
    body = (body or "").strip()[:3000]
    sender = (sender or "").strip()

    # Fast path: this import already classified the email in parallel.
    precomputed = getattr(_precomputed, "map", None)
    if precomputed:
        cached_folder = precomputed.get(_folder_cache_key(subject, body))
        if cached_folder:
            return cached_folder

    # Personal corrections have priority over the general-purpose AI model.
    learned_folder = _user_correction_match(subject, body, user_id)
    if learned_folder:
        return learned_folder

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return _original_folder_classifier(
            subject, body, user_id=user_id, examples=examples, sender=sender
        )

    allowed_folders = list(folders.FOLDER_RULES.keys()) + ["Uncategorized"]
    allowed_text = ", ".join(allowed_folders)
    client = Groq(api_key=api_key)

    prompt = f"""Classify this email into exactly ONE MindSort folder.
Choose based on the email's actual purpose, not isolated keywords or URLs.
The SUBJECT is especially important. Treat a Google Classroom link as a
source/link, not as the category. For example, a subject such as 'Study
Materials - Unit 3' is Study even if the body only says to open Google
Classroom. A hackathon announcement is Hackathon, a job or internship
opportunity is Jobs & Career, an academic assignment or class resource is
Study, and a general webinar/conference invitation is Events.

Return ONLY valid JSON in this shape: {{"folder":"one exact folder name"}}
Allowed folders: {allowed_text}

Sender: {sender[:300]}
Subject: {subject[:500]}
Email body: {body[:2600]}
"""

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are MindSort AI's email folder classification engine. "
                        "Understand intent and context. Never summarize the email. "
                        "Never invent a folder. Return JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_completion_tokens=160,
            response_format={"type": "json_object"},
            reasoning_effort="low",
        )
        raw = response.choices[0].message.content or "{}"
        parsed = json.loads(raw)
        prediction = str(parsed.get("folder", "")).strip()
        if prediction in allowed_folders:
            return prediction
        raise ValueError("Groq returned a folder outside the allowed list.")

    except Exception as error:
        print("GROQ FOLDER CLASSIFICATION ERROR:", repr(error), flush=True)
        # Keep MindSort working if Groq times out, rate-limits, or returns
        # an invalid response.
        return _original_folder_classifier(
            subject, body, user_id=user_id, examples=examples, sender=sender
        )


# Patch the folder module's classifier once at startup. Its existing save,
# display and reclassification functions will now use Groq + private learning.
folders.classify_folder = classify_email_folder_with_groq


def organize_message(message, request: gr.Request):
    """
    Analyze and save a manually submitted message, then summarize it.
    This runs only after the user presses the Summarize button.
    """
    user_id = current_user_id(request)

    if not user_id:
        return LOGIN_AGAIN

    message = (message or "").strip()

    if not message:
        return "Please paste a message before clicking Summarize."

    if len(message) > MAX_MESSAGE_LENGTH:
        return (
            f"Your message is too long. Please keep it under "
            f"{MAX_MESSAGE_LENGTH} characters."
        )

    category_name, confidence = classify_message(message)
    folder_name = folders.classify_folder(
        "",
        message,
        user_id=user_id,
    )
    priority = detect_priority(message)
    task = detect_task(message)
    deadline = detect_deadline(message)

    # Save/update this user's manually submitted message without creating
    # a new duplicate every time the same message is summarized.
    conn = connect_db()

    try:
        existing = conn.execute(
            """
            SELECT id
            FROM messages
            WHERE user_id = %s
              AND message = %s
              AND gmail_message_id IS NULL
            ORDER BY id DESC
            LIMIT 1
            """,
            (user_id, message),
        ).fetchone()

        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if existing:
            conn.execute(
                """
                UPDATE messages
                SET category = %s,
                    is_task = %s,
                    deadline = %s,
                    priority = %s
                WHERE id = %s AND user_id = %s
                """,
                (
                    category_name,
                    task,
                    deadline,
                    priority,
                    existing["id"],
                    user_id,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO messages
                (user_id, message, category, is_task, deadline,
                 priority, completed, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, 0, %s)
                """,
                (
                    user_id,
                    message,
                    category_name,
                    task,
                    deadline,
                    priority,
                    created_at,
                ),
            )

        conn.commit()

    finally:
        conn.close()

    # Summarization is deliberately separate from the organization logic.
    try:
        summary = summarize_with_groq(message)
    except Exception as error:
        return (
            "## Message organized successfully\n\n"
            f"- **AI category:** {category_name} ({confidence}% confidence)\n"
            f"- **Suggested folder:** {folder_name}\n"
            f"- **Priority:** {priority}\n"
            f"- **Task detected:** {task}\n"
            f"- **Deadline:** {deadline}\n\n"
            "## Summarization unavailable\n\n"
            f"{escape(str(error)[:500])}\n\n"
            "Your message was still categorized and saved."
        )

    return (
        "## Summary\n\n"
        f"{summary}\n\n"
        "---\n"
        "## Message organization\n\n"
        f"- **AI category:** {category_name} ({confidence}% confidence)\n"
        f"- **Suggested folder:** {folder_name}\n"
        f"- **Priority:** {priority}\n"
        f"- **Task detected:** {task}\n"
        f"- **Deadline:** {deadline}\n"
    )


# ============================================================
# 7. TASKS, PERSONAL TASK MANAGER AND IN-APP REMINDERS
# ============================================================

TASK_CATEGORIES = ["Study", "Hackathon", "Work", "Home", "Other"]
TASK_PRIORITIES = ["High", "Medium", "Low", "Normal"]
TASK_STATUSES = ["Pending", "Completed", "Delayed"]


_notify_last_run = {}


def generate_task_notifications(user_id, force=False):
    """
    Create in-app reminders for active tasks.
    Reminders are generated when MindSort is opened/refreshed:
      - 3 days before the due date
      - On the due date
      - After the due date while unfinished
    A unique database key prevents duplicate notifications.
    """
    # Skip if this user's reminders were checked in the last 60 seconds.
    now_ts = time.time()
    if not force and now_ts - _notify_last_run.get(user_id, 0) < 60:
        return 0
    _notify_last_run[user_id] = now_ts

    today = local_today()
    conn = connect_db()
    created = 0
    try:
        tasks = conn.execute(
            """
            SELECT id, title, due_date, status
            FROM user_tasks
            WHERE user_id = %s
              AND status <> 'Completed'
              AND due_date IS NOT NULL
            """,
            (user_id,),
        ).fetchall()

        for task in tasks:
            due = task["due_date"]
            if isinstance(due, str):
                due = date.fromisoformat(due[:10])
            days_left = (due - today).days

            if days_left == 3:
                kind = "three_day"
                message = (
                    f"Reminder: “{task['title']}” is due in 3 days "
                    f"({due.strftime('%d %b %Y')})."
                )
            elif days_left == 0:
                kind = "due_today"
                message = (
                    f"Due today: “{task['title']}” is still marked "
                    "unfinished. Complete it or update its deadline."
                )
            elif days_left < 0:
                kind = "overdue"
                message = (
                    f"Overdue: “{task['title']}” was due "
                    f"{due.strftime('%d %b %Y')}. Update it or mark it completed."
                )
            else:
                continue

            result = conn.execute(
                """
                INSERT INTO task_notifications
                    (user_id, task_id, notification_type, due_date, message)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (task_id, notification_type, due_date) DO NOTHING
                """,
                (user_id, task["id"], kind, due, message),
            )
            created += max(result.rowcount, 0)

        conn.commit()
    finally:
        conn.close()
    return created


def add_personal_task(title, description, category_name, priority_name,
                      due_date_value, request: gr.Request):
    user_id = current_user_id(request)
    if not user_id:
        return LOGIN_AGAIN

    title = (title or "").strip()
    description = (description or "").strip()
    if not title:
        return "Please enter a task title."
    if len(title) > 180:
        return "Please keep the task title under 180 characters."
    if len(description) > 2000:
        return "Please keep the description under 2,000 characters."

    category_name = category_name if category_name in TASK_CATEGORIES else "Other"
    priority_name = priority_name if priority_name in TASK_PRIORITIES else "Normal"

    parsed_due = None
    if due_date_value:
        try:
            parsed_due = date.fromisoformat(str(due_date_value)[:10])
        except (TypeError, ValueError):
            return "Please choose a valid deadline."

    conn = connect_db()
    try:
        conn.execute(
            """
            INSERT INTO user_tasks
                (user_id, title, description, category, priority, due_date, status)
            VALUES (%s, %s, %s, %s, %s, %s, 'Pending')
            """,
            (user_id, title, description, category_name, priority_name, parsed_due),
        )
        conn.commit()
    finally:
        conn.close()

    generate_task_notifications(user_id, force=True)
    return f"Task added: **{escape(title)}**"


def render_personal_tasks(request: gr.Request):
    user_id = current_user_id(request)
    if not user_id:
        return LOGIN_AGAIN

    generate_task_notifications(user_id)
    df = read_df(
        """
        SELECT id, title, description, category, priority, due_date, status
        FROM user_tasks
        WHERE user_id = %s
        ORDER BY
            CASE WHEN status = 'Completed' THEN 1 ELSE 0 END,
            due_date NULLS LAST,
            id DESC
        """,
        (user_id,),
    )
    if df.empty:
        return "No personal tasks yet. Add your first task above."

    lines = ["## Your personal tasks"]
    today = local_today()
    for _, row in df.iterrows():
        due = row["due_date"]
        due_text = "No deadline"
        overdue = False
        if pd.notna(due):
            due_date = due.date() if hasattr(due, "date") else date.fromisoformat(str(due)[:10])
            due_text = due_date.strftime("%d %b %Y")
            overdue = due_date < today and row["status"] != "Completed"

        status_text = "Overdue" if overdue else str(row["status"])
        description = str(row["description"] or "").strip()
        lines.append(
            f"### #{int(row['id'])} — {escape(str(row['title']))}\n"
            f"- **Category:** {escape(str(row['category']))} · "
            f"**Priority:** {escape(str(row['priority']))}\n"
            f"- **Deadline:** {due_text} · **Status:** {status_text}\n"
            + (f"- {escape(description[:400])}\n" if description else "")
        )
    return "\n".join(lines)


def update_personal_task_status(task_id, status_value, request: gr.Request):
    user_id = current_user_id(request)
    if not user_id:
        return LOGIN_AGAIN
    if status_value not in TASK_STATUSES:
        return "Choose Pending, Completed or Delayed."
    try:
        task_id = int(task_id)
    except (TypeError, ValueError, OverflowError):
        return "Enter a valid task ID."

    conn = connect_db()
    try:
        cur = conn.execute(
            """
            UPDATE user_tasks
            SET status = %s, updated_at = CURRENT_TIMESTAMP
            WHERE id = %s AND user_id = %s
            """,
            (status_value, task_id, user_id),
        )
        changed = cur.rowcount
        conn.commit()
    finally:
        conn.close()

    if not changed:
        return "That task ID was not found in your account."
    generate_task_notifications(user_id, force=True)
    return f"Task #{task_id} status updated to **{status_value}**."


def update_personal_task_deadline(task_id, new_due_date, request: gr.Request):
    user_id = current_user_id(request)
    if not user_id:
        return LOGIN_AGAIN
    try:
        task_id = int(task_id)
        parsed_due = date.fromisoformat(str(new_due_date)[:10])
    except (TypeError, ValueError, OverflowError):
        return "Enter a valid task ID and choose a new deadline."

    conn = connect_db()
    try:
        cur = conn.execute(
            """
            UPDATE user_tasks
            SET due_date = %s, status = 'Pending',
                updated_at = CURRENT_TIMESTAMP
            WHERE id = %s AND user_id = %s AND status <> 'Completed'
            """,
            (parsed_due, task_id, user_id),
        )
        changed = cur.rowcount
        conn.commit()
    finally:
        conn.close()

    if not changed:
        return "Task not found, or it is already completed."
    generate_task_notifications(user_id, force=True)
    return f"Deadline for task #{task_id} updated to **{parsed_due.strftime('%d %b %Y')}**."


def render_notifications(request: gr.Request):
    user_id = current_user_id(request)
    if not user_id:
        return LOGIN_AGAIN

    generate_task_notifications(user_id)
    df = read_df(
        """
        SELECT id, message, created_at, is_read
        FROM task_notifications
        WHERE user_id = %s
        ORDER BY created_at DESC, id DESC
        LIMIT 40
        """,
        (user_id,),
    )
    if df.empty:
        return "You're all caught up. No task notifications yet."

    unread = int((df["is_read"] == False).sum())  # noqa: E712
    lines = [f"## Notifications ({unread} unread)"]
    for _, row in df.iterrows():
        prefix = "🔔" if not bool(row["is_read"]) else "✓"
        lines.append(f"- {prefix} {escape(str(row['message']))}")
    return "\n".join(lines)


def mark_notifications_read(request: gr.Request):
    user_id = current_user_id(request)
    if not user_id:
        return LOGIN_AGAIN
    conn = connect_db()
    try:
        conn.execute(
            "UPDATE task_notifications SET is_read = TRUE WHERE user_id = %s",
            (user_id,),
        )
        conn.commit()
    finally:
        conn.close()
    return "All notifications marked as read."


# Keep the email-derived task list available alongside personal tasks.
def get_reminders(request: gr.Request):
    user_id = current_user_id(request)
    if not user_id:
        return LOGIN_AGAIN

    df = read_df(
        """
        SELECT id, message, deadline, priority
        FROM messages
        WHERE user_id = %s
          AND is_task = 'Yes'
          AND completed = 0
        ORDER BY id DESC
        """,
        (user_id,),
    )
    if df.empty:
        return "No email-detected tasks found."
    return df.to_string(index=False)


def complete_task(task_id, request: gr.Request):
    user_id = current_user_id(request)
    if not user_id:
        return LOGIN_AGAIN
    if task_id is None:
        return "Please enter a task ID."
    try:
        task_id = int(task_id)
    except (TypeError, ValueError, OverflowError):
        return "Please enter a valid task ID."

    conn = connect_db()
    try:
        cur = conn.execute(
            """
            UPDATE messages
            SET completed = 1
            WHERE id = %s AND user_id = %s AND is_task = 'Yes'
            """,
            (task_id, user_id),
        )
        changed = cur.rowcount
        conn.commit()
    finally:
        conn.close()
    return "Email task marked as completed." if changed else "Task ID not found."


# ============================================================
# 8. SEARCH AND FILTERS
# ============================================================

def advanced_search(keyword, category_name, priority_name, request: gr.Request):
    user_id = current_user_id(request)
    if not user_id:
        return "<p>Please refresh the page and log in again.</p>"

    query = """
        SELECT id, message, category, is_task, deadline, priority,
               completed, gmail_account, gmail_message_id, created_at
        FROM messages
        WHERE user_id = %s
    """
    values = [user_id]

    if keyword and keyword.strip():
        query += " AND message ILIKE %s"
        values.append("%" + keyword.strip() + "%")
    if category_name and category_name != "All":
        query += " AND category = %s"
        values.append(category_name)
    if priority_name and priority_name != "All":
        query += " AND priority = %s"
        values.append(priority_name)

    query += " ORDER BY id DESC LIMIT 100"
    df = read_df(query, values)
    if df.empty:
        return "<div class='ms-empty'>No matching messages found.</div>"

    cards = []
    for _, row in df.iterrows():
        body = str(row["message"] or "")
        preview = escape(body[:650])
        if len(body) > 650:
            preview += "…"
        category_text = escape(str(row["category"] or "Uncategorized"))
        priority_text = escape(str(row["priority"] or "Normal"))
        deadline_text = escape(str(row["deadline"] or "Not specified"))
        task_text = escape(str(row["is_task"] or "No"))
        completed_text = "Completed" if int(row["completed"] or 0) else "Pending"

        gmail_id = row["gmail_message_id"]
        if pd.notna(gmail_id) and str(gmail_id).strip():
            safe_id = escape(str(gmail_id).strip(), quote=True)
            # Gmail's message hash uses the provider message ID.
            link_html = (
                f"<a class='ms-open-mail' href='https://mail.google.com/mail/u/0/#all/{safe_id}' "
                "target='_blank' rel='noopener noreferrer'>Open in Gmail ↗</a>"
            )
        else:
            link_html = "<span class='ms-muted'>Manual message · no Gmail link</span>"

        cards.append(
            "<article class='ms-result'>"
            f"<div class='ms-result-top'><span>#{int(row['id'])}</span>"
            f"<span>{category_text}</span><span>{priority_text} priority</span></div>"
            f"<div class='ms-result-body'>{preview}</div>"
            f"<div class='ms-result-meta'>Task: {task_text} · Deadline: {deadline_text} · {completed_text}</div>"
            f"<div class='ms-result-link'>{link_html}</div>"
            "</article>"
        )
    return "<div class='ms-results'>" + "".join(cards) + "</div>"


# ============================================================
# 9. DASHBOARD
# ============================================================

def dashboard(request: gr.Request):
    # Render the Premium Dark dashboard without changing any app data flow.
    user_id = current_user_id(request)

    if not user_id:
        return f"<div class='ms-dash-empty'>{escape(LOGIN_AGAIN)}</div>"

    generate_task_notifications(user_id)
    df = read_df(
        "SELECT is_task, category, priority FROM messages WHERE user_id = %s",
        (user_id,),
    )
    personal = read_df(
        "SELECT id, status FROM user_tasks WHERE user_id = %s",
        (user_id,),
    )
    notification_df = read_df(
        "SELECT id, is_read FROM task_notifications WHERE user_id = %s",
        (user_id,),
    )

    total = len(df)
    email_tasks = df[df["is_task"] == "Yes"] if not df.empty else pd.DataFrame()
    personal_total = len(personal)
    personal_completed = int((personal["status"] == "Completed").sum()) if not personal.empty else 0
    personal_pending = personal_total - personal_completed
    unread = int((notification_df["is_read"] == False).sum()) if not notification_df.empty else 0  # noqa: E712

    category_counts = (
        df["category"].fillna("Uncategorized").value_counts().to_dict()
        if not df.empty else {}
    )
    priority_counts = (
        df["priority"].fillna("Normal").value_counts().to_dict()
        if not df.empty else {}
    )

    category_colors = {
        "Study": "study", "Hackathon": "hackathon", "Events": "events",
        "Work": "work", "Home": "home", "Uncategorized": "uncategorized",
    }
    max_category = max(category_counts.values(), default=1)
    category_rows = "".join(
        "<div class='ms-dash-bar-row'>"
        f"<div class='ms-dash-bar-label'><span>{escape(str(name))}</span><b>{int(count)}</b></div>"
        f"<div class='ms-dash-track'><span class='ms-dash-fill {category_colors.get(str(name), 'other')} ' style='width:{(int(count) / max_category) * 100:.1f}%'></span></div>"
        "</div>"
        for name, count in sorted(category_counts.items(), key=lambda item: (-item[1], str(item[0])))
    ) or "<div class='ms-dash-empty'>Your category insights will appear here after messages are organized.</div>"

    priority_order = [("High", "high"), ("Medium", "medium"), ("Low", "low"), ("Normal", "normal")]
    priority_rows = "".join(
        "<div class='ms-dash-priority-row'>"
        f"<span class='ms-priority-dot {css_class}'></span>"
        f"<span>{label}</span><b>{int(priority_counts.get(label, 0))}</b></div>"
        for label, css_class in priority_order
    )
    if not priority_counts:
        priority_rows = "<div class='ms-dash-empty'>No priority data yet.</div>"

    completion_pct = round((personal_completed / personal_total) * 100) if personal_total else 0
    task_status = "Tasks are all clear" if personal_pending == 0 and personal_total else (
        f"{personal_pending} task{'s' if personal_pending != 1 else ''} need your attention"
        if personal_pending else "Add a personal task to start tracking progress"
    )

    return f'''<section class="ms-dashboard">
      <div class="ms-dash-heading">
        <div>
          <div class="ms-dash-eyebrow">YOUR PERSONAL COMMAND CENTER</div>
          <h2>Dashboard <span class="ms-dash-live"><i></i> LIVE OVERVIEW</span></h2>
          <p>A clear view of your messages, priorities and next steps.</p>
        </div>
        <div class="ms-dash-date">MIND SORT <span>AI WORKSPACE</span></div>
      </div>

      <div class="ms-dash-hero">
        <div class="ms-dash-hero-copy">
          <div class="ms-dash-eyebrow">INTELLIGENCE AT A GLANCE</div>
          <h3>Your day, <span>in focus.</span></h3>
          <p>MindSort keeps the important things visible, so you can spend less time sorting and more time doing.</p>
          <div class="ms-dash-hero-foot"><span class="ms-dash-pulse"></span> Your workspace is up to date</div>
        </div>
        <div class="ms-dash-hero-visual" aria-hidden="true">
          <div class="ms-dash-orbit orbit-one"></div><div class="ms-dash-orbit orbit-two"></div>
          <div class="ms-dash-core"><span>MS</span></div>
          <div class="ms-dash-orbit-dot"></div>
        </div>
        <div class="ms-dash-hero-stat"><span>MESSAGES ORGANIZED</span><strong>{total:,}</strong><small>Across your workspace</small></div>
      </div>

      <div class="ms-dash-metrics">
        <article class="ms-dash-metric"><div class="ms-dash-metric-top"><span>EMAIL TASKS</span><span class="ms-dash-icon">↗</span></div><strong>{len(email_tasks):,}</strong><small>Detected from your messages</small></article>
        <article class="ms-dash-metric"><div class="ms-dash-metric-top"><span>PERSONAL TASKS</span><span class="ms-dash-icon">◈</span></div><strong>{personal_total:,}</strong><small>{escape(task_status)}</small></article>
        <article class="ms-dash-metric"><div class="ms-dash-metric-top"><span>COMPLETED</span><span class="ms-dash-icon">✓</span></div><strong>{personal_completed:,}</strong><small>{completion_pct}% of personal tasks</small></article>
        <article class="ms-dash-metric"><div class="ms-dash-metric-top"><span>UNREAD ALERTS</span><span class="ms-dash-icon">⌁</span></div><strong>{unread:,}</strong><small>In-app notifications</small></article>
      </div>

      <div class="ms-dash-panels">
        <article class="ms-dash-panel ms-dash-categories">
          <div class="ms-dash-panel-head"><div><span class="ms-dash-eyebrow">INBOX BREAKDOWN</span><h3>Where your messages go</h3></div><span class="ms-dash-panel-mark">01</span></div>
          {category_rows}
        </article>
        <article class="ms-dash-panel ms-dash-priorities">
          <div class="ms-dash-panel-head"><div><span class="ms-dash-eyebrow">ATTENTION MAP</span><h3>Priority overview</h3></div><span class="ms-dash-panel-mark">02</span></div>
          <div class="ms-dash-priority-total"><strong>{sum(int(v) for v in priority_counts.values()):,}</strong><span>messages with priority levels</span></div>
          {priority_rows}
        </article>
      </div>

      <div class="ms-dash-bottom">
        <div><span class="ms-dash-eyebrow">YOUR PROGRESS</span><h3>Small steps. Clear progress.</h3><p>{escape(task_status)}.</p></div>
        <div class="ms-dash-progress"><div class="ms-dash-progress-track"><span style="width:{completion_pct}%"></span></div><strong>{completion_pct}%</strong></div>
      </div>
      <div class="ms-dash-footnote">Updated when you refresh the dashboard <span>•</span> Your data remains private to your account</div>
    </section>'''

# ============================================================
# 10. GMAIL OAUTH AND READ-ONLY INBOX IMPORT
# ============================================================

def make_google_flow(state=None):
    client_id = os.environ.get("GOOGLE_CLIENT_ID")
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET")

    if not client_id or not client_secret:
        raise RuntimeError(
            "Google OAuth is not configured. Add GOOGLE_CLIENT_ID "
            "and GOOGLE_CLIENT_SECRET in Render environment variables."
        )

    client_config = {
        "web": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [GOOGLE_REDIRECT_URI],
        }
    }

    flow = Flow.from_client_config(
        client_config,
        scopes=GMAIL_SCOPES,
        state=state,
    )
    flow.redirect_uri = GOOGLE_REDIRECT_URI

    return flow


def start_gmail_connection(account_slot, request: gr.Request):
    user_id = current_user_id(request)

    if not user_id:
        return LOGIN_AGAIN

    if account_slot not in GMAIL_SLOTS:
        return "Please choose Gmail account 1 or Gmail account 2."

    try:
        flow = make_google_flow()

        authorization_url, state = flow.authorization_url(
            access_type="offline",
            include_granted_scopes="true",
            prompt="consent",
        )

        # Remove expired pending OAuth attempts.
        expired = [
            key
            for key, value in pending_oauth.items()
            if time.time() - value["created_at"] > 600
        ]
        for key in expired:
            pending_oauth.pop(key, None)

        # Keep the same Flow object so its PKCE code verifier is retained.
        pending_oauth[state] = {
            "user_id": user_id,
            "account_slot": account_slot,
            "created_at": time.time(),
            "flow": flow,
        }

        return (
            f"### Connect {escape(account_slot)}\n\n"
            f"[Continue to Google to authorize MindSort AI]"
            f"({authorization_url})\n\n"
            "Google will ask you to sign in and approve read-only Gmail "
            "access. Return here after approval."
        )

    except Exception as error:
        print("GMAIL OAUTH START ERROR:", repr(error), flush=True)
        return (
            "Could not start Google authorization: "
            f"{escape(str(error)[:400])}"
        )


def gmail_oauth_callback(request: Request):
    state = request.query_params.get("state")
    code = request.query_params.get("code")
    error = request.query_params.get("error")

    if error:
        return HTMLResponse(
            "<h2>Gmail connection was not approved.</h2>"
            "<p>Return to MindSort AI and try again if you want to connect.</p>",
            status_code=400,
        )

    pending = pending_oauth.pop(state, None) if state else None

    if (
        not pending
        or time.time() - pending["created_at"] > 600
        or not code
    ):
        return HTMLResponse(
            "<h2>This authorization link has expired.</h2>"
            "<p>Return to MindSort AI and start the connection again.</p>",
            status_code=400,
        )

    if auth.session_user_id(request) != pending["user_id"]:
        return HTMLResponse(
            "<h2>Please log in to MindSort AI first.</h2>"
            "<p>Log in with the account that started this connection, "
            "then try again.</p>",
            status_code=403,
        )

    try:
        # Reuse the stored Flow instance: it contains the original PKCE verifier.
        flow = pending["flow"]
        flow.fetch_token(code=code)
        credentials = flow.credentials

        service = build(
            "gmail",
            "v1",
            credentials=credentials,
            cache_discovery=False,
        )

        profile = service.users().getProfile(userId="me").execute()
        gmail_address = profile.get(
            "emailAddress",
            "Connected Google account",
        )

        gmail_connections[
            (pending["user_id"], pending["account_slot"])
        ] = {
            "credentials": credentials,
            "email": gmail_address,
        }

        safe_slot = escape(pending["account_slot"])
        safe_email = escape(gmail_address)

        return HTMLResponse(
            "<html><body style='font-family:Arial;padding:32px'>"
            "<h2>Gmail connected successfully!</h2>"
            f"<p>{safe_slot} is connected as "
            f"<b>{safe_email}</b>.</p>"
            "<p><a href='/app/'>Return to MindSort AI</a></p>"
            "</body></html>"
        )

    except Exception as err:
        print("GMAIL OAUTH CALLBACK ERROR:", repr(err), flush=True)
        return HTMLResponse(
            "<h2>Could not complete Gmail connection.</h2>"
            "<p>Check the Render logs for the error, then reconnect.</p>",
            status_code=400,
        )


def gmail_connection_status(request: gr.Request):
    user_id = current_user_id(request)

    if not user_id:
        return LOGIN_AGAIN

    lines = ["## Gmail connections"]

    for slot in GMAIL_SLOTS:
        connection = gmail_connections.get((user_id, slot))

        if connection:
            lines.append(
                f"- **{slot}:** Connected ({connection['email']})"
            )
        else:
            lines.append(f"- **{slot}:** Not connected")

    lines.append(
        "\nConnections are held in memory for this running server. "
        "If Render restarts or redeploys, connect Gmail again."
    )

    return "\n".join(lines)


def decode_gmail_body(payload):
    """Extract plain-text email content. Attachments are not downloaded."""
    chunks = []

    def walk(part):
        mime_type = part.get("mimeType", "")
        body = part.get("body", {})
        data = body.get("data")

        if mime_type == "text/plain" and data:
            try:
                decoded = base64.urlsafe_b64decode(
                    data + "=="
                ).decode("utf-8", errors="replace")
                chunks.append(decoded)
            except Exception:
                pass

        for child in part.get("parts", []):
            walk(child)

    walk(payload or {})
    return "\n".join(chunks).strip()


def fetch_and_organize_gmail(
    account_slot,
    max_emails,
    request: gr.Request,
):
    """
    Import and categorize recent inbox emails.
    IMPORTANT: This function never calls Groq or summarizes messages.
    """
    user_id = current_user_id(request)

    if not user_id:
        return LOGIN_AGAIN

    if account_slot not in GMAIL_SLOTS:
        return "Please choose a valid Gmail account slot."

    connection = gmail_connections.get((user_id, account_slot))

    if not connection:
        return (
            f"**{account_slot} is not connected yet.** "
            "Use the Connect button first."
        )

    conn = None

    try:
        max_emails = int(max_emails or 10)
        max_emails = max(1, min(max_emails, 100))

        service = build(
            "gmail",
            "v1",
            credentials=connection["credentials"],
            cache_discovery=False,
        )

        message_refs = []
        page_token = None

        while len(message_refs) < max_emails:
            response = service.users().messages().list(
                userId="me",
                labelIds=["INBOX"],
                maxResults=min(
                    100,
                    max_emails - len(message_refs),
                ),
                pageToken=page_token,
            ).execute()

            message_refs.extend(response.get("messages", []))
            page_token = response.get("nextPageToken")

            if not page_token:
                break

        message_refs = message_refs[:max_emails]

        if not message_refs:
            return f"No inbox messages found in {account_slot}."

        imported = 0
        skipped = 0
        results = []

        conn = connect_db()
        cursor = conn.cursor()
        email = connection["email"]

        # Step 1: find which messages are new.
        new_ids = []
        for ref in message_refs:
            if folders.has_card(cursor, user_id, email, ref["id"]):
                skipped += 1
            else:
                new_ids.append(ref["id"])

        # Step 2: download the new messages in parallel (one Gmail client per thread).
        credentials = connection["credentials"]
        thread_data = threading.local()

        def _download(message_id):
            try:
                svc = getattr(thread_data, "service", None)
                if svc is None:
                    svc = build(
                        "gmail", "v1",
                        credentials=credentials,
                        cache_discovery=False,
                    )
                    thread_data.service = svc
                return svc.users().messages().get(
                    userId="me", id=message_id, format="full",
                ).execute()
            except Exception as dl_error:
                print("GMAIL DOWNLOAD ERROR:", repr(dl_error), flush=True)
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            downloaded = list(pool.map(_download, new_ids))

        entries = []
        for item in downloaded:
            if not item:
                continue

            headers = {
                h.get("name", "").lower(): h.get("value", "")
                for h in item.get("payload", {}).get("headers", [])
            }
            subject = headers.get("subject", "(No subject)")
            sender = headers.get("from", "Unknown sender")
            body = decode_gmail_body(item.get("payload", {}))
            snippet = item.get("snippet", "")
            text = body or snippet

            content = (
                f"Subject: {subject}\n"
                f"From: {sender}\n\n"
                f"{text}"
            )[:MAX_MESSAGE_LENGTH]

            internal_ms = int(item.get("internalDate", 0) or 0)
            received = (
                datetime.fromtimestamp(internal_ms / 1000)
                if internal_ms
                else datetime.now()
            )

            entries.append({
                "id": item["id"], "subject": subject, "sender": sender,
                "text": text, "content": content, "received": received,
            })

        # Step 3: choose folders with Groq in parallel.
        def _pick_folder(entry):
            try:
                return classify_email_folder_with_groq(
                    entry["subject"], entry["text"],
                    user_id=user_id, sender=entry["sender"],
                )
            except Exception as cls_error:
                print("PARALLEL CLASSIFY ERROR:", repr(cls_error), flush=True)
                return None

        with ThreadPoolExecutor(max_workers=6) as pool:
            picked = list(pool.map(_pick_folder, entries))

        _precomputed.map = {
            _folder_cache_key(e["subject"], e["text"]): f
            for e, f in zip(entries, picked) if f
        }

        # Step 4: save everything (the folder choices are now instant lookups).
        try:
            for entry in entries:
                folders.save_folder_card(
                    cursor,
                    user_id,
                    email,
                    entry["id"],
                    entry["subject"],
                    entry["sender"],
                    entry["text"],
                    entry["received"],
                )

                category_name, confidence = classify_message(entry["content"])
                priority = detect_priority(entry["content"])
                task = detect_task(entry["content"])
                deadline = detect_deadline(entry["content"])

                cursor.execute(
                    """
                    INSERT INTO messages
                    (user_id, message, category, is_task, deadline, priority,
                     completed, created_at, gmail_account, gmail_message_id)
                    VALUES (%s, %s, %s, %s, %s, %s, 0, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                    """,
                    (
                        user_id,
                        entry["content"],
                        category_name,
                        task,
                        deadline,
                        priority,
                        entry["received"].strftime("%Y-%m-%d %H:%M:%S"),
                        email,
                        entry["id"],
                    ),
                )

                if cursor.rowcount:
                    imported += 1
                    results.append(
                        f"- **{escape(entry['subject'][:100])}** — "
                        f"{category_name}, {priority} priority, "
                        f"Task: {task} "
                        f"(AI confidence {confidence}%)"
                    )
                else:
                    skipped += 1
        finally:
            _precomputed.map = None

        conn.commit()

        summary = [
            f"## Gmail organization complete: {escape(account_slot)}",
            f"- Account: **{escape(email)}**",
            f"- New messages organized: **{imported}**",
            f"- Already imported: **{skipped}**",
            "- Gmail mailbox changes: **None (read-only access)**",
            "- Summarization: **Not run. You choose what to summarize.**",
            "\n### Results",
        ]

        return "\n".join(summary + results)

    except Exception as error:
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass

        print("GMAIL FETCH ERROR:", repr(error), flush=True)

        return (
            "Gmail could not be read. Check the connection and try again. "
            f"Technical detail: {escape(str(error)[:300])}"
        )

    finally:
        if conn is not None:
            conn.close()


# ============================================================
# 11. APPLICATION TESTS
# ============================================================

def run_tests():
    tests = []

    try:
        category_name, confidence = classify_message(
            "Complete mathematics homework"
        )
        tests.append((
            "AI classification",
            category_name == "Study",
        ))

        tests.append((
            "Priority detection",
            detect_priority("Urgent assignment") == "High",
        ))

        tests.append((
            "Task detection",
            detect_task("Submit assignment") == "Yes",
        ))

        tests.append((
            "Deadline detection",
            detect_deadline("Complete this tomorrow") != "Not specified",
        ))

        stored = auth.hash_password("a-long-test-password")
        tests.append((
            "Password hashing",
            auth.check_password("a-long-test-password", stored)
            and not auth.check_password("wrong", stored),
        ))

        tests.append((
            "Folder classification",
            _original_folder_classifier(
                "National Hackathon",
                "Register for the hackathon",
            ) == "Hackathon",
        ))

        conn = connect_db()

        try:
            conn.execute("SELECT * FROM messages LIMIT 1").fetchall()
            conn.execute("SELECT * FROM users LIMIT 1").fetchall()
            conn.execute("SELECT * FROM folder_cards LIMIT 1").fetchall()
            conn.execute("SELECT * FROM training_examples LIMIT 1").fetchall()
        finally:
            conn.close()

        tests.append(("Database connection (PostgreSQL)", True))

    except Exception as error:
        tests.append((f"Testing error: {error}", False))

    return "\n".join(
        f"{'PASS' if result else 'FAIL'} - {name}"
        for name, result in tests
    )


# ============================================================
# 12. CSV EXPORT (CURRENT USER'S DATA ONLY)
# ============================================================

def export_messages(request: gr.Request):
    user_id = current_user_id(request)

    if not user_id:
        return None

    df = read_df(
        """
        SELECT id, message, category, is_task, deadline, priority,
               completed, created_at, gmail_account
        FROM messages
        WHERE user_id = %s
        ORDER BY id DESC
        """,
        (user_id,),
    )

    if df.empty:
        return None

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".csv",
        prefix="MindSort_AI_Export_",
        delete=False,
        encoding="utf-8-sig",
        newline="",
    ) as file:
        df.to_csv(file.name, index=False)
        return file.name


# ============================================================
# 13. DEPLOYMENT INFORMATION
# ============================================================

def deployment_information():
    return """## Deployment checklist

- Every person signs up with their own username and password.
- Accounts, messages and folders are stored in Neon PostgreSQL (`DATABASE_URL`).
- Messages, folders and training examples are private to each user.
- Gmail uses official Google OAuth with read-only permission.
- Gmail import categorizes messages. It does not summarize them.
- Groq classifies email folders during organization; summaries are generated only when a user clicks Summarize.
- Gmail connections are kept in server memory. Reconnect Gmail after a Render restart or redeploy.
- Set `MINDSORT_SECRET_KEY` so login sessions survive restarts.
- Set `MINDSORT_INVITE_CODE` if you want to restrict account creation.
- Set `GROQ_API_KEY` to enable semantic folder classification and optional summarization.
- While Google's consent screen is in Testing mode, add each person's Gmail address as a test user in Google Cloud.

Gmail import processes up to 100 recent inbox messages per run. It does not send, delete, archive, or modify Gmail messages. Attachments are not downloaded. Personal task reminders are shown inside MindSort when the app is opened or refreshed; no reminder is sent while the app is closed. WhatsApp is not connected.
"""


# ============================================================
# 14. FOLDERS TAB HANDLERS
# ============================================================

def folders_refresh(account, request: gr.Request):
    user_id = current_user_id(request)

    if not user_id:
        return (
            gr.update(choices=[], value=None),
            gr.update(choices=[], value=None),
            folders.message_html(LOGIN_AGAIN),
        )

    accounts = folders.list_accounts(user_id)

    if account not in accounts:
        account = accounts[0] if accounts else None

    choices = folders.folder_choices(user_id, account)

    page = (
        ""
        if choices
        else folders.message_html(
            "No folders yet. Go to Connections, organize your inbox, "
            "then press Refresh folders."
        )
    )

    return (
        gr.update(choices=accounts, value=account),
        gr.update(choices=choices, value=None),
        page,
    )


def folders_change_account(account, request: gr.Request):
    user_id = current_user_id(request)

    if not user_id:
        return (
            gr.update(choices=[], value=None),
            folders.message_html(LOGIN_AGAIN),
        )

    return (
        gr.update(
            choices=folders.folder_choices(user_id, account),
            value=None,
        ),
        folders.message_html("Choose a folder to see its emails."),
    )


def folders_show(
    account,
    folder_label,
    keyword,
    sort_by,
    request: gr.Request,
):
    return folders.render_folder(
        current_user_id(request),
        account,
        folder_label,
        keyword,
        sort_by,
    )


def who_am_i(request: gr.Request):
    name = escape(current_username(request))

    if not name:
        return "Please refresh the page and log in again."

    return f"Signed in as **{name}** &nbsp;|&nbsp; [Log out](/logout)"


# ============================================================
# 15. PERSONAL TRAINING CENTER HANDLERS
# ============================================================

def training_refresh(request: gr.Request):
    user_id = current_user_id(request)

    if not user_id:
        return (
            gr.update(choices=[], value=None),
            LOGIN_AGAIN,
            LOGIN_AGAIN,
        )

    choices = folders.training_card_choices(user_id)
    selected = choices[0][1] if choices else None

    details = (
        folders.get_training_card(user_id, selected)
        if selected
        else "No imported emails found yet. Fetch your Gmail inbox first."
    )

    summary = folders.training_summary(user_id)

    return (
        gr.update(choices=choices, value=selected),
        details,
        summary,
    )


def training_select_card(card_id, request: gr.Request):
    user_id = current_user_id(request)

    if not user_id:
        return LOGIN_AGAIN

    return folders.get_training_card(user_id, card_id)


def training_save_correction(
    card_id,
    target_folder,
    request: gr.Request,
):
    user_id = current_user_id(request)

    if not user_id:
        return LOGIN_AGAIN

    return folders.correct_card(
        user_id,
        card_id,
        target_folder,
    )


def training_reclassify(request: gr.Request):
    user_id = current_user_id(request)

    if not user_id:
        return LOGIN_AGAIN

    return folders.reclassify_user_cards(user_id)


def training_update_summary(request: gr.Request):
    user_id = current_user_id(request)

    if not user_id:
        return LOGIN_AGAIN

    return folders.training_summary(user_id)


# ============================================================
# 16. GRADIO USER INTERFACE
# ============================================================

VISUAL_PRESETS = {
    "violet": {"bg": "#070510", "panel": "#110c20", "accent": "#9b6bff", "accent2": "#42d9ff", "glow": "rgba(145, 82, 255, .30)"},
    "ocean": {"bg": "#06111c", "panel": "#0b1a2a", "accent": "#38bdf8", "accent2": "#818cf8", "glow": "rgba(56, 189, 248, .28)"},
    "emerald": {"bg": "#06140f", "panel": "#0b2119", "accent": "#34d399", "accent2": "#22d3ee", "glow": "rgba(52, 211, 153, .25)"},
    "sunset": {"bg": "#160b14", "panel": "#24101f", "accent": "#fb7185", "accent2": "#fbbf24", "glow": "rgba(251, 113, 133, .25)"},
}
ACTIVE_VISUAL = VISUAL_PRESETS.get(VISUAL_THEME, VISUAL_PRESETS["violet"])

CUSTOM_CSS = """
:root {
    color-scheme: dark !important;
    --ms-bg: __BG__;
    --ms-panel: __PANEL__;
    --ms-accent: __ACCENT__;
    --ms-accent-2: __ACCENT2__;
    --ms-glow: __GLOW__;
    --ms-text: #f5f0ff;
    --ms-muted: #b8a9d0;
    --ms-border: rgba(180, 145, 255, .25);
}
html, body {
    background: var(--ms-bg) !important;
    color: var(--ms-text) !important;
}
body {
    background-image:
      radial-gradient(ellipse at 50% -10%, var(--ms-glow), transparent 55%),
      linear-gradient(145deg, #090713, var(--ms-bg) 65%, #080611) !important;
}
.gradio-container {
    background: transparent !important;
    color: var(--ms-text) !important;
    max-width: 1500px !important;
}
.gradio-container main { background: transparent !important; }
.gradio-container .contain,
.gradio-container .tabs,
.gradio-container .tabitem,
.gradio-container .form,
.gradio-container .wrap,
.gradio-container .block,
.gradio-container .panel,
.gradio-container .gr-box,
.gradio-container .gr-panel {
    background-color: transparent !important;
    color: var(--ms-text) !important;
    border-color: var(--ms-border) !important;
}
.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container [role="listbox"],
.gradio-container .input-container {
    background: var(--ms-panel) !important;
    color: var(--ms-text) !important;
    border: 1px solid var(--ms-border) !important;
}
.gradio-container input::placeholder,
.gradio-container textarea::placeholder { color: #9c8bb7 !important; }
.gradio-container button:not([role="tab"]) {
    background: linear-gradient(135deg, var(--ms-accent), #5b35b6) !important;
    color: #fff !important;
    border: 1px solid var(--ms-accent) !important;
    box-shadow: 0 5px 20px var(--ms-glow) !important;
}
.gradio-container button[role="tab"] {
    background: rgba(17, 12, 32, .78) !important;
    color: #d4c6ef !important;
    border: 1px solid transparent !important;
    box-shadow: none !important;
}
.gradio-container button[role="tab"][aria-selected="true"] {
    color: #fff !important;
    border-color: var(--ms-accent) !important;
    background: rgba(80, 48, 130, .42) !important;
}
.gradio-container label,
.gradio-container p,
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container span,
.gradio-container .prose { color: var(--ms-text); }
.gradio-container table { color: var(--ms-text) !important; }
.gradio-container th, .gradio-container td {
    background: rgba(17, 12, 32, .82) !important;
    border-color: var(--ms-border) !important;
    color: var(--ms-text) !important;
}
/* ============================================================
   MINDSORT PREMIUM DARK — APP-WIDE SIDE NAVIGATION
   Keep every existing Gradio tab and callback intact; only
   change the tab layout into a persistent vertical workspace rail.
   ============================================================ */
.gradio-container .tabs {
    display: grid !important;
    grid-template-columns: 238px minmax(0, 1fr) !important;
    align-items: start !important;
    gap: 22px !important;
    width: 100% !important;
}
.gradio-container .tabs > .tab-nav {
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
    justify-content: flex-start !important;
    gap: 7px !important;
    width: 100% !important;
    min-width: 0 !important;
    padding: 16px 12px !important;
    position: sticky !important;
    top: 16px !important;
    border: 1px solid rgba(180,145,255,.20) !important;
    border-radius: 21px !important;
    background: linear-gradient(165deg, rgba(23,16,40,.97), rgba(10,8,19,.96)) !important;
    box-shadow: 0 18px 50px rgba(0,0,0,.24), inset 0 1px rgba(255,255,255,.035) !important;
    overflow: hidden !important;
}
.gradio-container .tabs > .tab-nav::before {
    content: "WORKSPACE";
    display: block;
    padding: 3px 12px 12px !important;
    color: #9582b8 !important;
    font: 800 10px/1.4 system-ui, sans-serif !important;
    letter-spacing: .19em !important;
}
.gradio-container .tabs > .tab-nav button[role="tab"] {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    width: 100% !important;
    min-height: 46px !important;
    margin: 0 !important;
    padding: 11px 13px !important;
    border: 1px solid transparent !important;
    border-radius: 13px !important;
    background: transparent !important;
    color: #bdb0d2 !important;
    text-align: left !important;
    white-space: normal !important;
    font-size: 13px !important;
    font-weight: 650 !important;
    transition: background .2s ease, border-color .2s ease, transform .2s ease, color .2s ease !important;
    box-shadow: none !important;
}
.gradio-container .tabs > .tab-nav button[role="tab"]:hover {
    background: rgba(148,103,231,.13) !important;
    border-color: rgba(180,145,255,.16) !important;
    color: #fff !important;
    transform: translateX(3px) !important;
}
.gradio-container .tabs > .tab-nav button[role="tab"][aria-selected="true"] {
    color: #fff !important;
    border-color: rgba(174,133,255,.42) !important;
    background: linear-gradient(105deg, rgba(130,82,214,.34), rgba(83,53,137,.17)) !important;
    box-shadow: inset 3px 0 0 var(--ms-accent), 0 8px 24px rgba(92,54,158,.16) !important;
}
.gradio-container .tabs > .tabitem {
    min-width: 0 !important;
    width: 100% !important;
    padding: 4px 2px !important;
    border: 0 !important;
    background: transparent !important;
}
@media (max-width: 900px) {
    .gradio-container .tabs { grid-template-columns: 190px minmax(0,1fr) !important; gap: 14px !important; }
    .gradio-container .tabs > .tab-nav { padding: 12px 9px !important; }
    .gradio-container .tabs > .tab-nav button[role="tab"] { padding: 10px !important; font-size: 12px !important; }
}
@media (max-width: 680px) {
    .gradio-container .tabs { display: flex !important; flex-direction: column !important; gap: 13px !important; }
    .gradio-container .tabs > .tab-nav {
        position: relative !important; top: auto !important; flex-direction: row !important;
        align-items: center !important; overflow-x: auto !important; overflow-y: hidden !important;
        width: 100% !important; padding: 9px !important; gap: 7px !important;
        scrollbar-width: thin !important;
    }
    .gradio-container .tabs > .tab-nav::before { display: none !important; }
    .gradio-container .tabs > .tab-nav button[role="tab"] {
        flex: 0 0 auto !important; width: auto !important; min-height: 40px !important;
        white-space: nowrap !important; padding: 9px 12px !important;
    }
    .gradio-container .tabs > .tab-nav button[role="tab"]:hover { transform: translateY(-1px) !important; }
}

/* Integrated hero: the globe is part of the dashboard header, not a detached page overlay. */
.ms-hero {
    position: relative; isolation: isolate; overflow: hidden;
    min-height: 300px; margin: 4px 0 22px; padding: 34px 36px;
    display: flex; align-items: center; border-radius: 26px;
    background: radial-gradient(ellipse at 78% 50%, var(--ms-glow), transparent 42%),
                linear-gradient(115deg, rgba(20,13,38,.72), rgba(8,7,19,.18) 72%);
    border: 1px solid rgba(180,145,255,.16);
}
.ms-hero-copy { position: relative; z-index: 3; max-width: 58%; }
.ms-hero h1 { margin: 0 0 12px; font-size: clamp(30px,4vw,48px); line-height: 1.08; letter-spacing: -.04em; color: #fff; }
.ms-hero p { margin: 0; max-width: 590px; color: #c8bddf; font-size: 15px; line-height: 1.7; }
.ms-hero-kicker { color: var(--ms-accent-2); font: 700 11px/1.4 system-ui,sans-serif; letter-spacing: .2em; text-transform: uppercase; margin-bottom: 12px; }
.ms-orb-wrap {
    position: absolute; width: 300px; height: 300px; right: 7%; top: 50%;
    transform: translateY(-50%); perspective: 900px;
    filter: drop-shadow(0 0 55px var(--ms-glow)); opacity: .98; z-index: 2;
}
.ms-hero::before {
    content: ""; position: absolute; inset: 0; z-index: 1; pointer-events: none;
    background-image: radial-gradient(rgba(210,190,255,.34) .8px, transparent .8px);
    background-size: 34px 34px; opacity: .12;
    mask-image: linear-gradient(90deg, transparent, #000 70%);
}
.ms-orb {
    position: absolute; inset: 42px; border-radius: 50%;
    background:
      radial-gradient(circle at 32% 27%, rgba(255,255,255,.95) 0 1%, transparent 8%),
      radial-gradient(circle at 35% 30%, var(--ms-accent-2), transparent 25%),
      radial-gradient(circle at 68% 72%, var(--ms-accent), transparent 42%),
      radial-gradient(circle at 50% 50%, #20113e 0%, #100a20 58%, #05040c 100%);
    box-shadow: inset -18px -22px 45px rgba(0,0,0,.72), inset 10px 8px 30px rgba(255,255,255,.14), 0 0 45px var(--ms-glow);
    animation: ms-pulse 7s ease-in-out infinite alternate;
}
.ms-orb::before {
    content: ""; position: absolute; inset: 12px; border-radius: 50%;
    border: 1px solid rgba(255,255,255,.18);
    background: repeating-linear-gradient(115deg, transparent 0 13px, rgba(255,255,255,.07) 14px 15px, transparent 16px 28px);
    transform: rotate(-22deg);
}
.ms-ring {
    position: absolute; inset: 18px 0; border: 1px solid var(--ms-accent-2);
    border-radius: 50%; transform: rotateX(68deg) rotateZ(-22deg);
    box-shadow: 0 0 16px var(--ms-glow); animation: ms-spin 15s linear infinite;
}
.ms-ring.ring-two {
    inset: 0 35px; border-color: var(--ms-accent);
    transform: rotateY(67deg) rotateZ(25deg); animation-duration: 19s; animation-direction: reverse;
}
.ms-float-card {
    position: absolute; min-width: 118px; padding: 10px 13px;
    border: 1px solid var(--ms-border); border-radius: 13px;
    background: linear-gradient(145deg, rgba(31,22,52,.72), rgba(12,10,24,.55));
    color: #eee7ff; font: 600 11px/1.5 system-ui, sans-serif;
    box-shadow: 0 10px 35px rgba(0,0,0,.22); backdrop-filter: blur(9px);
    animation: ms-float 8s ease-in-out infinite;
}
.ms-float-card.card-a { left: 4%; bottom: 13%; }
.ms-float-card.card-b { right: 2%; bottom: 12%; animation-delay: -3s; }
.ms-float-card.card-c { right: 3%; top: 5%; animation-delay: -5s; }
.ms-card-dot { display:inline-block; width:6px; height:6px; border-radius:50%; background:var(--ms-accent-2); margin-right:6px; }
@keyframes ms-spin { to { transform: rotateX(68deg) rotateZ(338deg); } }
@keyframes ms-float { 0%,100% { translate: 0 0; } 50% { translate: 0 -13px; } }
@keyframes ms-drift { to { transform: translate3d(22px,-18px,0); } }
@keyframes ms-pulse { to { transform: scale(1.045); filter: brightness(1.18); } }
.ms-results { display: grid; gap: 12px; }
.ms-result {
    background: rgba(20, 14, 34, .94); border: 1px solid var(--ms-border);
    border-radius: 14px; padding: 15px; margin: 10px 0;
}
.ms-result-top, .ms-result-meta, .ms-result-link {
    display: flex; flex-wrap: wrap; gap: 10px; color: #c4b5fd; font-size: 13px;
}
.ms-result-body { color: var(--ms-text); white-space: pre-wrap; margin: 12px 0; line-height: 1.55; }
.ms-open-mail { color: var(--ms-accent-2) !important; font-weight: 700; text-decoration: none; }
.ms-open-mail:hover { color: #fff !important; text-decoration: underline; }
.ms-muted, .ms-empty { color: var(--ms-muted); }

/* Strong Gradio 6 theme-variable overrides. */
:root, .gradio-container {
    --body-background-fill: var(--ms-bg) !important;
    --background-fill-primary: var(--ms-bg) !important;
    --background-fill-secondary: var(--ms-panel) !important;
    --block-background-fill: rgba(17, 12, 32, .88) !important;
    --block-label-background-fill: rgba(24, 16, 43, .96) !important;
    --input-background-fill: var(--ms-panel) !important;
    --button-primary-background-fill: var(--ms-accent) !important;
    --button-primary-background-fill-hover: #7c4de0 !important;
    --button-primary-text-color: #ffffff !important;
    --button-secondary-background-fill: #211638 !important;
    --button-secondary-text-color: #f5f0ff !important;
    --border-color-primary: var(--ms-border) !important;
    --body-text-color: var(--ms-text) !important;
    --block-title-text-color: var(--ms-text) !important;
    --body-text-color-subdued: var(--ms-muted) !important;
}
html, body, body > gradio-app, gradio-app, .gradio-container,
.gradio-container > .main, .gradio-container main,
.gradio-container .main, .gradio-container .wrap {
    background-color: var(--ms-bg) !important;
    color: var(--ms-text) !important;
}
.gradio-container .block,
.gradio-container [data-testid="block"],
.gradio-container .form,
.gradio-container .panel,
.gradio-container .tabs,
.gradio-container .tabitem,
.gradio-container .accordion {
    background-color: rgba(17, 12, 32, .82) !important;
    color: var(--ms-text) !important;
    border-color: var(--ms-border) !important;
}
.gradio-container button,
.gradio-container button.primary,
.gradio-container [type="button"] {
    background-image: linear-gradient(135deg, var(--ms-accent), #5b35b6) !important;
    background-color: var(--ms-accent) !important;
    color: #ffffff !important;
    border-color: var(--ms-accent) !important;
}
.gradio-container button[role="tab"] {
    background: rgba(17, 12, 32, .94) !important;
    color: #d4c6ef !important;
}
.gradio-container button[role="tab"][aria-selected="true"] {
    background: rgba(80, 48, 130, .72) !important;
    color: #ffffff !important;
}
.gradio-container input,
.gradio-container textarea,
.gradio-container select {
    background-color: var(--ms-panel) !important;
    color: var(--ms-text) !important;
    border-color: var(--ms-border) !important;
}
.gradio-container footer { background: transparent !important; }
@media (max-width: 700px) {
    .ms-orb-wrap { width: 220px; height: 220px; top: 43%; opacity: .35; }
    .ms-float-card { transform: scale(.82); opacity: .55; }
}
@media (prefers-reduced-motion: reduce) {
    .ms-orb, .ms-ring, .ms-float-card { animation: none !important; }
}
/* Keep Gradio layout wrappers see-through; let the page and hero form one canvas. */
.gradio-container, .gradio-container main, .gradio-container .contain,
.gradio-container .tabs, .gradio-container .tabitem,
.gradio-container .block, .gradio-container [data-testid="block"],
.gradio-container .form, .gradio-container .panel,
.gradio-container .wrap, .gradio-container .accordion {
    background: transparent !important;
    box-shadow: none !important;
}
.gradio-container .tab-nav { background: rgba(14,9,27,.46) !important; border: 1px solid var(--ms-border) !important; border-radius: 16px !important; backdrop-filter: blur(14px); }
.gradio-container input, .gradio-container textarea, .gradio-container select,
.gradio-container [role="listbox"] { background: rgba(17,12,32,.72) !important; backdrop-filter: blur(12px); }
.gradio-container .prose table { background: rgba(17,12,32,.48) !important; border-radius: 14px; overflow: hidden; }
@media (max-width: 700px) {
    .ms-hero { min-height: 380px; padding: 26px 22px; align-items: flex-start; }
    .ms-hero-copy { max-width: 100%; }
    .ms-orb-wrap { width: 220px; height: 220px; right: 2%; top: 70%; opacity: .78; }
    .ms-float-card { display: none; }
}

/* Template 3 — Premium Dark dashboard */
.ms-dashboard { color:#f4f0ff; padding:8px 2px 18px; font-family:Inter,ui-sans-serif,system-ui,sans-serif; }
.ms-dash-heading { display:flex; justify-content:space-between; align-items:flex-end; gap:18px; margin:8px 0 22px; }
.ms-dash-eyebrow { color:#a98bff; font-size:10px; font-weight:800; letter-spacing:.19em; text-transform:uppercase; }
.ms-dash-heading h2 { margin:7px 0 5px; color:#fff; font-size:clamp(25px,3vw,34px); font-weight:750; letter-spacing:-.045em; }
.ms-dash-heading p { margin:0; color:#a99bbf; font-size:13px; }
.ms-dash-live { display:inline-flex; vertical-align:middle; align-items:center; gap:7px; margin-left:9px; padding:6px 9px; border:1px solid rgba(116,231,190,.22); border-radius:30px; color:#8de5c3; font-size:9px; letter-spacing:.12em; font-weight:800; }
.ms-dash-live i,.ms-dash-pulse { width:6px; height:6px; border-radius:50%; display:inline-block; background:#68e0b2; box-shadow:0 0 12px #68e0b2; }
.ms-dash-date { color:#e9e1ff; font-size:11px; font-weight:800; letter-spacing:.16em; text-align:right; }
.ms-dash-date span { display:block; color:#807294; font-size:9px; margin-top:5px; }
.ms-dash-hero { position:relative; isolation:isolate; overflow:hidden; min-height:205px; display:flex; align-items:center; padding:28px 32px; margin-bottom:16px; border-radius:22px; border:1px solid rgba(171,137,255,.22); background:radial-gradient(ellipse at 78% 50%,rgba(137,88,255,.25),transparent 40%),linear-gradient(112deg,#17102a 0%,#100d20 52%,#15102a 100%); box-shadow:0 18px 55px rgba(0,0,0,.2); }
.ms-dash-hero:after { content:""; position:absolute; inset:0; z-index:-1; opacity:.16; background-image:radial-gradient(rgba(207,190,255,.6) .7px,transparent .7px); background-size:25px 25px; mask-image:linear-gradient(90deg,transparent,#000); }
.ms-dash-hero-copy { max-width:48%; z-index:2; }
.ms-dash-hero-copy h3 { margin:9px 0 8px; color:#fff; font-size:clamp(26px,3vw,38px); letter-spacing:-.05em; }
.ms-dash-hero-copy h3 span { color:#b99aff; }
.ms-dash-hero-copy p { max-width:430px; color:#b7aaca; font-size:12px; line-height:1.7; margin:0; }
.ms-dash-hero-foot { margin-top:19px; color:#9d91b2; font-size:10px; display:flex; align-items:center; gap:8px; }
.ms-dash-hero-visual { position:absolute; width:205px; height:205px; left:57%; top:50%; transform:translate(-50%,-50%); display:grid; place-items:center; opacity:.95; }
.ms-dash-core { width:104px; height:104px; display:grid; place-items:center; border-radius:50%; background:radial-gradient(circle at 32% 27%,#e9dfff 0 2%,#a878ff 9%,#4b2689 39%,#160d2b 75%); box-shadow:inset -13px -15px 25px rgba(0,0,0,.55),0 0 38px rgba(157,105,255,.55); border:1px solid rgba(226,210,255,.35); }
.ms-dash-core span { color:#fff; font-size:22px; font-weight:900; letter-spacing:-.08em; text-shadow:0 2px 12px #160b2b; }
.ms-dash-orbit { position:absolute; width:190px; height:76px; border:1px solid rgba(193,164,255,.7); border-radius:50%; transform:rotate(-27deg); box-shadow:0 0 15px rgba(163,113,255,.12); }
.ms-dash-orbit.orbit-two { width:158px; height:188px; transform:rotate(48deg); border-color:rgba(92,207,255,.42); }
.ms-dash-orbit-dot { position:absolute; width:8px; height:8px; top:23px; right:25px; border-radius:50%; background:#a98bff; box-shadow:0 0 14px #a98bff; }
.ms-dash-hero-stat { z-index:2; margin-left:auto; min-width:155px; padding:15px 17px; border:1px solid rgba(197,173,255,.18); border-radius:15px; background:rgba(10,8,21,.42); backdrop-filter:blur(12px); }
.ms-dash-hero-stat span,.ms-dash-hero-stat small { display:block; color:#a99bbf; font-size:9px; letter-spacing:.13em; }
.ms-dash-hero-stat strong { display:block; color:#fff; font-size:35px; letter-spacing:-.06em; margin:3px 0; }
.ms-dash-hero-stat small { letter-spacing:0; font-size:10px; }
.ms-dash-metrics { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:13px; margin:0 0 16px; }
.ms-dash-metric { padding:17px 18px 16px; border-radius:16px; border:1px solid rgba(174,145,225,.16); background:linear-gradient(145deg,rgba(28,21,45,.92),rgba(15,12,27,.94)); box-shadow:0 12px 30px rgba(0,0,0,.12); }
.ms-dash-metric-top { display:flex; justify-content:space-between; align-items:center; color:#a99bbf; font-size:9px; font-weight:800; letter-spacing:.13em; }
.ms-dash-icon { display:grid; place-items:center; width:26px; height:26px; border-radius:9px; color:#c9b2ff; background:rgba(157,111,255,.14); font-size:14px; }
.ms-dash-metric strong { display:block; color:#fff; font-size:30px; line-height:1.2; margin:11px 0 4px; letter-spacing:-.05em; }
.ms-dash-metric small { display:block; color:#9587aa; font-size:10px; line-height:1.4; }
.ms-dash-panels { display:grid; grid-template-columns:1.25fr .75fr; gap:14px; }
.ms-dash-panel { min-width:0; padding:20px 21px; border-radius:17px; border:1px solid rgba(174,145,225,.16); background:linear-gradient(145deg,rgba(24,18,39,.94),rgba(14,11,25,.96)); }
.ms-dash-panel-head { display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:19px; }
.ms-dash-panel-head h3 { color:#fff; font-size:16px; margin:5px 0 0; letter-spacing:-.025em; }
.ms-dash-panel-mark { color:#66577c; font-size:11px; font-weight:800; }
.ms-dash-bar-row { margin:13px 0; }
.ms-dash-bar-label { display:flex; justify-content:space-between; color:#c9bfd8; font-size:11px; margin-bottom:7px; }
.ms-dash-bar-label b { color:#fff; font-size:11px; }
.ms-dash-track,.ms-dash-progress-track { height:7px; overflow:hidden; border-radius:20px; background:rgba(255,255,255,.07); }
.ms-dash-fill { display:block; height:100%; min-width:2px; border-radius:20px; background:linear-gradient(90deg,#7650d6,#b38aff); box-shadow:0 0 12px rgba(160,117,255,.24); }
.ms-dash-fill.study { background:linear-gradient(90deg,#4e8bdb,#76c8ff); }
.ms-dash-fill.hackathon { background:linear-gradient(90deg,#8155db,#c29aff); }
.ms-dash-fill.events { background:linear-gradient(90deg,#b46dd7,#f0a2dc); }
.ms-dash-fill.work { background:linear-gradient(90deg,#398f83,#73d7bd); }
.ms-dash-fill.home { background:linear-gradient(90deg,#c28c4f,#f1c17e); }
.ms-dash-fill.uncategorized { background:linear-gradient(90deg,#74718b,#aaa5bd); }
.ms-dash-priority-total { display:flex; align-items:baseline; gap:9px; padding:0 0 13px; margin-bottom:7px; border-bottom:1px solid rgba(255,255,255,.07); }
.ms-dash-priority-total strong { color:#fff; font-size:27px; }
.ms-dash-priority-total span { color:#9587aa; font-size:10px; }
.ms-dash-priority-row { display:flex; align-items:center; gap:10px; padding:10px 0; color:#c9bfd8; font-size:11px; border-bottom:1px solid rgba(255,255,255,.045); }
.ms-dash-priority-row b { margin-left:auto; color:#fff; }
.ms-priority-dot { width:7px; height:7px; border-radius:50%; background:#a99bbf; box-shadow:0 0 10px currentColor; }
.ms-priority-dot.high { background:#ff718a; color:#ff718a; }.ms-priority-dot.medium { background:#e8b65e; color:#e8b65e; }.ms-priority-dot.low { background:#65cfae; color:#65cfae; }.ms-priority-dot.normal { background:#9b8bb5; color:#9b8bb5; }
.ms-dash-bottom { display:flex; justify-content:space-between; align-items:center; gap:20px; padding:18px 21px; margin-top:14px; border:1px solid rgba(174,145,225,.15); border-radius:16px; background:rgba(18,14,31,.85); }
.ms-dash-bottom h3 { color:#fff; font-size:14px; margin:5px 0 3px; }.ms-dash-bottom p { color:#9d90b1; font-size:10px; margin:0; }
.ms-dash-progress { display:flex; align-items:center; gap:12px; width:min(42%,300px); }.ms-dash-progress-track { flex:1; }.ms-dash-progress-track span { display:block; height:100%; border-radius:20px; background:linear-gradient(90deg,#7851d7,#67d8bd); }.ms-dash-progress strong { color:#d8c7ff; font-size:12px; }
.ms-dash-empty { color:#8f83a2; padding:15px 0; font-size:11px; }
.ms-dash-footnote { text-align:center; color:#70647f; font-size:9px; margin-top:15px; }.ms-dash-footnote span { color:#a98bff; padding:0 5px; }
@media(max-width:850px) { .ms-dash-metrics { grid-template-columns:repeat(2,minmax(0,1fr)); }.ms-dash-panels { grid-template-columns:1fr; }.ms-dash-hero-visual { left:59%; opacity:.55; }.ms-dash-hero-copy { max-width:58%; } }
@media(max-width:560px) { .ms-dash-heading { align-items:flex-start; }.ms-dash-date { display:none; }.ms-dash-hero { padding:23px 20px; min-height:245px; align-items:flex-start; }.ms-dash-hero-copy { max-width:100%; }.ms-dash-hero-copy p { max-width:95%; }.ms-dash-hero-visual { left:75%; top:75%; opacity:.28; }.ms-dash-hero-stat { position:absolute; right:17px; bottom:15px; min-width:115px; padding:9px 12px; }.ms-dash-hero-stat strong { font-size:24px; }.ms-dash-metrics { gap:9px; }.ms-dash-metric { padding:13px; }.ms-dash-metric strong { font-size:25px; }.ms-dash-bottom { align-items:flex-start; flex-direction:column; }.ms-dash-progress { width:100%; } }



/* ============================================================
   MINDSORT NIGHT CITY — APP-WIDE SCENIC THEME
   The skyline is decorative and sits behind every existing tab.
   ============================================================ */
html, body {
    min-height: 100% !important;
    background: #030306 !important;
}
body {
    position: relative !important;
    isolation: isolate !important;
    background: #030306 !important;
}
body::before {
    content: none !important;
    /* legacy star layer disabled; .ms-night-scene provides the full scene */
    content: "";
    position: fixed;
    inset: 0;
    z-index: -2;
    pointer-events: none;
    background:
      radial-gradient(1.5px 1.5px at 8% 12%, #fff 99%, transparent),
      radial-gradient(1px 1px at 17% 27%, #b8d8ff 99%, transparent),
      radial-gradient(1.5px 1.5px at 29% 9%, #fff 99%, transparent),
      radial-gradient(1px 1px at 39% 19%, #bca7ff 99%, transparent),
      radial-gradient(1.5px 1.5px at 54% 8%, #fff 99%, transparent),
      radial-gradient(1px 1px at 66% 26%, #a8dfff 99%, transparent),
      radial-gradient(1.5px 1.5px at 79% 11%, #fff 99%, transparent),
      radial-gradient(1px 1px at 91% 29%, #d5b9ff 99%, transparent),
      radial-gradient(1px 1px at 95% 8%, #fff 99%, transparent),
      radial-gradient(circle at 83% 17%, rgba(135,113,255,.24), transparent 19%),
      radial-gradient(circle at 83% 17%, rgba(211,220,255,.9) 0 2px, rgba(110,136,255,.22) 3px, transparent 70px);
    opacity: .95;
}
body::after {
    content: none !important;
    /* legacy CSS skyline disabled; .ms-night-scene provides the full scene */
    content: "";
    position: fixed;
    left: 0; right: 0; bottom: 0;
    height: 36vh;
    min-height: 210px;
    z-index: -1;
    pointer-events: none;
    opacity: .88;
    background-image:
      linear-gradient(to top, rgba(5,7,22,.98), rgba(8,10,30,.78)),
      linear-gradient(#101632,#101632), linear-gradient(#0c1430,#0c1430),
      linear-gradient(#121a3b,#121a3b), linear-gradient(#0d1531,#0d1531),
      linear-gradient(#111a3b,#111a3b), linear-gradient(#0a122b,#0a122b),
      linear-gradient(#151b3d,#151b3d), linear-gradient(#0c1532,#0c1532),
      linear-gradient(#121936,#121936), linear-gradient(#0b132c,#0b132c),
      repeating-linear-gradient(90deg, transparent 0 13px, rgba(76,139,255,.24) 14px 15px, transparent 16px 27px);
    background-size:
      100% 100%, 7% 78%, 8% 92%, 6% 64%, 9% 84%, 7% 100%,
      8% 72%, 6% 88%, 10% 68%, 7% 94%, 8% 76%, 100% 100%;
    background-position:
      center bottom, 2% bottom, 12% bottom, 23% bottom, 33% bottom,
      44% bottom, 55% bottom, 65% bottom, 74% bottom, 84% bottom,
      94% bottom, center bottom;
    background-repeat: no-repeat;
    mask-image: linear-gradient(to bottom, transparent 0%, #000 24%);
}
/* Full-viewport night scenery: moonlit skyline, stars, windows and water reflections. */
body::before, body::after { display:none !important; content:none !important; }
.ms-night-scene {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    z-index: 0 !important;
    pointer-events: none !important;
    overflow: hidden !important;
}
.ms-night-scene svg { width:100%; height:100%; display:block; }
.gradio-container .tabs > .tab-nav {
    overflow: visible !important;
    flex-wrap: nowrap !important;
    max-height: none !important;
}
.gradio-container .tabs > .tab-nav button[role="tab"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
}
.gradio-container .tabs > .tab-nav button[aria-label*="More"],
.gradio-container .tabs > .tab-nav button[aria-label*="more"],
.gradio-container .tabs > .tab-nav [data-testid*="overflow"],
.gradio-container .tabs > .tab-nav [data-testid*="more"] {
    display: none !important;
}
gradio-app, .gradio-container {
    position: relative !important;
    z-index: 1 !important;
    background: transparent !important;
}
.gradio-container { backdrop-filter: none !important; }
.gradio-container .tabs > .tab-nav {
    border: 1px solid rgba(142,157,255,.25) !important;
    background: linear-gradient(160deg, rgba(13,19,48,.78), rgba(12,10,35,.67)) !important;
    backdrop-filter: blur(20px) saturate(145%) !important;
    box-shadow: 0 20px 55px rgba(0,0,0,.32), inset 0 1px rgba(255,255,255,.07) !important;
}
.gradio-container .tabs > .tab-nav button[role="tab"] {
    border-radius: 13px !important;
    color: #c6d0f5 !important;
}
.gradio-container .tabs > .tab-nav button[role="tab"][aria-selected="true"] {
    border: 1px solid rgba(91,193,255,.42) !important;
    background: linear-gradient(105deg, rgba(63,104,220,.43), rgba(133,73,220,.28)) !important;
    box-shadow: 0 0 22px rgba(68,147,255,.18), inset 0 0 18px rgba(103,128,255,.10) !important;
}
.gradio-container .tabitem > .block,
.gradio-container .tabitem [data-testid="block"] {
    background: rgba(10,14,37,.43) !important;
    border-color: rgba(140,157,255,.17) !important;
    backdrop-filter: blur(13px) !important;
    border-radius: 16px !important;
}
.gradio-container input, .gradio-container textarea,
.gradio-container select, .gradio-container [role="listbox"] {
    background: rgba(7,12,31,.76) !important;
    border-color: rgba(112,151,255,.27) !important;
}
.ms-hero {
    position: relative !important;
    z-index: 2 !important;
    min-height: 230px !important;
    margin: 4px 0 22px !important;
    padding: 36px 40px !important;
    border: 1px solid rgba(133,157,255,.30) !important;
    border-radius: 25px !important;
    background:
      radial-gradient(ellipse at 78% 70%, rgba(56,145,255,.12), transparent 36%),
      linear-gradient(110deg, rgba(8,12,34,.56), rgba(19,18,57,.20) 55%, rgba(10,13,39,.12)) !important;
    box-shadow: 0 24px 70px rgba(0,0,0,.28), inset 0 1px rgba(255,255,255,.07) !important;
}
.ms-hero::before {
    opacity: .24 !important;
    background-size: 25px 25px !important;
    mask-image: linear-gradient(90deg, transparent, #000 50%, #000) !important;
}
.ms-hero-kicker { color: #6be2ff !important; }
.ms-hero h1 { text-shadow: 0 0 28px rgba(100,135,255,.38) !important; }
.ms-hero p { color: #d0d8f6 !important; }
.ms-orb-wrap { right: 9% !important; width: 290px !important; height: 290px !important; }
.ms-orb {
    background:
      radial-gradient(circle at 33% 25%, rgba(255,255,255,.98) 0 1%, transparent 9%),
      radial-gradient(circle at 35% 30%, #6ceaff, transparent 25%),
      radial-gradient(circle at 68% 72%, #9561ff, transparent 45%),
      radial-gradient(circle at 50% 50%, #1b3977 0%, #10163e 58%, #050817 100%) !important;
    box-shadow: inset -18px -22px 45px rgba(0,0,0,.72), inset 10px 8px 30px rgba(255,255,255,.14), 0 0 55px rgba(72,160,255,.45), 0 0 100px rgba(137,81,255,.28) !important;
}
.ms-ring { border-color: rgba(81,211,255,.9) !important; box-shadow: 0 0 20px rgba(69,173,255,.35) !important; }
.ms-ring.ring-two { border-color: rgba(173,116,255,.9) !important; }
.ms-float-card {
    border: 1px solid rgba(123,174,255,.34) !important;
    background: linear-gradient(145deg, rgba(20,34,76,.76), rgba(14,13,48,.70)) !important;
    color: #f1f5ff !important;
    box-shadow: 0 14px 38px rgba(0,0,0,.28), 0 0 24px rgba(67,143,255,.12) !important;
    backdrop-filter: blur(16px) saturate(145%) !important;
}
.ms-card-dot { background: #62e4ff !important; box-shadow: 0 0 12px #62e4ff !important; }

/* The visual identity is a black-and-purple forested hill night scene — no city, mascot or robot. */
.ms-orb-wrap, .ms-bot, .ms-orb, .ms-ring { display:none !important; }

@media (max-width: 700px) {
    body::after { height: 25vh; min-height: 150px; }
    .ms-hero { min-height: 220px !important; padding: 25px 22px !important; }
    .ms-orb-wrap { display:none !important; }
    .ms-float-card { display: none !important; }
}

/* Hard-hide Gradio's tab overflow / three-dot menu control. */
.gradio-container .tabs .tab-nav button:has(svg),
.gradio-container .tabs .tab-nav button[aria-label*="more" i],
.gradio-container .tabs .tab-nav button[title*="more" i],
.gradio-container .tabs .tab-nav [data-testid*="tab-nav-more" i],
.gradio-container .tabs .tab-nav [data-testid*="overflow" i],
.gradio-container .tabs .tab-nav [aria-haspopup="menu"],
.gradio-container .tabs .tab-nav [role="button"]:not(button[role="tab"]) {
    display: none !important;
    visibility: hidden !important;
    width: 0 !important;
    min-width: 0 !important;
    max-width: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    border: 0 !important;
}

.gradio-container .tabs > .tab-nav { flex-wrap: wrap !important; overflow: visible !important; }
.gradio-container .tabs > .tab-nav > button:not([role="tab"]),
.gradio-container .tabs > .tab-nav [aria-label*="More" i],
.gradio-container .tabs > .tab-nav [data-testid*="overflow" i],
.gradio-container .tabs > .tab-nav [data-testid*="more" i] { display: none !important; }
.gradio-container .tabs > .tab-nav button[role="tab"] { flex: 0 0 100% !important; }
@media (max-width: 680px) {
  .gradio-container .tabs > .tab-nav { flex-direction: column !important; align-items: stretch !important; overflow: visible !important; }
  .gradio-container .tabs > .tab-nav button[role="tab"] { flex: 0 0 auto !important; width: 100% !important; }
}


/* TEMPLATE 3: PREMIUM DARK COSMIC PURPLE — appearance-only override */
:root { --ms-bg:#070817 !important; --ms-panel:#10142b !important; --ms-accent:#9b63ff !important; --ms-accent-2:#55c8ff !important; --ms-text:#f4f5ff !important; --ms-muted:#aab2d2 !important; --ms-border:rgba(139,123,255,.22) !important; }
html, body, gradio-app { background:#060713 !important; }
body { background-image:radial-gradient(ellipse at 75% 16%,rgba(110,64,220,.24),transparent 35%),radial-gradient(ellipse at 12% 82%,rgba(35,74,180,.16),transparent 35%),linear-gradient(135deg,#050610,#0b0b22 52%,#080713) !important; }
.gradio-container { max-width:1600px !important; padding:18px 22px 30px !important; }
.gradio-container .tabs { grid-template-columns:224px minmax(0,1fr) !important; gap:20px !important; }
.gradio-container .tabs > .tab-nav { border:1px solid rgba(138,126,255,.19) !important; border-radius:23px !important; background:linear-gradient(180deg,rgba(10,13,34,.96),rgba(6,8,22,.97)) !important; box-shadow:0 22px 60px rgba(0,0,0,.42),inset 0 1px rgba(255,255,255,.04) !important; backdrop-filter:blur(22px) !important; padding:17px 12px !important; }
.gradio-container .tabs > .tab-nav::before { content:"MINDSORT AI  •  WORKSPACE" !important; color:#8c91b8 !important; letter-spacing:.15em !important; font-size:9px !important; padding:7px 12px 14px !important; }
.gradio-container .tabs > .tab-nav button[role="tab"] { min-height:43px !important; border-radius:13px !important; color:#b6bddb !important; font-weight:650 !important; background:transparent !important; border:1px solid transparent !important; }
.gradio-container .tabs > .tab-nav button[role="tab"][aria-selected="true"] { background:linear-gradient(100deg,rgba(117,70,225,.42),rgba(63,67,168,.18)) !important; border-color:rgba(153,121,255,.36) !important; color:#fff !important; box-shadow:inset 3px 0 #9b6bff,0 0 22px rgba(115,74,220,.12) !important; }
.gradio-container .tabs > .tabitem { padding:6px 2px !important; border:none !important; background:transparent !important; }
.ms-dashboard { padding:12px 4px 24px !important; color:#f3f3ff !important; }
.ms-dash-heading h2 { font-size:clamp(28px,3vw,38px) !important; }
.ms-dash-heading p { color:#aeb6d5 !important; }
.ms-dash-hero { border-radius:23px !important; border:1px solid rgba(130,126,255,.24) !important; background:radial-gradient(ellipse at 76% 65%,rgba(100,66,229,.25),transparent 40%),linear-gradient(110deg,rgba(11,14,36,.97),rgba(16,14,45,.91) 62%,rgba(10,12,32,.96)) !important; box-shadow:0 18px 55px rgba(0,0,0,.30),inset 0 1px rgba(255,255,255,.04) !important; }
.ms-dash-hero-copy h3 span { color:#a98bff !important; }
.ms-dash-metric, .ms-dash-panel, .ms-dash-bottom { border:1px solid rgba(131,128,255,.17) !important; background:linear-gradient(145deg,rgba(17,21,46,.94),rgba(9,12,29,.96)) !important; box-shadow:0 14px 35px rgba(0,0,0,.24),inset 0 1px rgba(255,255,255,.035) !important; backdrop-filter:blur(16px) !important; }
.ms-dash-metric { border-radius:17px !important; } .ms-dash-panel { border-radius:19px !important; } .ms-dash-bottom { border-radius:18px !important; }
.ms-dash-metric strong,.ms-dash-hero-stat strong,.ms-dash-priority-total strong,.ms-dash-priority-row b { color:#f8f8ff !important; }
.ms-dash-metric-top { color:#9fa8ce !important; } .ms-dash-panel-head h3 { color:#f7f7ff !important; }
.ms-dash-icon { background:rgba(129,91,255,.17) !important; color:#c4adff !important; border:1px solid rgba(152,119,255,.15) !important; }
.ms-dash-bar-label,.ms-dash-priority-row { color:#c0c7e3 !important; } .ms-dash-track,.ms-dash-progress-track { background:rgba(235,239,255,.08) !important; }
.ms-dash-fill { background:linear-gradient(90deg,#7650df,#b27dff) !important; } .ms-dash-fill.study { background:linear-gradient(90deg,#3d83e8,#64c5ff) !important; } .ms-dash-fill.hackathon { background:linear-gradient(90deg,#834be4,#c18cff) !important; } .ms-dash-fill.events { background:linear-gradient(90deg,#b263d5,#ef9cde) !important; } .ms-dash-fill.work { background:linear-gradient(90deg,#319b8b,#69d9bf) !important; } .ms-dash-fill.home { background:linear-gradient(90deg,#cb873c,#ffc56f) !important; }
.ms-dash-bottom h3 { color:#f6f6ff !important; } .ms-dash-bottom p,.ms-dash-footnote,.ms-dash-empty { color:#929cbe !important; }
.gradio-container input,.gradio-container textarea,.gradio-container select,.gradio-container [role="listbox"],.gradio-container .input-container { background:rgba(9,12,29,.92) !important; border:1px solid rgba(120,126,255,.22) !important; color:#f3f4ff !important; border-radius:12px !important; }
.gradio-container button:not([role="tab"]) { background:linear-gradient(135deg,#7952df,#5030a6) !important; border:1px solid rgba(159,124,255,.45) !important; border-radius:12px !important; box-shadow:0 6px 22px rgba(105,69,218,.18) !important; }
.gradio-container button:not([role="tab"]):hover { filter:brightness(1.12) !important; }
@media(max-width:900px) { .gradio-container .tabs { grid-template-columns:184px minmax(0,1fr) !important; gap:13px !important; } }
@media(max-width:680px) { .gradio-container { padding:10px !important; } .gradio-container .tabs { display:flex !important; flex-direction:column !important; } .gradio-container .tabs > .tab-nav { position:relative !important; top:auto !important; width:100% !important; } .ms-dash-heading { flex-direction:column !important; align-items:flex-start !important; } }


/* Radio buttons and checkboxes: clear selected state (earlier input rules hid it). */
.gradio-container input[type="radio"], .gradio-container input[type="checkbox"] { appearance:none !important; -webkit-appearance:none !important; width:18px !important; height:18px !important; min-width:18px !important; padding:0 !important; margin:0 6px 0 0 !important; border:2px solid #8f93c9 !important; border-radius:50% !important; background:rgba(9,12,29,.92) !important; background-image:none !important; box-shadow:none !important; cursor:pointer !important; flex:0 0 18px !important; }
.gradio-container input[type="checkbox"] { border-radius:5px !important; }
.gradio-container input[type="radio"]:checked { background:#ffffff !important; border-color:#ffffff !important; box-shadow:inset 0 0 0 4px #1a1340 !important; }
.gradio-container input[type="checkbox"]:checked { background:#ffffff !important; border-color:#ffffff !important; box-shadow:inset 0 0 0 3px #1a1340 !important; }
.gradio-container label.selected, .gradio-container label:has(input:checked) { border-color:#9b6bff !important; background:rgba(117,70,225,.30) !important; color:#fff !important; }

/* Performance: show only the active page; drop GPU-heavy blur effects. */
.gradio-container .ms-page { display:none !important; }
.gradio-container .ms-page.ms-active { display:flex !important; }
.gradio-container *, .ms-night-scene { backdrop-filter:none !important; -webkit-backdrop-filter:none !important; }
/* ============ CUSTOM SIDEBAR NAV (Template 3) — replaces tab bar ============ */
#ms-shell { display:flex !important; flex-wrap:nowrap !important; align-items:flex-start !important; gap:20px !important; width:100% !important; }
.gradio-container #ms-sidebar { flex:0 0 224px !important; width:224px !important; min-width:224px !important; max-width:224px !important; position:sticky !important; top:16px !important; padding:17px 12px !important; gap:7px !important; border:1px solid rgba(138,126,255,.19) !important; border-radius:23px !important; background:linear-gradient(180deg,rgba(10,13,34,.96),rgba(6,8,22,.97)) !important; box-shadow:0 22px 60px rgba(0,0,0,.42), inset 0 1px rgba(255,255,255,.04) !important; backdrop-filter:blur(22px) !important; }
.gradio-container #ms-content { flex:1 1 0 !important; min-width:0 !important; }
.gradio-container #ms-sidebar .ms-brand { color:#f4f5ff; font-size:20px; font-weight:800; padding:8px 12px 4px; }
.gradio-container #ms-sidebar .ms-nav-caption { color:#8c91b8; font-size:9px; font-weight:800; letter-spacing:.16em; padding:2px 12px 12px; }
.gradio-container #ms-sidebar button.ms-nav-btn { width:100% !important; min-height:43px !important; justify-content:flex-start !important; text-align:left !important; padding:10px 13px !important; border-radius:13px !important; font-size:13px !important; font-weight:650 !important; white-space:normal !important; background:transparent !important; background-image:none !important; color:#b6bddb !important; border:1px solid transparent !important; box-shadow:none !important; transition:background .2s ease, transform .2s ease, color .2s ease !important; }
.gradio-container #ms-sidebar button.ms-nav-btn:hover { background:rgba(148,103,231,.13) !important; color:#fff !important; transform:translateX(3px) !important; filter:none !important; }
.gradio-container #ms-sidebar button.ms-nav-btn.ms-nav-active { background:linear-gradient(100deg,rgba(117,70,225,.42),rgba(63,67,168,.18)) !important; border-color:rgba(153,121,255,.36) !important; color:#fff !important; box-shadow:inset 3px 0 #9b6bff, 0 0 22px rgba(115,74,220,.12) !important; }
@media (max-width:900px) { .gradio-container #ms-sidebar { flex-basis:184px !important; width:184px !important; min-width:184px !important; max-width:184px !important; } #ms-shell { gap:13px !important; } }
@media (max-width:680px) {
  #ms-shell { gap:8px !important; }
  .gradio-container #ms-sidebar { flex-basis:118px !important; width:118px !important; min-width:118px !important; max-width:118px !important; padding:10px 6px !important; top:8px !important; border-radius:18px !important; }
  .gradio-container #ms-sidebar .ms-brand { font-size:13px; padding:6px 6px 4px; }
  .gradio-container #ms-sidebar .ms-nav-caption { font-size:7px; padding:2px 6px 8px; }
  .gradio-container #ms-sidebar button.ms-nav-btn { min-height:40px !important; padding:8px !important; font-size:11px !important; line-height:1.2 !important; }
}

/* Template 3 finishing overrides: compact welcome header + selected radio feedback */
.ms-night-scene { position:fixed !important; inset:0 !important; z-index:-2 !important; opacity:.96 !important; pointer-events:none !important; }
.ms-night-hero { min-height:185px !important; margin:0 0 18px !important; padding:25px 28px !important; border-radius:22px !important; background:radial-gradient(ellipse at 80% 45%,rgba(134,72,235,.23),transparent 43%),linear-gradient(115deg,rgba(7,9,25,.95),rgba(12,13,34,.74)) !important; border:1px solid rgba(145,113,255,.18) !important; box-shadow:0 15px 45px rgba(0,0,0,.25) !important; }
.ms-night-hero .ms-hero-copy { max-width:70% !important; }
.ms-night-hero h1 { font-size:clamp(25px,3vw,38px) !important; line-height:1.15 !important; margin:0 0 9px !important; }
.ms-night-hero p { font-size:13px !important; line-height:1.6 !important; color:#b9c0dd !important; max-width:560px !important; }
.ms-night-hero .ms-hero-kicker { font-size:10px !important; color:#b18cff !important; margin-bottom:8px !important; }
.ms-night-hero .ms-float-card { display:none !important; }
.gradio-container #ms-sidebar { min-height:calc(100vh - 45px) !important; }
.gradio-container #ms-sidebar .ms-brand { padding:15px 12px 7px !important; font-size:21px !important; letter-spacing:-.02em !important; }
.gradio-container #ms-sidebar button.ms-nav-btn { min-height:44px !important; }
.gradio-container #ms-content { padding-top:3px !important; }
.gradio-container .ms-page { gap:14px !important; }
.gradio-container input[type="radio"] { appearance:none !important; -webkit-appearance:none !important; border-radius:50% !important; background:#15132d !important; border:2px solid #a7a2d5 !important; width:18px !important; height:18px !important; min-width:18px !important; display:inline-block !important; opacity:1 !important; visibility:visible !important; }
.gradio-container input[type="radio"]:checked { background:#fff !important; border-color:#fff !important; box-shadow:inset 0 0 0 4px #211742 !important; }
.gradio-container [role="radio"] { border-radius:12px !important; transition:background .15s ease,border-color .15s ease,box-shadow .15s ease !important; }
.gradio-container [role="radio"][aria-checked="true"], .gradio-container [role="radio"][data-checked="true"] { background:rgba(123,83,225,.25) !important; border:1px solid rgba(166,132,255,.65) !important; box-shadow:inset 0 0 0 1px rgba(166,132,255,.18),0 0 14px rgba(120,76,220,.12) !important; color:#fff !important; }
.gradio-container label:has(input[type="radio"]:checked) { background:rgba(123,83,225,.25) !important; border:1px solid rgba(166,132,255,.65) !important; box-shadow:inset 0 0 0 1px rgba(166,132,255,.18) !important; border-radius:12px !important; color:#fff !important; }
.gradio-container label:has(input[type="radio"]) { border:1px solid transparent !important; border-radius:12px !important; transition:background .15s ease,border-color .15s ease !important; }
@media(max-width:680px) { .ms-night-hero { min-height:155px !important; padding:20px 16px !important; } .ms-night-hero .ms-hero-copy { max-width:100% !important; } }

/* Template 3 scenery visibility fix: SVG landscape sits above page backgrounds */
.ms-night-scene { z-index:0 !important; opacity:1 !important; }
html, body, gradio-app { background:transparent !important; }
.gradio-container { background:transparent !important; position:relative !important; z-index:1 !important; }
#ms-shell, #ms-sidebar, #ms-content, .ms-page { position:relative !important; z-index:1 !important; }

"""
for token, key in {
    "__BG__": "bg", "__PANEL__": "panel", "__ACCENT__": "accent",
    "__ACCENT2__": "accent2", "__GLOW__": "glow"
}.items():
    CUSTOM_CSS = CUSTOM_CSS.replace(token, ACTIVE_VISUAL[key])

# Gradio 6: theme and CSS are supplied when the Blocks app is mounted.
MINDSORT_THEME = gr.themes.Base(
    primary_hue="violet",
    secondary_hue="purple",
    neutral_hue="slate",
)

MS_NAV_LABELS = ['📝 Summarize', '📋 Tasks', '🔍 Search', '📊 Dashboard', '📥 Export', '🔗 Connections', '✉️ Mail', '🧠 Training Center', '🧪 Testing', '🚀 Deployment']

with gr.Blocks(
    title="MindSort AI",
) as app:

    gr.HTML(r"""
<div class="ms-night-scene" aria-hidden="true">
<svg viewBox="0 0 1920 1080" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
 <defs>
  <linearGradient id="forestSky" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#020205"/><stop offset=".48" stop-color="#10091c"/><stop offset=".78" stop-color="#1c0d2d"/><stop offset="1" stop-color="#08050f"/></linearGradient>
  <radialGradient id="purpleHaze"><stop stop-color="#7133a2" stop-opacity=".38"/><stop offset=".55" stop-color="#35134e" stop-opacity=".16"/><stop offset="1" stop-color="#090510" stop-opacity="0"/></radialGradient>
  <linearGradient id="hillBack" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#241333"/><stop offset="1" stop-color="#0c0814"/></linearGradient>
  <linearGradient id="hillMid" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#180d25"/><stop offset="1" stop-color="#07060d"/></linearGradient>
  <linearGradient id="hillFront" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#100a19"/><stop offset="1" stop-color="#030306"/></linearGradient>
  <filter id="mistBlur"><feGaussianBlur stdDeviation="28"/></filter>
  <g id="pine"><path d="M0 0 L-28 62 H-13 L-42 112 H-17 L-53 170 H53 L17 112 H42 L13 62 H28Z" fill="#08070e"/><path d="M0 10 L-20 63 H-8 L-30 110 H-10 L-38 159 H0Z" fill="#21102d" opacity=".72"/><rect x="-4" y="160" width="8" height="30" fill="#050408"/></g>
 </defs>
 <rect width="1920" height="1080" fill="url(#forestSky)"/>
 <ellipse cx="1050" cy="490" rx="680" ry="280" fill="url(#purpleHaze)"/>
 <g fill="#e9dfff" opacity=".72"><circle cx="120" cy="115" r="2"/><circle cx="240" cy="220" r="1.5"/><circle cx="370" cy="95" r="1.8"/><circle cx="520" cy="180" r="1.3"/><circle cx="690" cy="80" r="2"/><circle cx="820" cy="210" r="1.3"/><circle cx="980" cy="105" r="1.8"/><circle cx="1110" cy="170" r="1.4"/><circle cx="1280" cy="78" r="1.7"/><circle cx="1450" cy="155" r="1.3"/><circle cx="1690" cy="100" r="1.8"/><circle cx="1800" cy="250" r="1.4"/><circle cx="90" cy="360" r="1.3"/><circle cx="420" cy="310" r="1.4"/><circle cx="740" cy="330" r="1.4"/><circle cx="1530" cy="330" r="1.5"/><circle cx="1770" cy="390" r="1.6"/></g>
 <g fill="#a76bda" opacity=".62"><circle cx="300" cy="150" r="2.5"/><circle cx="900" cy="160" r="2"/><circle cx="1340" cy="130" r="2.5"/><circle cx="1630" cy="310" r="2"/></g>
 <path d="M0 660 Q180 570 390 635 T790 610 Q1030 545 1260 620 T1640 600 Q1810 570 1920 620 V1080 H0Z" fill="url(#hillBack)"/>
 <path d="M0 760 Q230 650 460 710 Q690 770 900 680 Q1130 590 1350 700 Q1600 790 1920 650 V1080 H0Z" fill="url(#hillMid)"/>
 <path d="M0 875 Q260 730 500 810 Q760 900 1010 780 Q1280 650 1510 790 Q1730 900 1920 790 V1080 H0Z" fill="url(#hillFront)"/>
 <g opacity=".92">
  <use href="#pine" transform="translate(55 590) scale(1.55)"/><use href="#pine" transform="translate(155 635) scale(1.15)"/><use href="#pine" transform="translate(280 585) scale(1.7)"/><use href="#pine" transform="translate(410 650) scale(1.2)"/><use href="#pine" transform="translate(560 610) scale(1.45)"/><use href="#pine" transform="translate(710 655) scale(1.15)"/><use href="#pine" transform="translate(860 575) scale(1.65)"/><use href="#pine" transform="translate(1010 645) scale(1.18)"/><use href="#pine" transform="translate(1170 590) scale(1.55)"/><use href="#pine" transform="translate(1320 645) scale(1.18)"/><use href="#pine" transform="translate(1480 575) scale(1.65)"/><use href="#pine" transform="translate(1630 630) scale(1.2)"/><use href="#pine" transform="translate(1780 575) scale(1.6)"/><use href="#pine" transform="translate(1880 640) scale(1.15)"/>
 </g>
 <g opacity=".75"><use href="#pine" transform="translate(0 760) scale(2.1)"/><use href="#pine" transform="translate(210 760) scale(1.85)"/><use href="#pine" transform="translate(390 790) scale(1.75)"/><use href="#pine" transform="translate(650 775) scale(1.9)"/><use href="#pine" transform="translate(890 760) scale(2.05)"/><use href="#pine" transform="translate(1130 785) scale(1.8)"/><use href="#pine" transform="translate(1390 760) scale(2.05)"/><use href="#pine" transform="translate(1640 785) scale(1.85)"/><use href="#pine" transform="translate(1900 755) scale(2.05)"/></g>
 <g fill="none" stroke="#8e4eb5" stroke-width="3" opacity=".15" filter="url(#mistBlur)"><path d="M0 690 Q480 610 930 690 T1920 670"/><path d="M0 820 Q500 740 980 815 T1920 790"/></g>
 <path d="M0 980 Q260 900 500 950 T980 930 T1450 955 T1920 900 V1080 H0Z" fill="#030306" opacity=".85"/>
 <!-- Template 3 inspired moon + seated silhouette on the right horizon -->
 <g opacity=".76">
   <circle cx="1510" cy="465" r="150" fill="#6e35bb" opacity=".12"/>
   <circle cx="1510" cy="465" r="124" fill="none" stroke="#9b56e9" stroke-width="3" opacity=".6"/>
   <circle cx="1510" cy="465" r="112" fill="none" stroke="#d1a7ff" stroke-width="1.4" opacity=".4"/>
   <circle cx="1510" cy="465" r="104" fill="#281347" opacity=".35"/>
 </g>
 <g fill="#030307" opacity=".98">
   <path d="M1290 820 Q1390 780 1480 812 Q1580 830 1685 782 Q1780 748 1920 800 V1080 H1260Z"/>
   <path d="M1540 756 L1576 746 L1602 760 L1593 773 L1575 767 L1559 784 L1543 784Z"/>
   <path d="M1573 742 Q1583 730 1596 737 Q1608 745 1601 757 Q1594 768 1580 758Z"/>
   <path d="M1582 757 L1576 786 L1559 795 L1550 808 L1562 814 L1583 800 L1593 782 L1606 795 L1628 799 L1632 787 L1606 775Z"/>
   <path d="M1555 804 L1537 817 L1520 828 L1527 839 L1546 833 L1570 822 L1590 828 L1613 840 L1625 831 L1608 815 L1588 805Z"/>
   <path d="M1530 837 L1630 837 L1664 847 L1710 847 L1738 861 L1500 861Z"/>
 </g>
</svg>
</div>
<section class="ms-hero ms-night-hero">
  <div class="ms-hero-copy">
    <div class="ms-hero-kicker">✦ YOUR INTELLIGENT WORKSPACE</div>
    <h1>Welcome back,<br><span style="color:#a98bff">Vetrivel!</span></h1>
    <p>Smarter organization. Greater focus. Keep your messages, tasks and deadlines in one calm workspace.</p>
  </div>
</section>
""")

    who_md = gr.Markdown()

    with gr.Row(elem_id="ms-shell"):
        with gr.Column(scale=0, min_width=224, elem_id="ms-sidebar"):
            gr.HTML('<div class="ms-brand">🧠 MindSort AI</div><div class="ms-nav-caption">WORKSPACE</div>')
            ms_nav_buttons = [
                gr.Button(label, variant="secondary",
                          elem_classes=["ms-nav-btn"] + (["ms-nav-active"] if i == 0 else []))
                for i, label in enumerate(MS_NAV_LABELS)
            ]
        with gr.Column(scale=1, elem_id="ms-content"):

            # ----------------------------------------------------
            # SUMMARIZE
            # ----------------------------------------------------
            with gr.Column(visible=True, elem_classes=["ms-page", "ms-active"]) as ms_page_0:
                gr.Markdown(
                    "Paste an email, notice or message below. "
                    "When you click **Summarize**, MindSort categorizes it, "
                    "detects useful task information and asks Groq to summarize "
                    "that selected message."
                )

                message = gr.Textbox(
                    label="Paste your text here",
                    placeholder="Paste the full email or message...",
                    lines=8,
                    max_lines=15,
                    max_length=MAX_MESSAGE_LENGTH,
                )

                summarize_button = gr.Button(
                    "Summarize selected message",
                    variant="primary",
                )

                summarize_output = gr.Markdown()

                summarize_button.click(
                    organize_message,
                    inputs=message,
                    outputs=summarize_output,
                )

            # ----------------------------------------------------
            # TASKS
            # ----------------------------------------------------
            with gr.Column(visible=True, elem_classes=["ms-page"]) as ms_page_1:
                gr.Markdown("## Personal task manager")
                gr.Markdown(
                    "Add any task yourself, choose its category and deadline, "
                    "then mark it Pending, Completed or Delayed. MindSort creates "
                    "in-app reminders 3 days before the deadline, on the due date, "
                    "and after it becomes overdue."
                )

                with gr.Row():
                    personal_title = gr.Textbox(
                        label="Task title",
                        placeholder="Example: Register for the AI hackathon",
                        scale=2,
                    )
                    personal_category = gr.Dropdown(
                        TASK_CATEGORIES,
                        value="Hackathon",
                        label="Category",
                    )

                personal_description = gr.Textbox(
                    label="Description / notes (optional)",
                    lines=2,
                    max_lines=4,
                )

                with gr.Row():
                    personal_priority = gr.Dropdown(
                        TASK_PRIORITIES,
                        value="Medium",
                        label="Priority",
                    )
                    personal_due = gr.DateTime(
                        include_time=False,
                        type="string",
                        label="Deadline (optional)",
                    )

                add_task_button = gr.Button("＋ Add Task", variant="primary")
                add_task_output = gr.Markdown()
                add_task_button.click(
                    add_personal_task,
                    inputs=[
                        personal_title, personal_description, personal_category,
                        personal_priority, personal_due,
                    ],
                    outputs=add_task_output,
                )

                gr.Markdown("---")
                with gr.Row():
                    refresh_personal_tasks = gr.Button("Refresh My Tasks")
                    refresh_notifications = gr.Button("Refresh Notifications")

                personal_tasks_output = gr.Markdown()
                refresh_personal_tasks.click(
                    render_personal_tasks,
                    outputs=personal_tasks_output,
                )

                gr.Markdown("### Update a task")
                with gr.Row():
                    update_task_id = gr.Number(label="Task ID", precision=0)
                    update_task_status = gr.Dropdown(
                        TASK_STATUSES,
                        value="Completed",
                        label="New status",
                    )
                    update_status_button = gr.Button("Update Status")
                update_status_output = gr.Markdown()
                update_status_button.click(
                    update_personal_task_status,
                    inputs=[update_task_id, update_task_status],
                    outputs=update_status_output,
                )

                with gr.Row():
                    deadline_task_id = gr.Number(label="Task ID to reschedule", precision=0)
                    new_task_deadline = gr.DateTime(
                        include_time=False,
                        type="string",
                        label="New deadline",
                    )
                    update_deadline_button = gr.Button("Update Deadline")
                update_deadline_output = gr.Markdown()
                update_deadline_button.click(
                    update_personal_task_deadline,
                    inputs=[deadline_task_id, new_task_deadline],
                    outputs=update_deadline_output,
                )

                gr.Markdown("---")
                gr.Markdown("## In-app notifications")
                notifications_output = gr.Markdown()
                refresh_notifications.click(
                    render_notifications,
                    outputs=notifications_output,
                )
                with gr.Row():
                    mark_read_button = gr.Button("Mark All Notifications Read")
                    refresh_both_button = gr.Button("Refresh Tasks + Notifications")
                mark_read_output = gr.Markdown()
                mark_read_button.click(
                    mark_notifications_read,
                    outputs=mark_read_output,
                )
                refresh_both_button.click(
                    render_personal_tasks,
                    outputs=personal_tasks_output,
                )
                refresh_both_button.click(
                    render_notifications,
                    outputs=notifications_output,
                )

                gr.Markdown("---")
                gr.Markdown("## Tasks detected from your emails")
                email_task_button = gr.Button("Refresh Email Tasks")
                email_task_output = gr.Textbox(lines=10, label="Email-detected tasks")
                email_task_button.click(
                    get_reminders,
                    outputs=email_task_output,
                )
                with gr.Row():
                    email_task_id = gr.Number(label="Email task ID", precision=0)
                    email_complete_button = gr.Button("Mark Email Task Completed")
                email_complete_output = gr.Markdown()
                email_complete_button.click(
                    complete_task,
                    inputs=email_task_id,
                    outputs=email_complete_output,
                )

            # ----------------------------------------------------
            # SEARCH
            # ----------------------------------------------------
            with gr.Column(visible=True, elem_classes=["ms-page"]) as ms_page_2:
                keyword = gr.Textbox(label="Search keyword")

                category = gr.Dropdown(
                    [
                        "All",
                        "Study",
                        "Hackathon",
                        "Events",
                        "Work",
                        "Home",
                    ],
                    value="All",
                    label="Category",
                )

                priority = gr.Dropdown(
                    ["All", "High", "Medium", "Low", "Normal"],
                    value="All",
                    label="Priority",
                )

                search_button = gr.Button("Search")
                search_output = gr.HTML()

                search_button.click(
                    advanced_search,
                    inputs=[keyword, category, priority],
                    outputs=search_output,
                )

            # ----------------------------------------------------
            # DASHBOARD
            # ----------------------------------------------------
            with gr.Column(visible=True, elem_classes=["ms-page"]) as ms_page_3:
                dashboard_button = gr.Button("Refresh Dashboard")
                dashboard_output = gr.HTML()

                dashboard_button.click(
                    dashboard,
                    outputs=dashboard_output,
                )

                gr.Markdown("## 🔔 Notifications")
                dashboard_notifications_output = gr.Markdown()
                dashboard_notifications_button = gr.Button("Refresh Notifications")
                dashboard_notifications_button.click(
                    render_notifications,
                    outputs=dashboard_notifications_output,
                )
                dashboard_mark_read_button = gr.Button("Mark Notifications Read")
                dashboard_mark_read_output = gr.Markdown()
                dashboard_mark_read_button.click(
                    mark_notifications_read,
                    outputs=dashboard_mark_read_output,
                )

            # ----------------------------------------------------
            # EXPORT
            # ----------------------------------------------------
            with gr.Column(visible=True, elem_classes=["ms-page"]) as ms_page_4:
                export_button = gr.Button("Export CSV")
                export_output = gr.File()

                export_button.click(
                    export_messages,
                    outputs=export_output,
                )

            # ----------------------------------------------------
            # GMAIL
            # ----------------------------------------------------
            with gr.Column(visible=True, elem_classes=["ms-page"]) as ms_page_5:
                gr.Markdown("""
## Connect your email accounts

Connect up to two accounts. MindSort reads recent inbox messages,
categorizes them, and detects tasks, priority and deadlines.

**Permission:** Read-only. MindSort cannot send, delete, archive,
or modify your Gmail messages. Importing does not run summarization.
""")

                gmail_account = gr.Radio(
                    list(GMAIL_SLOTS),
                    value="Gmail account 1",
                    label="Choose which account to connect",
                )

                connect_gmail_button = gr.Button(
                    "Connect selected Gmail account",
                    variant="primary",
                )
                gmail_connect_output = gr.Markdown()

                connect_gmail_button.click(
                    start_gmail_connection,
                    inputs=gmail_account,
                    outputs=gmail_connect_output,
                )

                status_button = gr.Button("Refresh connection status")
                gmail_status_output = gr.Markdown()

                status_button.click(
                    gmail_connection_status,
                    outputs=gmail_status_output,
                )

                gr.Markdown("---\n## Organize inbox messages")

                fetch_account = gr.Dropdown(
                    list(GMAIL_SLOTS),
                    value="Gmail account 1",
                    label="Select connected inbox",
                )

                email_count = gr.Slider(
                    minimum=1,
                    maximum=100,
                    value=25,
                    step=1,
                    label="Number of recent inbox messages to process",
                )

                fetch_button = gr.Button(
                    "Fetch and organize inbox",
                    variant="primary",
                )
                fetch_output = gr.Markdown()

                fetch_button.click(
                    fetch_and_organize_gmail,
                    inputs=[fetch_account, email_count],
                    outputs=fetch_output,
                )

            # ----------------------------------------------------
            # FOLDERS
            # ----------------------------------------------------
            with gr.Column(visible=True, elem_classes=["ms-page"]) as ms_page_6:
                gr.Markdown(
                    "Pick an account, then choose a folder to open its emails. "
                    "Touch an email subject to open that message in Gmail."
                )

                with gr.Row():
                    fc_account = gr.Dropdown(
                        choices=[],
                        label="Gmail account",
                    )
                    fc_refresh = gr.Button("Refresh folders")

                fc_folders = gr.Radio(
                    choices=[],
                    label="Folders",
                )

                with gr.Row():
                    fc_keyword = gr.Textbox(label="Search keyword")
                    fc_sort = gr.Dropdown(
                        folders.SORT_OPTIONS,
                        value=folders.SORT_OPTIONS[0],
                        label="Sort by",
                    )

                fc_cards = gr.HTML()

                fc_refresh.click(
                    folders_refresh,
                    inputs=fc_account,
                    outputs=[fc_account, fc_folders, fc_cards],
                )

                fc_account.change(
                    folders_change_account,
                    inputs=fc_account,
                    outputs=[fc_folders, fc_cards],
                )

                folder_show_inputs = [
                    fc_account,
                    fc_folders,
                    fc_keyword,
                    fc_sort,
                ]

                fc_folders.change(
                    folders_show,
                    inputs=folder_show_inputs,
                    outputs=fc_cards,
                )

                fc_keyword.submit(
                    folders_show,
                    inputs=folder_show_inputs,
                    outputs=fc_cards,
                )

                fc_sort.change(
                    folders_show,
                    inputs=folder_show_inputs,
                    outputs=fc_cards,
                )

            # ----------------------------------------------------
            # PERSONAL TRAINING CENTER
            # ----------------------------------------------------
            with gr.Column(visible=True, elem_classes=["ms-page"]) as ms_page_7:
                gr.Markdown("""
## Teach MindSort AI your preferences

Select an imported email, choose the correct folder, and save your correction.

Your training examples are private to your account.
""")

                training_refresh_button = gr.Button("Refresh My Emails")

                training_email = gr.Dropdown(
                    choices=[],
                    label="Choose an email to correct",
                )

                training_details = gr.Markdown(
                    "Refresh your emails to begin."
                )

                training_email.change(
                    training_select_card,
                    inputs=training_email,
                    outputs=training_details,
                )

                training_folder = gr.Dropdown(
                    choices=list(folders.FOLDER_RULES.keys()) + ["Uncategorized"],
                    value="Hackathon",
                    label="Correct folder",
                )

                training_correct_button = gr.Button(
                    "Save Correction and Learn",
                    variant="primary",
                )

                training_result = gr.Markdown()

                training_correct_button.click(
                    training_save_correction,
                    inputs=[training_email, training_folder],
                    outputs=training_result,
                )

                gr.Markdown("---")
                gr.Markdown("## Reclassify older emails")

                training_reclassify_button = gr.Button(
                    "Reclassify My Existing Emails"
                )
                training_reclassify_result = gr.Markdown()

                training_reclassify_button.click(
                    training_reclassify,
                    outputs=training_reclassify_result,
                )

                gr.Markdown("---")
                gr.Markdown("## My personal learning examples")

                training_summary_output = gr.Markdown()
                training_summary_button = gr.Button(
                    "Refresh Learning Summary"
                )

                training_summary_button.click(
                    training_update_summary,
                    outputs=training_summary_output,
                )

                training_refresh_button.click(
                    training_refresh,
                    outputs=[
                        training_email,
                        training_details,
                        training_summary_output,
                    ],
                )

            # ----------------------------------------------------
            # TESTING
            # ----------------------------------------------------
            with gr.Column(visible=True, elem_classes=["ms-page"]) as ms_page_8:
                test_button = gr.Button("Run Tests")
                test_output = gr.Textbox(lines=8)

                test_button.click(
                    run_tests,
                    outputs=test_output,
                )

            # ----------------------------------------------------
            # DEPLOYMENT
            # ----------------------------------------------------
            with gr.Column(visible=True, elem_classes=["ms-page"]) as ms_page_9:
                deployment_button = gr.Button(
                    "View Deployment Checklist"
                )
                deployment_output = gr.Markdown()

                deployment_button.click(
                    deployment_information,
                    outputs=deployment_output,
                )


    # Sidebar navigation runs entirely in the browser: no server call, so it is instant.
    for _i, _btn in enumerate(ms_nav_buttons):
        _btn.click(
            fn=None, inputs=None, outputs=None,
            js=(
                "() => { "
                "document.querySelectorAll('.ms-page').forEach((el, k) => el.classList.toggle('ms-active', k === %d)); "
                "document.querySelectorAll('button.ms-nav-btn').forEach((b, k) => b.classList.toggle('ms-nav-active', k === %d)); "
                "window.scrollTo(0, 0); }"
            ) % (_i, _i),
        )

    gr.Markdown("""
---
**MindSort AI | Smart Message Management**
""")

    # Refresh identity and folder account list when the app loads.
    app.load(
        who_am_i,
        inputs=None,
        outputs=who_md,
    )

    # Generate any reminders that became due while the app was closed.
    app.load(
        render_notifications,
        inputs=None,
        outputs=notifications_output,
    )
    app.load(
        render_notifications,
        inputs=None,
        outputs=dashboard_notifications_output,
    )
    app.load(
        render_personal_tasks,
        inputs=None,
        outputs=personal_tasks_output,
    )

    app.load(
        folders_refresh,
        inputs=fc_account,
        outputs=[fc_account, fc_folders, fc_cards],
    )


# ============================================================
# 17. FASTAPI SERVER, AUTHENTICATION AND GOOGLE CALLBACK
# ============================================================

server = FastAPI()

secret_key = os.environ.get("MINDSORT_SECRET_KEY")

if not secret_key:
    secret_key = secrets.token_hex(32)
    print(
        "WARNING: MINDSORT_SECRET_KEY is not set. "
        "Users will be logged out whenever the server restarts.",
        flush=True,
    )

server.add_middleware(
    SessionMiddleware,
    secret_key=secret_key,
    session_cookie="mindsort_session",
    max_age=7 * 24 * 3600,
    same_site="lax",
    https_only=os.environ.get("MINDSORT_ALLOW_HTTP") != "1",
)

auth.register_routes(server)

server.add_api_route(
    "/oauth2callback",
    gmail_oauth_callback,
    methods=["GET"],
    response_class=HTMLResponse,
)

mounted = gr.mount_gradio_app(
    server,
    app,
    path="/app",
    auth_dependency=auth.require_user,
    theme=MINDSORT_THEME,
    css=CUSTOM_CSS,
)


print("STARTUP: app built, starting uvicorn", flush=True)

if __name__ == "__main__":
    uvicorn.run(
        mounted,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000)),
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
