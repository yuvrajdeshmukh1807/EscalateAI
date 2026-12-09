"""SQLite is the source of truth for conversations, decisions and queued learning."""

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from uuid import uuid4

import settings


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@contextmanager
def connection():
    settings.STATE.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(settings.STATE / "support.sqlite3", timeout=20)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        with conn:
            yield conn


def init():
    with connection() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript("""
        CREATE TABLE IF NOT EXISTS messages(
          id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL, role TEXT NOT NULL,
          content TEXT NOT NULL, created_at TEXT NOT NULL, trace TEXT);
        CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id,id);
        CREATE TABLE IF NOT EXISTS tickets(
          id TEXT PRIMARY KEY, chat_id TEXT NOT NULL, customer_message TEXT NOT NULL,
          history TEXT NOT NULL, summary TEXT NOT NULL, suggested_reply TEXT NOT NULL,
          sentiment TEXT NOT NULL, reason TEXT NOT NULL, status TEXT NOT NULL,
          created_at TEXT NOT NULL, updated_at TEXT NOT NULL, resolved_at TEXT,
          final_reply TEXT, scope TEXT, learned_at TEXT);
        CREATE UNIQUE INDEX IF NOT EXISTS active_ticket ON tickets(chat_id) WHERE status='open';
        CREATE TABLE IF NOT EXISTS turns(
          request_id TEXT PRIMARY KEY, chat_id TEXT NOT NULL, intent TEXT NOT NULL,
          outcome TEXT NOT NULL, created_at TEXT NOT NULL);
        """)


def _messages(c, chat_id):
    return [
        dict(m)
        for m in c.execute(
            "SELECT role,content,created_at,trace FROM messages WHERE chat_id=? ORDER BY id",
            (chat_id,),
        )
    ]


def history(chat_id):
    with connection() as c:
        return _messages(c, chat_id)


def snapshot(c, chat_id):
    return json.dumps(
        [{k: m[k] for k in ("role", "content", "created_at")} for m in _messages(c, chat_id)],
        ensure_ascii=False,
    )


def active(chat_id):
    with connection() as c:
        r = c.execute(
            "SELECT id FROM tickets WHERE chat_id=? AND status='open'", (chat_id,)
        ).fetchone()
        return r["id"] if r else None


def recorded(request_id):
    with connection() as c:
        return bool(c.execute("SELECT 1 FROM turns WHERE request_id=?", (request_id,)).fetchone())


def conversation_state(chat_id):
    with connection() as c:
        if c.execute(
            "SELECT 1 FROM tickets WHERE chat_id=? AND status='open'", (chat_id,)
        ).fetchone():
            return "Waiting for Agent"
        resolved = c.execute(
            "SELECT id FROM tickets WHERE chat_id=? AND status='resolved' ORDER BY resolved_at DESC, rowid DESC LIMIT 1",
            (chat_id,),
        ).fetchone()
        if resolved:
            last = c.execute(
                "SELECT role FROM messages WHERE chat_id=? ORDER BY id DESC LIMIT 1", (chat_id,)
            ).fetchone()
            return "Agent Replied" if last and last["role"] == "agent" else "Resolved"
        return "Active"


def save_turn(
    chat_id, request_id, message, reply, trace, ticket=None, active_id=None, active_update=None
):
    with connection() as c:
        ts = now()
        c.execute(
            "INSERT INTO turns VALUES(?,?,?,?,?)",
            (request_id, chat_id, trace["intent"], trace["outcome"], ts),
        )
        c.execute(
            "INSERT INTO messages(chat_id,role,content,created_at) VALUES(?,?,?,?)",
            (chat_id, "customer", message, ts),
        )
        if reply:
            c.execute(
                "INSERT INTO messages(chat_id,role,content,created_at,trace) VALUES(?,?,?,?,?)",
                (chat_id, "assistant", reply, ts, json.dumps(trace, ensure_ascii=False)),
            )
        if ticket:
            c.execute(
                """INSERT INTO tickets(id,chat_id,customer_message,history,summary,
                      suggested_reply,sentiment,reason,status,created_at,updated_at)
                      VALUES(?,?,?,?,?,?,?,?,'open',?,?)""",
                (
                    ticket["id"],
                    chat_id,
                    ticket.get("customer_message") or message,
                    snapshot(c, chat_id),
                    ticket["summary"],
                    ticket["suggested_reply"],
                    trace["sentiment"],
                    ticket["reason"],
                    ts,
                    ts,
                ),
            )
        elif active_id:
            if active_update:
                c.execute(
                    """UPDATE tickets SET history=?, summary=?, reason=?, suggested_reply=?,
                           sentiment=?, updated_at=? WHERE id=?""",
                    (
                        snapshot(c, chat_id),
                        active_update["summary"],
                        active_update["reason"],
                        active_update["suggested_reply"],
                        trace["sentiment"],
                        ts,
                        active_id,
                    ),
                )
            else:
                c.execute(
                    "UPDATE tickets SET history=?,updated_at=? WHERE id=?",
                    (snapshot(c, chat_id), ts, active_id),
                )


def new_ticket_id():
    return "T-" + uuid4().hex[:10].upper()


def tickets(status=None):
    with connection() as c:
        sql = "SELECT * FROM tickets"
        rows = c.execute(
            sql + (" WHERE status=?" if status else "") + " ORDER BY created_at DESC",
            (status,) if status else (),
        )
        return [dict(r) for r in rows]


def ticket(ticket_id):
    with connection() as c:
        row = c.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
        return dict(row) if row else None


def resolve(ticket_id, answer, scope):
    with connection() as c:
        ts = now()
        result = c.execute(
            """UPDATE tickets SET status='resolved', final_reply=?, scope=?,
                   updated_at=?, resolved_at=? WHERE id=? AND status='open'""",
            (answer, scope, ts, ts, ticket_id),
        )
        if result.rowcount == 0:
            return False
        chat_id = c.execute("SELECT chat_id FROM tickets WHERE id=?", (ticket_id,)).fetchone()[0]
        c.execute(
            "INSERT INTO messages(chat_id,role,content,created_at) VALUES(?,?,?,?)",
            (chat_id, "agent", answer, ts),
        )
        c.execute("UPDATE tickets SET history=? WHERE id=?", (snapshot(c, chat_id), ticket_id))
        return True


def learning_rows(pending_only=True):
    with connection() as c:
        return [
            dict(r)
            for r in c.execute(
                """SELECT * FROM tickets WHERE status='resolved'
                """
                + ("AND learned_at IS NULL " if pending_only else "")
                + "ORDER BY resolved_at,rowid"
            )
        ]


def mark_learned(ticket_id):
    with connection() as c:
        c.execute("UPDATE tickets SET learned_at=? WHERE id=?", (now(), ticket_id))


def stats():
    with connection() as c:
        by_outcome = dict(c.execute("SELECT outcome,count(*) FROM turns GROUP BY outcome"))
        counts = dict(c.execute("SELECT status,count(*) FROM tickets GROUP BY status"))
        learned = c.execute("SELECT count(*) FROM tickets WHERE learned_at IS NOT NULL").fetchone()[
            0
        ]
        recent = [
            dict(r)
            for r in c.execute("""SELECT created_at AS time,intent,outcome FROM turns
                     ORDER BY rowid DESC LIMIT 12""")
        ]
        return by_outcome, counts, learned, recent
