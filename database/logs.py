"""
=============================================================================
  database/logs.py  –  SQLite Authentication Log Manager
=============================================================================

PURPOSE:
  Persist every authentication attempt to a local SQLite database for:
    • Security audit trails (who attempted, when, outcome)
    • FAR / FRR calculation over accumulated attempts
    • Detecting brute-force / repeated-failure attacks
    • Forensic investigation after a security incident

DATABASE SCHEMA:
  Table: auth_attempts
    id            INTEGER PRIMARY KEY AUTOINCREMENT
    timestamp     TEXT    (ISO-8601 datetime)
    username      TEXT    (matched name or "Unknown")
    granted       INTEGER (1 = ACCESS GRANTED, 0 = ACCESS DENIED)
    confidence    REAL    (face recognition confidence 0.0–1.0)
    liveness_pass INTEGER (1 = passed liveness check)
    spoof_score   REAL    (anti-spoofing confidence)
    glasses       TEXT    (detected glasses type)
    mask          INTEGER (1 = mask detected)
    ip_address    TEXT    (future: network-based logging)
    notes         TEXT    (free-form, e.g. "sunglasses warning")

  Table: registered_users
    id            INTEGER PRIMARY KEY AUTOINCREMENT
    username      TEXT UNIQUE
    registered_at TEXT
    registered_by TEXT    (admin who performed enrolment)

SECURITY CONSIDERATIONS:
  • Failed login counting: if an IP / terminal exceeds N failures in T
    minutes, trigger a lockout and alert.
  • In production: encrypt the database, use WAL journal mode, implement
    tamper detection (hash chaining similar to blockchain).
=============================================================================
"""

import sqlite3
import os
import datetime
from typing import List, Dict, Optional, Tuple
from contextlib import contextmanager


DB_PATH          = os.path.join("database", "database.db")
MAX_FAILED_BEFORE_LOCKOUT = 5    # lock after this many consecutive failures
LOCKOUT_MINUTES  = 2             # how long to lock out


class LogManager:
    """
    Manages the SQLite database for authentication event logging.

    Thread safety: SQLite connections are not thread-safe by default.
    We create a new connection per operation (check_same_thread=False
    for GUI thread usage).
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path        = db_path
        self._failed_streak = 0      # consecutive failures in this session
        self._lockout_until: Optional[datetime.datetime] = None
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

    # ─────────────────────────────────────────────────────────────────────
    # Setup
    # ─────────────────────────────────────────────────────────────────────

    def setup(self) -> None:
        """Create tables if they do not exist. Safe to call multiple times."""
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS auth_attempts (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp     TEXT    NOT NULL,
                    username      TEXT    NOT NULL,
                    granted       INTEGER NOT NULL DEFAULT 0,
                    confidence    REAL    DEFAULT 0.0,
                    liveness_pass INTEGER DEFAULT 0,
                    spoof_score   REAL    DEFAULT 0.0,
                    glasses       TEXT    DEFAULT 'NONE',
                    mask_detected INTEGER DEFAULT 0,
                    notes         TEXT    DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS registered_users (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    username      TEXT    UNIQUE NOT NULL,
                    registered_at TEXT    NOT NULL,
                    registered_by TEXT    DEFAULT 'admin'
                );

                CREATE INDEX IF NOT EXISTS idx_ts      ON auth_attempts(timestamp);
                CREATE INDEX IF NOT EXISTS idx_user    ON auth_attempts(username);
                CREATE INDEX IF NOT EXISTS idx_granted ON auth_attempts(granted);
            """)
        print(f"[LogManager] Database ready at: {self.db_path}")

    # ─────────────────────────────────────────────────────────────────────
    # Writing
    # ─────────────────────────────────────────────────────────────────────

    def log_attempt(
        self,
        username:      str,
        granted:       bool,
        confidence:    float = 0.0,
        liveness_pass: bool  = False,
        spoof_score:   float = 0.0,
        glasses:       str   = "NONE",
        mask_detected: bool  = False,
        notes:         str   = "",
    ) -> None:
        """
        Record one authentication attempt in the database.

        Parameters match the auth_attempts table columns.
        """
        ts = datetime.datetime.now().isoformat(timespec="seconds")

        with self._connect() as conn:
            conn.execute("""
                INSERT INTO auth_attempts
                    (timestamp, username, granted, confidence,
                     liveness_pass, spoof_score, glasses, mask_detected, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ts, username, int(granted), confidence,
                int(liveness_pass), spoof_score, glasses, int(mask_detected), notes
            ))

        # Update failed-streak counter for brute-force detection
        if granted:
            self._failed_streak = 0
        else:
            self._failed_streak += 1
            if self._failed_streak >= MAX_FAILED_BEFORE_LOCKOUT:
                self._lockout_until = (
                    datetime.datetime.now()
                    + datetime.timedelta(minutes=LOCKOUT_MINUTES)
                )
                print(f"[LogManager] ⚠ LOCKOUT triggered for {LOCKOUT_MINUTES} minutes")

        print(f"[LogManager] Logged: {username} | granted={granted} | conf={confidence:.2f}")

    def register_user(self, username: str, registered_by: str = "admin") -> None:
        """Record a new user registration event."""
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO registered_users
                    (username, registered_at, registered_by)
                VALUES (?, ?, ?)
            """, (username, ts, registered_by))

    # ─────────────────────────────────────────────────────────────────────
    # Reading / Queries
    # ─────────────────────────────────────────────────────────────────────

    def get_recent_attempts(self, n: int = 20) -> List[Dict]:
        """Return the N most recent authentication attempts."""
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT timestamp, username, granted, confidence, liveness_pass,
                       glasses, mask_detected, notes
                FROM auth_attempts
                ORDER BY id DESC
                LIMIT ?
            """, (n,)).fetchall()

        cols = ["timestamp", "username", "granted", "confidence",
                "liveness_pass", "glasses", "mask_detected", "notes"]
        return [dict(zip(cols, row)) for row in rows]

    def compute_far_frr(self) -> Dict[str, float]:
        """
        Compute system-level FAR and FRR from the logged attempts.

        Definitions
        -----------
        FAR  (False Acceptance Rate) = impostors_accepted / total_impostor_attempts
        FRR  (False Rejection Rate)  = genuine_rejected   / total_genuine_attempts

        Approximation used here:
          • Attempts where username == "Unknown" → treated as impostor attempts
          • All other attempts → treated as genuine attempts

        NOTE: This is a simplification.  A rigorous evaluation requires a
        labelled test set with ground-truth impostor / genuine labels.
        """
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT username, granted FROM auth_attempts
            """).fetchall()

        genuine_total    = 0
        genuine_rejected = 0
        impostor_total   = 0
        impostor_accepted = 0

        for username, granted in rows:
            if username == "Unknown":
                impostor_total += 1
                if granted:
                    impostor_accepted += 1
            else:
                genuine_total += 1
                if not granted:
                    genuine_rejected += 1

        far = (impostor_accepted / impostor_total)  if impostor_total  > 0 else 0.0
        frr = (genuine_rejected  / genuine_total)   if genuine_total   > 0 else 0.0

        return {
            "FAR":              far,
            "FRR":              frr,
            "genuine_total":    genuine_total,
            "genuine_rejected": genuine_rejected,
            "impostor_total":   impostor_total,
            "impostor_accepted":impostor_accepted,
        }

    def get_failed_streak(self) -> int:
        """Return the current consecutive-failure count."""
        return self._failed_streak

    def is_locked_out(self) -> bool:
        """Return True if the system is currently in lockout mode."""
        if self._lockout_until is None:
            return False
        if datetime.datetime.now() > self._lockout_until:
            self._lockout_until = None
            self._failed_streak = 0
            return False
        return True

    def lockout_remaining(self) -> int:
        """Return seconds remaining in lockout, or 0."""
        if not self.is_locked_out() or self._lockout_until is None:
            return 0
        delta = self._lockout_until - datetime.datetime.now()
        return max(0, int(delta.total_seconds()))

    # ─────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────

    @contextmanager
    def _connect(self):
        """Context manager: open connection, commit on success, rollback on error."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
