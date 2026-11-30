"""
db.py — PostgreSQL storage for enrolled employees and attendance records.

Attendance is SESSION-based: each check-in creates a NEW row rather than
reusing/overwriting a single row per employee per day. This allows an
employee to check in/out multiple times in a day (e.g. lunch break), with
every attempt preserved as its own row. An "open" session is a row with
check_in set and check_out still NULL.

Connections are pooled rather than opened fresh per query -- against a
remote Postgres (Supabase), each new connection pays a full TCP + TLS
handshake. FastAPI runs synchronous endpoints on a thread pool, so the
pool must be a ThreadedConnectionPool. Every query goes through the
_connection()/_cursor() context managers, which always return the
connection to the pool, roll back failed transactions, and discard
connections that the server has dropped.
"""
import logging
import os
import threading
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import psycopg2
import psycopg2.pool
from supabase import create_client

from clock import APP_TIMEZONE, local_now, local_today

logger = logging.getLogger(__name__)

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/attendance"
)

# psycopg2 pools keep at most DB_POOL_MIN idle connections; extra ones are
# closed when returned. Raise DB_POOL_MIN if you see many reconnects.
_POOL_MAX = int(os.environ.get("DB_POOL_MAX", "10"))
_pool = psycopg2.pool.ThreadedConnectionPool(
    int(os.environ.get("DB_POOL_MIN", "1")),
    _POOL_MAX,
    DATABASE_URL,
)

# psycopg2 raises PoolError immediately when every connection is in use,
# while FastAPI runs up to 40 requests at once. Make callers WAIT for a
# free connection instead (up to DB_POOL_TIMEOUT seconds).
_pool_slots = threading.BoundedSemaphore(_POOL_MAX)
_POOL_TIMEOUT = float(os.environ.get("DB_POOL_TIMEOUT", "30"))

_TIME_FORMAT = "%H:%M:%S"
DEFAULT_WORKING_DAYS = "0,1,2,3,4"


# ============================================================
# Connection helpers
# ============================================================

@contextmanager
def _connection(commit=False):
    """
    Borrow a pooled connection for one unit of work.

    Commits on success when commit=True, rolls back on any error, and
    always returns the connection. Connections broken by the server are
    closed instead of being handed to the next caller.
    """
    if not _pool_slots.acquire(timeout=_POOL_TIMEOUT):
        raise psycopg2.pool.PoolError(
            f"No database connection became free within {_POOL_TIMEOUT:.0f}s."
        )
    try:
        conn = _pool.getconn()
    except Exception:
        _pool_slots.release()
        raise

    broken = False
    try:
        yield conn
        if commit:
            conn.commit()
    except Exception as error:
        broken = conn.closed or isinstance(
            error, (psycopg2.OperationalError, psycopg2.InterfaceError)
        )
        if not conn.closed:
            try:
                conn.rollback()
            except psycopg2.Error:
                broken = True
        raise
    finally:
        try:
            _pool.putconn(conn, close=broken or bool(conn.closed))
        finally:
            _pool_slots.release()


@contextmanager
def _cursor(commit=False):
    with _connection(commit=commit) as conn:
        with conn.cursor() as cursor:
            yield cursor


def _query_df(sql, params=None):
    """Run a SELECT and return the rows as a DataFrame (same pool as everything else)."""
    with _cursor() as c:
        c.execute(sql, params)
        columns = [column.name for column in c.description]
        rows = c.fetchall()
    return pd.DataFrame(rows, columns=columns)


def _where(clauses):
    return f"WHERE {' AND '.join(clauses)}" if clauses else ""


def _like_term(text):
    """ILIKE pattern that matches `text` literally (escapes % and _)."""
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _elapsed_seconds(start_date, start_time, end_date, end_time):
    """Seconds between two (YYYY-MM-DD, HH:MM:SS) points, or None."""
    try:
        start = datetime.combine(
            date.fromisoformat(start_date),
            datetime.strptime(start_time, _TIME_FORMAT).time(),
        )
        end = datetime.combine(
            date.fromisoformat(end_date),
            datetime.strptime(end_time, _TIME_FORMAT).time(),
        )
    except (TypeError, ValueError):
        return None
    elapsed = int((end - start).total_seconds())
    return elapsed if elapsed >= 0 else None


# ============================================================
# Schema
# ============================================================

def init_db():
    with _cursor(commit=True) as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS employees (
                id SERIAL PRIMARY KEY,
                name TEXT NOT NULL,
                department TEXT,
                shift_start TEXT DEFAULT '09:00',
                shift_end TEXT DEFAULT '17:00',
                embedding BYTEA NOT NULL,
                enrolled_at TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id SERIAL PRIMARY KEY,
                employee_id INTEGER NOT NULL REFERENCES employees(id),
                date TEXT NOT NULL,
                check_in TEXT,
                check_out TEXT,
                status TEXT
            )
        """)
        # Which camera opened/closed each session (NULL for older rows).
        c.execute("ALTER TABLE attendance ADD COLUMN IF NOT EXISTS camera_in TEXT")
        c.execute("ALTER TABLE attendance ADD COLUMN IF NOT EXISTS camera_out TEXT")
        c.execute("CREATE INDEX IF NOT EXISTS attendance_date_idx ON attendance (date)")
        c.execute("CREATE INDEX IF NOT EXISTS attendance_employee_date_idx ON attendance (employee_id, date)")
        c.execute("""
            CREATE TABLE IF NOT EXISTS visitors (
                id SERIAL PRIMARY KEY,
                detected_at TEXT NOT NULL,
                date TEXT NOT NULL,
                camera TEXT DEFAULT 'main gate in',
                best_similarity REAL
            )
        """)
        c.execute("ALTER TABLE visitors ADD COLUMN IF NOT EXISTS photo_path TEXT")

        # One stored copy per uploaded image; every plate found in it points here.
        c.execute("""
            CREATE TABLE IF NOT EXISTS plate_images (
                id SERIAL PRIMARY KEY,
                image BYTEA NOT NULL,
                content_type TEXT NOT NULL DEFAULT 'image/jpeg',
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS plate_logs (
                id SERIAL PRIMARY KEY,
                plate TEXT NOT NULL,
                detected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                image BYTEA,
                image_content_type TEXT NOT NULL DEFAULT 'image/jpeg'
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS plate_logs_detected_at_idx ON plate_logs (detected_at DESC)")
        c.execute("CREATE INDEX IF NOT EXISTS plate_logs_plate_idx ON plate_logs (plate)")
        c.execute("ALTER TABLE plate_logs ADD COLUMN IF NOT EXISTS vehicle_type TEXT NOT NULL DEFAULT 'unknown'")
        c.execute("ALTER TABLE plate_logs ADD COLUMN IF NOT EXISTS plate_color TEXT NOT NULL DEFAULT 'unknown'")
        c.execute("ALTER TABLE plate_logs ADD COLUMN IF NOT EXISTS plate_type TEXT NOT NULL DEFAULT 'غير معروف'")
        c.execute("ALTER TABLE plate_logs ADD COLUMN IF NOT EXISTS plate_type_confidence REAL NOT NULL DEFAULT 0")
        c.execute("ALTER TABLE plate_logs ADD COLUMN IF NOT EXISTS image_id INTEGER REFERENCES plate_images(id)")
        # Older rows keep their own image; new rows use image_id instead.
        c.execute("ALTER TABLE plate_logs ALTER COLUMN image DROP NOT NULL")

        extra_visitor_cols = {
            "embedding": "BYTEA",
            "camera_in": "TEXT DEFAULT 'main gate in'",
            "camera_out": "TEXT",
            "check_in": "TEXT",
            "check_out": "TEXT",
            "full_name": "TEXT",
            "national_id": "TEXT",
            "national_id_photo_path": "TEXT",
            "address": "TEXT",
            "identity_verified": "BOOLEAN NOT NULL DEFAULT FALSE",
            "identity_updated_at": "TIMESTAMPTZ",
        }
        for col, coltype in extra_visitor_cols.items():
            c.execute(f"ALTER TABLE visitors ADD COLUMN IF NOT EXISTS {col} {coltype}")
        c.execute("""
            CREATE INDEX IF NOT EXISTS visitors_national_id_idx
            ON visitors (national_id)
            WHERE national_id IS NOT NULL
        """)
        c.execute("CREATE INDEX IF NOT EXISTS visitors_date_idx ON visitors (date)")
        c.execute("UPDATE visitors SET check_in = detected_at WHERE check_in IS NULL")

        extra_emp_cols = {
            "national_id": "TEXT",
            "job_title": "TEXT",
            "gender": "TEXT",
            "religion": "TEXT",
            "marital_status": "TEXT",
            "birth_date": "TEXT",
            "address": "TEXT",
            "employee_status": "TEXT DEFAULT 'whitelist'",
            "hire_date": "TEXT",
            "termination_date": "TEXT",
            "working_days": f"TEXT DEFAULT '{DEFAULT_WORKING_DAYS}'",
            "notes": "TEXT",
        }
        for col, coltype in extra_emp_cols.items():
            c.execute(f"ALTER TABLE employees ADD COLUMN IF NOT EXISTS {col} {coltype}")
        c.execute("""
            UPDATE employees
            SET hire_date = COALESCE(NULLIF(SUBSTRING(enrolled_at FROM 1 FOR 10), ''), CURRENT_DATE::TEXT)
            WHERE hire_date IS NULL
        """)


# ============================================================
# License plates
# ============================================================

def add_plate_logs(plates, image_bytes, image_content_type="image/jpeg"):
    """
    Store one log row per detected plate and return their generated IDs.

    The uploaded image is stored ONCE in plate_images and shared by every
    plate found in it. Plates whose text could not be read are still
    logged (as an empty plate) so every detected vehicle is recorded.
    """
    if not plates:
        return []

    ids = []
    with _cursor(commit=True) as c:
        c.execute(
            "INSERT INTO plate_images (image, content_type) VALUES (%s, %s) RETURNING id",
            (psycopg2.Binary(image_bytes), image_content_type),
        )
        image_id = c.fetchone()[0]
        for result in plates:
            c.execute(
                """INSERT INTO plate_logs
                   (plate, vehicle_type, plate_color, plate_type, plate_type_confidence,
                    image_id, image_content_type)
                   VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (
                    str(result.get("text") or "").strip(),
                    result.get("vehicle_type", "unknown"),
                    result.get("plate_color", "unknown"),
                    result.get("plate_type", "غير معروف"),
                    result.get("plate_type_confidence", 0.0),
                    image_id,
                    image_content_type,
                ),
            )
            ids.append(c.fetchone()[0])
    return ids


def get_plate_logs_df(start_date=None, end_date=None, search=None, vehicle_type=None, plate_type=None):
    # Dates are compared in the site timezone, the same one used for display.
    local_date = "(detected_at AT TIME ZONE %s)::date"
    clauses = []
    values = []
    if start_date:
        clauses.append(f"{local_date} >= %s::date")
        values.extend([APP_TIMEZONE, start_date])
    if end_date:
        clauses.append(f"{local_date} <= %s::date")
        values.extend([APP_TIMEZONE, end_date])
    if search:
        clauses.append("(plate ILIKE %s OR id::text ILIKE %s)")
        term = _like_term(search)
        values.extend([term, term])
    if vehicle_type:
        clauses.append("vehicle_type = %s")
        values.append(vehicle_type)
    if plate_type:
        clauses.append("plate_type = %s")
        values.append(plate_type)
    return _query_df(
        f"""SELECT id AS car_id, plate, vehicle_type, plate_color,
                   plate_type, plate_type_confidence,
                   (detected_at AT TIME ZONE %s)::date::text AS date,
                   TO_CHAR(detected_at AT TIME ZONE %s, 'HH24:MI:SS') AS entry_time
            FROM plate_logs {_where(clauses)} ORDER BY detected_at DESC, id DESC""",
        [APP_TIMEZONE, APP_TIMEZONE, *values],
    )


def get_plate_log_image(car_id):
    with _cursor() as c:
        c.execute(
            """SELECT COALESCE(pi.image, pl.image),
                      COALESCE(pi.content_type, pl.image_content_type)
               FROM plate_logs pl
               LEFT JOIN plate_images pi ON pi.id = pl.image_id
               WHERE pl.id=%s""",
            (car_id,),
        )
        row = c.fetchone()
    return (bytes(row[0]), row[1]) if row and row[0] is not None else None


# ============================================================
# Employees
# ============================================================

_EMPLOYEE_COLUMNS = (
    "id, name, department, shift_start, shift_end, embedding, "
    "national_id, job_title, gender, religion, marital_status, "
    "birth_date, address, employee_status, hire_date, termination_date, "
    "working_days, notes"
)


def _employee_from_row(r):
    return {
        "id": r[0], "name": r[1], "department": r[2],
        "shift_start": r[3], "shift_end": r[4],
        "embedding": np.frombuffer(bytes(r[5]), dtype=np.float32),
        "national_id": r[6], "job_title": r[7], "gender": r[8],
        "religion": r[9], "marital_status": r[10], "birth_date": r[11],
        "address": r[12], "employee_status": r[13], "hire_date": r[14],
        "termination_date": r[15], "working_days": r[16] or DEFAULT_WORKING_DAYS,
        "notes": r[17],
    }


def add_employee(name, department, embedding, shift_start="09:00", shift_end="17:00",
                  national_id=None, job_title=None, gender=None, religion=None,
                  marital_status=None, birth_date=None, address=None,
                  employee_status="whitelist", hire_date=None,
                  termination_date=None, working_days=DEFAULT_WORKING_DAYS, notes=None):
    """Insert an employee and return the new id."""
    with _cursor(commit=True) as c:
        c.execute(
            "INSERT INTO employees (name, department, shift_start, shift_end, embedding, enrolled_at, "
            "national_id, job_title, gender, religion, marital_status, birth_date, address, employee_status, "
            "hire_date, termination_date, working_days, notes) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (name, department, shift_start, shift_end,
             psycopg2.Binary(np.asarray(embedding, dtype=np.float32).tobytes()),
             local_now().isoformat(),
             national_id, job_title, gender, religion, marital_status, birth_date, address, employee_status,
             hire_date or local_today().isoformat(), termination_date, working_days, notes)
        )
        return c.fetchone()[0]


def update_employee_profile(employee_id, **fields):
    allowed = {"name", "department", "shift_start", "shift_end", "national_id", "job_title",
               "gender", "religion", "marital_status", "birth_date", "address", "employee_status",
               "hire_date", "termination_date", "working_days", "notes"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return
    set_clause = ", ".join(f"{k}=%s" for k in updates)
    with _cursor(commit=True) as c:
        c.execute(f"UPDATE employees SET {set_clause} WHERE id=%s", (*updates.values(), employee_id))


def get_all_employees():
    with _cursor() as c:
        c.execute(f"SELECT {_EMPLOYEE_COLUMNS} FROM employees ORDER BY id")
        rows = c.fetchall()
    return [_employee_from_row(r) for r in rows]


def get_employee(employee_id):
    """Return one employee, including the embedding for internal matching callers."""
    with _cursor() as c:
        c.execute(f"SELECT {_EMPLOYEE_COLUMNS} FROM employees WHERE id=%s", (employee_id,))
        row = c.fetchone()
    return _employee_from_row(row) if row else None


def delete_employee(employee_id):
    with _cursor(commit=True) as c:
        # attendance_audit is not created by this app, but some deployed
        # databases have it with a foreign key to employees; clear it first
        # when present so the delete does not fail.
        c.execute("SELECT to_regclass('public.attendance_audit')")
        if c.fetchone()[0] is not None:
            c.execute("DELETE FROM attendance_audit WHERE employee_id=%s", (employee_id,))
        c.execute("DELETE FROM attendance WHERE employee_id=%s", (employee_id,))
        c.execute("DELETE FROM employees WHERE id=%s", (employee_id,))


def is_employee_terminated(employee, day=None):
    """True when the employee's termination_date is before the given day."""
    value = employee.get("termination_date")
    if not value:
        return False
    try:
        return date.fromisoformat(value) < (day or local_today())
    except ValueError:
        return False


# ============================================================
# Attendance sessions
# ============================================================

def _fetch_open_session(c, employee_id, today):
    c.execute(
        "SELECT id, check_in FROM attendance "
        "WHERE employee_id=%s AND date=%s AND check_out IS NULL "
        "ORDER BY id DESC LIMIT 1",
        (employee_id, today)
    )
    return c.fetchone()


def get_open_session(employee_id):
    """
    Returns (session_id, check_in_time) for the most recent OPEN session
    today (check_in set, check_out still NULL) -- or (None, None) if the
    employee has no open session right now. An employee can have several
    CLOSED sessions today plus at most one OPEN one.
    """
    with _cursor() as c:
        row = _fetch_open_session(c, employee_id, local_today().isoformat())
    if row is None:
        return None, None
    return row[0], row[1]


def _lock_employee(c, employee_id):
    """
    Serialize check-in/out for one employee across threads AND processes
    (the API and each camera worker). The row lock is held until the
    surrounding transaction commits.
    """
    c.execute("SELECT 1 FROM employees WHERE id=%s FOR UPDATE", (employee_id,))
    return c.fetchone() is not None


def _arrival_status(shift_start, now, grace_minutes):
    shift_minutes = _time_to_minutes(shift_start)
    if shift_minutes is None:
        # Bad legacy data must not block attendance; punctuality is unknown.
        logger.warning("Invalid shift_start %r; recording 'present'.", shift_start)
        return "present"
    shift_dt = now.replace(hour=shift_minutes // 60, minute=shift_minutes % 60,
                           second=0, microsecond=0)
    return "on_time" if now <= shift_dt + timedelta(minutes=grace_minutes) else "late"


def log_check_in(employee_id, shift_start="09:00", grace_minutes=10, camera=None):
    """
    Starts a NEW session for today, as long as no session is currently
    open. Only the FIRST session of the day gets an on_time/late status
    computed against the shift start -- any later session that day
    (e.g. returning from lunch) gets status "returned" instead.

    Returns the status, or "already_checked_in" when a session is open.
    """
    now = local_now()
    today = now.date().isoformat()

    with _cursor(commit=True) as c:
        if not _lock_employee(c, employee_id):
            return "employee_not_found"

        if _fetch_open_session(c, employee_id, today) is not None:
            return "already_checked_in"

        c.execute(
            "SELECT COUNT(*) FROM attendance WHERE employee_id=%s AND date=%s",
            (employee_id, today)
        )
        sessions_today = c.fetchone()[0]
        status = (
            _arrival_status(shift_start, now, grace_minutes)
            if sessions_today == 0
            else "returned"
        )

        c.execute(
            "INSERT INTO attendance (employee_id, date, check_in, status, camera_in) "
            "VALUES (%s, %s, %s, %s, %s)",
            (employee_id, today, now.strftime(_TIME_FORMAT), status, camera)
        )
    return status


def log_check_out(employee_id, camera=None):
    """Closes the current open session, if one exists."""
    now = local_now()
    with _cursor(commit=True) as c:
        if not _lock_employee(c, employee_id):
            return "no_check_in_found"
        row = _fetch_open_session(c, employee_id, now.date().isoformat())
        if row is None:
            return "no_check_in_found"
        c.execute("UPDATE attendance SET check_out=%s, camera_out=%s WHERE id=%s",
                  (now.strftime(_TIME_FORMAT), camera, row[0]))
    return "checked_out"


def _session_seconds(start_time, end_time):
    """Return exact elapsed seconds between two same-day HH:MM:SS values."""
    if pd.isna(start_time) or pd.isna(end_time):
        return None

    start = datetime.strptime(start_time, _TIME_FORMAT)
    end = datetime.strptime(end_time, _TIME_FORMAT)
    elapsed = int((end - start).total_seconds())
    return elapsed if elapsed >= 0 else None


def _add_session_metrics(df):
    """
    Add working time and time spent outside between consecutive sessions.

    The outside interval belongs to the returned session: it starts at the
    previous session's check-out and ends at this session's check-in.
    Callers must pass complete employee-days (filtering by date, employee,
    department or name keeps whole days; filtering by status does not).
    """
    if df.empty:
        return df

    df = df.copy()

    df["work_seconds"] = df.apply(
        lambda row: _session_seconds(row["check_in"], row["check_out"]), axis=1
    )
    df["work_hours"] = df["work_seconds"].apply(
        lambda seconds: round(seconds / 3600, 2) if not pd.isna(seconds) else None
    )
    df["outside_minutes"] = np.nan
    df["outside_seconds"] = np.nan

    chronological = df.sort_values(
        ["employee_id", "date", "check_in", "attendance_id"],
        ascending=True,
        na_position="last",
    )

    for _, sessions in chronological.groupby(["employee_id", "date"], sort=False):
        previous_check_out = None

        for index, session in sessions.iterrows():
            if previous_check_out is not None:
                outside_seconds = _session_seconds(previous_check_out, session["check_in"])
                if outside_seconds is not None:
                    df.at[index, "outside_seconds"] = outside_seconds
                    df.at[index, "outside_minutes"] = outside_seconds / 60

            previous_check_out = (
                session["check_out"] if not pd.isna(session["check_out"]) else None
            )

    return df


def get_attendance_df(start_date=None, end_date=None, employee_id=None,
                      department=None, search=None):
    """
    Returns every attendance SESSION in the filters as its own row.

    Filtering happens in SQL so callers no longer load the whole table.
    All supported filters keep complete employee-days, so the outside-time
    metrics stay correct.
    """
    clauses = []
    values = []
    if start_date:
        clauses.append("a.date >= %s")
        values.append(start_date)
    if end_date:
        clauses.append("a.date <= %s")
        values.append(end_date)
    if employee_id is not None:
        clauses.append("a.employee_id = %s")
        values.append(employee_id)
    if department:
        clauses.append("e.department = %s")
        values.append(department)
    if search:
        clauses.append("e.name ILIKE %s")
        values.append(_like_term(search))

    df = _query_df(f"""
        SELECT a.id AS attendance_id, e.id AS employee_id, e.name, e.department, a.date,
               a.check_in, a.check_out, a.status, a.camera_in, a.camera_out
        FROM attendance a JOIN employees e ON a.employee_id = e.id
        {_where(clauses)}
        ORDER BY a.date DESC, a.check_in DESC
    """, values)

    return _add_session_metrics(df)


def get_employee_attendance_df(employee_id, start_date=None, end_date=None):
    return get_attendance_df(start_date, end_date, employee_id=employee_id)


def get_daily_hours_summary(start_date=None, end_date=None, department=None, search=None):
    """
    Groups attendance sessions by employee + date and sums work_hours
    across all that day's sessions. Days with no completed
    (check_in + check_out) session show None rather than 0, via min_count=1.
    """
    df = get_attendance_df(start_date, end_date, department=department, search=search)
    if df.empty:
        return df

    grouped = df.groupby(
        ["employee_id", "name", "department", "date"], as_index=False, dropna=False
    )[["work_hours", "work_seconds", "outside_minutes", "outside_seconds"]].sum(min_count=1)
    grouped = grouped.rename(columns={
        "work_hours": "total_work_hours",
        "work_seconds": "total_work_seconds",
        "outside_minutes": "total_outside_minutes",
        "outside_seconds": "total_outside_seconds",
    })
    return grouped.sort_values(["date", "name"], ascending=[False, True])


# ============================================================
# Schedules and employee insights
# ============================================================

def _parse_working_days(value):
    try:
        days = {int(day) for day in (value or DEFAULT_WORKING_DAYS).split(",")}
        return {day for day in days if 0 <= day <= 6}
    except (TypeError, ValueError):
        return {0, 1, 2, 3, 4}


def _scheduled_dates(employee, start, end):
    hire = date.fromisoformat(employee["hire_date"]) if employee.get("hire_date") else start
    termination = (
        date.fromisoformat(employee["termination_date"])
        if employee.get("termination_date") else end
    )
    first = max(start, hire)
    last = min(end, termination, local_today())
    if first > last:
        return []
    working_days = _parse_working_days(employee.get("working_days"))
    result = []
    current = first
    while current <= last:
        if current.weekday() in working_days:
            result.append(current)
        current += timedelta(days=1)
    return result


def _time_to_minutes(value):
    """Minutes since midnight for an HH:MM[:SS] string, or None if invalid."""
    if not value:
        return None
    try:
        parsed = datetime.strptime(str(value)[:5], "%H:%M")
    except ValueError:
        return None
    return parsed.hour * 60 + parsed.minute


def _employee_period_metrics(employee, start, end, attendance_df=None):
    if attendance_df is None:
        attendance_df = get_employee_attendance_df(employee["id"], start.isoformat(), end.isoformat())
    scheduled = _scheduled_dates(employee, start, end)
    scheduled_strings = {day.isoformat() for day in scheduled}
    attended_strings = set()
    if not attendance_df.empty:
        attended_strings = set(attendance_df[attendance_df["check_in"].notna()]["date"].tolist())
    scheduled_attended = scheduled_strings & attended_strings
    scheduled_count = len(scheduled_strings)
    return {
        "scheduled_days": scheduled_count,
        "present_days": len(attended_strings),
        "scheduled_present_days": len(scheduled_attended),
        "absent_days": len(scheduled_strings - attended_strings),
        "attendance_rate": round(len(scheduled_attended) / scheduled_count * 100, 1) if scheduled_count else 0,
    }


def _attendance_buckets(daily, period_of):
    """Group daily insight rows into periods (weeks or months) for the charts."""
    buckets = {}
    for item in daily:
        period = period_of(item["date"])
        bucket = buckets.setdefault(
            period,
            {"period": period, "on_time": 0, "present": 0, "absent": 0, "late": 0, "hours": 0},
        )
        if item["scheduled"]:
            if not item["present"]:
                bucket["absent"] += 1
            elif item["status"] in {"on_time", "late"}:
                bucket[item["status"]] += 1
            else:
                bucket["present"] += 1
        bucket["hours"] = round(bucket["hours"] + (item["work_hours"] or 0), 2)
    return list(buckets.values())


def _week_start(day_string):
    day_value = date.fromisoformat(day_string)
    return (day_value - timedelta(days=day_value.weekday())).isoformat()


def get_employee_insights(employee_id, start_date, end_date):
    employee = get_employee(employee_id)
    if employee is None:
        return None
    start = date.fromisoformat(start_date)
    end = min(date.fromisoformat(end_date), local_today())
    raw = get_employee_attendance_df(employee_id, start.isoformat(), end.isoformat())
    scheduled = _scheduled_dates(employee, start, end)
    scheduled_strings = {day.isoformat() for day in scheduled}

    sessions_by_date = {}
    if not raw.empty:
        for record in raw.astype(object).where(raw.notnull(), None).to_dict(orient="records"):
            sessions_by_date.setdefault(record["date"], []).append(record)

    shift_start_minutes = _time_to_minutes(employee.get("shift_start")) or 0
    shift_end_minutes = _time_to_minutes(employee.get("shift_end")) or shift_start_minutes
    expected_hours = max((shift_end_minutes - shift_start_minutes) / 60, 0)
    all_dates = sorted(scheduled_strings | set(sessions_by_date))
    daily = []
    on_time_days = 0
    late_days = 0
    total_hours = 0.0
    total_work_seconds = 0
    completed_days = 0
    missing_checkouts = 0
    total_outside_seconds = 0

    for day_string in all_dates:
        sessions = sorted(sessions_by_date.get(day_string, []), key=lambda row: row.get("check_in") or "")
        present = any(session.get("check_in") for session in sessions)
        completed_work_seconds = [session.get("work_seconds") for session in sessions if session.get("work_seconds") is not None]
        day_work_seconds = int(sum(float(seconds) for seconds in completed_work_seconds)) if completed_work_seconds else None
        day_hours = round(day_work_seconds / 3600, 2) if day_work_seconds is not None else None
        outside_intervals = [session.get("outside_seconds") for session in sessions if session.get("outside_seconds") is not None]
        day_outside_seconds = int(sum(float(seconds) for seconds in outside_intervals))
        first_in = next((session.get("check_in") for session in sessions if session.get("check_in")), None)
        checkouts = [session.get("check_out") for session in sessions if session.get("check_out")]
        last_out = max(checkouts) if checkouts else None
        missing = sum(1 for session in sessions if session.get("check_in") and not session.get("check_out"))
        first_status = next((session.get("status") for session in sessions if session.get("status") in {"on_time", "late"}), None)
        late_minutes = max((_time_to_minutes(first_in) or shift_start_minutes) - shift_start_minutes, 0) if first_in else 0
        early_minutes = max(shift_end_minutes - (_time_to_minutes(last_out) or shift_end_minutes), 0) if last_out else 0
        status = "absent" if day_string in scheduled_strings and not present else (first_status or ("present" if present else "not_scheduled"))
        flags = []
        if missing:
            flags.append("Missing check-out")
        if day_hours is not None and expected_hours and day_hours < expected_hours * 0.5:
            flags.append("Unusually short day")
        if late_minutes > 30:
            flags.append("More than 30 minutes late")
        if early_minutes > 60:
            flags.append("Left more than 1 hour early")
        if first_status == "on_time":
            on_time_days += 1
        elif first_status == "late":
            late_days += 1
        if day_hours is not None:
            total_hours += day_hours
            total_work_seconds += day_work_seconds
            completed_days += 1
        total_outside_seconds += day_outside_seconds
        missing_checkouts += missing
        daily.append({
            "date": day_string,
            "scheduled": day_string in scheduled_strings,
            "present": present,
            "status": status,
            "first_check_in": first_in,
            "last_check_out": last_out,
            "work_hours": day_hours,
            "work_seconds": day_work_seconds,
            "outside_minutes": day_outside_seconds / 60,
            "outside_seconds": day_outside_seconds,
            "expected_hours": round(expected_hours, 2),
            "late_minutes": late_minutes,
            "early_departure_minutes": early_minutes,
            "session_count": len(sessions),
            "missing_checkouts": missing,
            "flags": flags,
        })

    base_metrics = _employee_period_metrics(employee, start, end, raw)
    attended_scheduled = [item for item in daily if item["scheduled"] and item["present"]]
    scheduled_statuses = [item["status"] for item in daily if item["scheduled"]]

    streak = 0
    present_dates = {item["date"] for item in daily if item["present"]}
    for scheduled_day in reversed(scheduled):
        if scheduled_day.isoformat() not in present_dates:
            break
        streak += 1

    def average(key):
        if not attended_scheduled:
            return 0
        return round(sum(item[key] for item in attended_scheduled) / len(attended_scheduled), 1)

    summary = {
        **base_metrics,
        "on_time_days": on_time_days,
        "late_days": late_days,
        "total_work_hours": round(total_hours, 2),
        "total_work_seconds": total_work_seconds,
        "average_work_hours": round(total_hours / completed_days, 2) if completed_days else 0,
        "average_work_seconds": round(total_work_seconds / completed_days) if completed_days else 0,
        "total_outside_minutes": total_outside_seconds / 60,
        "total_outside_seconds": total_outside_seconds,
        "missing_checkouts": missing_checkouts,
        "attendance_streak": streak,
        "average_late_minutes": average("late_minutes"),
        "average_early_departure_minutes": average("early_departure_minutes"),
    }
    return {
        "period": {"start_date": start.isoformat(), "end_date": end.isoformat()},
        "summary": summary,
        "distribution": [
            {"name": "On time", "value": scheduled_statuses.count("on_time")},
            {"name": "Late", "value": scheduled_statuses.count("late")},
            {"name": "Present", "value": scheduled_statuses.count("present")},
            {"name": "Absent", "value": scheduled_statuses.count("absent")},
        ],
        "daily": daily,
        "weekly": _attendance_buckets(daily, _week_start),
        "monthly": _attendance_buckets(daily, lambda day_string: day_string[:7]),
    }


# ============================================================
# Live presence and dashboard counts
# ============================================================

def _is_employee_scheduled(employee, day):
    """Return whether an employee is expected to work on a given date."""
    try:
        hire_date = (
            date.fromisoformat(employee["hire_date"])
            if employee.get("hire_date")
            else None
        )
        termination_date = (
            date.fromisoformat(employee["termination_date"])
            if employee.get("termination_date")
            else None
        )
    except ValueError:
        hire_date = None
        termination_date = None

    if hire_date and day < hire_date:
        return False
    if termination_date and day > termination_date:
        return False
    return day.weekday() in _parse_working_days(employee.get("working_days"))


def _shift_has_ended(employee, now):
    try:
        shift_end = datetime.strptime(employee.get("shift_end") or "23:59", "%H:%M").time()
    except ValueError:
        shift_end = datetime.strptime("23:59", "%H:%M").time()
    return now.time() >= shift_end


def _employee_presence_record(employee, sessions, now):
    """Build the live-presence state for one employee."""
    scheduled = _is_employee_scheduled(employee, now.date())
    latest = sessions[-1] if sessions else None

    if latest and latest.get("check_in") and not latest.get("check_out"):
        presence = "inside"
    elif latest:
        presence = "checked_out" if _shift_has_ended(employee, now) else "outside"
    else:
        presence = "not_arrived" if scheduled else "off_schedule"

    return {
        "employee_id": employee["id"],
        "name": employee["name"],
        "department": employee.get("department"),
        "job_title": employee.get("job_title"),
        "shift_start": employee.get("shift_start"),
        "shift_end": employee.get("shift_end"),
        "scheduled_today": scheduled,
        "active": not is_employee_terminated(employee, now.date()),
        "presence": presence,
        "last_check_in": latest.get("check_in") if latest else None,
        "last_check_out": latest.get("check_out") if latest else None,
        "last_status": latest.get("status") if latest else None,
        "session_count": len(sessions),
    }


def get_live_presence():
    """
    Return current employee presence based on today's latest session.

    A closed session remains "outside" until the employee's configured
    shift end. After shift end it becomes "checked_out". A new returned
    session immediately moves the employee back to "inside".
    """
    now = local_now()
    today = now.date().isoformat()

    with _cursor() as c:
        c.execute(
            "SELECT id, name, department, job_title, shift_start, shift_end, "
            "hire_date, termination_date, working_days "
            "FROM employees ORDER BY name"
        )
        employee_rows = c.fetchall()
        c.execute(
            "SELECT id, employee_id, check_in, check_out, status "
            "FROM attendance WHERE date=%s "
            "ORDER BY employee_id, check_in, id",
            (today,),
        )
        rows = c.fetchall()

    keys = ("id", "name", "department", "job_title", "shift_start", "shift_end",
            "hire_date", "termination_date", "working_days")
    employees = [dict(zip(keys, row)) for row in employee_rows]

    sessions_by_employee = {}
    for row in rows:
        sessions_by_employee.setdefault(row[1], []).append({
            "attendance_id": row[0],
            "check_in": row[2],
            "check_out": row[3],
            "status": row[4],
        })

    records = [
        _employee_presence_record(employee, sessions_by_employee.get(employee["id"], []), now)
        for employee in employees
    ]
    state_order = {
        "inside": 0,
        "outside": 1,
        "not_arrived": 2,
        "checked_out": 3,
        "off_schedule": 4,
    }
    records.sort(key=lambda item: (state_order[item["presence"]], item["name"].lower()))
    counts = {
        state: sum(record["presence"] == state for record in records)
        for state in state_order
    }

    return {
        "generated_at": now.isoformat(timespec="seconds"),
        "counts": counts,
        "employees": records,
    }


def get_today_summary(presence=None):
    """
    Returns (total_employees, attended_today, absent_today).

    Derived from live presence so it agrees with the presence panel:
    total counts active (not terminated) employees, and absent counts only
    employees who were SCHEDULED today and have not arrived -- people who
    are off schedule or terminated are not absent.
    """
    presence = presence or get_live_presence()
    records = presence["employees"]
    total = sum(record["active"] for record in records)
    attended = sum(record["session_count"] > 0 for record in records)
    absent = presence["counts"]["not_arrived"]
    return total, attended, absent


# ============================================================
# Visitors
# ============================================================

def get_open_visitor_sessions():
    """
    Open visitor sessions that a face may be matched against.

    Only TODAY's sessions count. Visitors who left without passing the exit
    camera would otherwise stay "open" forever, and a new visitor could be
    matched to a stranger from days ago and never be logged.
    """
    with _cursor() as c:
        c.execute("""
            SELECT id, embedding, check_in, date
            FROM visitors
            WHERE check_in IS NOT NULL
              AND check_out IS NULL
              AND embedding IS NOT NULL
              AND date = %s
        """, (local_today().isoformat(),))
        rows = c.fetchall()
    return [
        {
            "id": row[0],
            "embedding": np.frombuffer(bytes(row[1]), dtype=np.float32),
            "check_in": row[2],
            "date": row[3],
        }
        for row in rows
    ]


def log_visitor_check_in(embedding, camera="main gate in", best_similarity=None, photo_path=None):
    """Create a visitor session and return its id."""
    now = local_now()
    now_text = now.strftime(_TIME_FORMAT)
    with _cursor(commit=True) as c:
        c.execute(
            "INSERT INTO visitors (detected_at, date, camera, camera_in, check_in, best_similarity, embedding, photo_path) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (now_text, now.date().isoformat(), camera, camera,
             now_text, best_similarity,
             psycopg2.Binary(np.asarray(embedding, dtype=np.float32).tobytes()),
             photo_path)
        )
        return c.fetchone()[0]


def log_visitor_check_out(session_id, camera="main gate out"):
    """
    Close an open visitor session and return its duration in minutes.

    Returns None when the session does not exist or is already closed (for
    example, when two exit scans race each other).
    """
    now = local_now()
    check_out_text = now.strftime(_TIME_FORMAT)
    with _cursor(commit=True) as c:
        c.execute(
            "UPDATE visitors SET check_out=%s, camera_out=%s "
            "WHERE id=%s AND check_out IS NULL AND check_in IS NOT NULL "
            "RETURNING date, check_in",
            (check_out_text, camera, session_id),
        )
        row = c.fetchone()
    if row is None:
        return None

    seconds = _elapsed_seconds(row[0], row[1], now.date().isoformat(), check_out_text)
    return (seconds or 0) / 60


def get_visitors_df(start_date=None, end_date=None):
    clauses = []
    values = []
    if start_date:
        clauses.append("date >= %s")
        values.append(start_date)
    if end_date:
        clauses.append("date <= %s")
        values.append(end_date)
    df = _query_df(
        "SELECT id, date, check_in, check_out, camera_in, camera_out, "
        "best_similarity, photo_path, national_id_photo_path, full_name, national_id, address, "
        "identity_verified, identity_updated_at::TEXT AS identity_updated_at "
        f"FROM visitors {_where(clauses)} ORDER BY date DESC, check_in DESC",
        values,
    )
    if not df.empty:
        seconds = df.apply(lambda row: _session_seconds(row["check_in"], row["check_out"]), axis=1)
        df["duration_seconds"] = seconds
        df["duration_minutes"] = seconds.apply(lambda value: None if pd.isna(value) else value / 60)
    return df


def get_visitor_counts():
    """Returns (visitors_today, visitors_all_time) without loading the table."""
    with _cursor() as c:
        c.execute(
            "SELECT COUNT(*) FILTER (WHERE date=%s), COUNT(*) FROM visitors",
            (local_today().isoformat(),),
        )
        today_count, total = c.fetchone()
    return today_count, total


def update_visitor_identity(
    visitor_id,
    full_name,
    national_id,
    address=None,
    identity_verified=True,
):
    """Attach receptionist-confirmed identity data to a visitor session."""
    with _cursor(commit=True) as c:
        c.execute(
            """
            UPDATE visitors
            SET full_name=%s,
                national_id=%s,
                address=%s,
                identity_verified=%s,
                identity_updated_at=CURRENT_TIMESTAMP
            WHERE id=%s
            RETURNING id, full_name, national_id, address,
                      identity_verified, identity_updated_at::TEXT
            """,
            (full_name, national_id, address, identity_verified, visitor_id),
        )
        row = c.fetchone()

    if row is None:
        return None

    keys = ("id", "full_name", "national_id", "address", "identity_verified", "identity_updated_at")
    return dict(zip(keys, row))


def get_visitor(visitor_id):
    """Return one visitor session, including full identity data for editing."""
    keys = (
        "id", "date", "check_in", "check_out", "camera_in", "camera_out",
        "best_similarity", "photo_path", "national_id_photo_path",
        "full_name", "national_id", "address", "identity_verified",
        "identity_updated_at",
    )
    with _cursor() as c:
        c.execute(
            """
            SELECT id, date, check_in, check_out, camera_in, camera_out,
                   best_similarity, photo_path, national_id_photo_path,
                   full_name, national_id,
                   address, identity_verified, identity_updated_at::TEXT
            FROM visitors
            WHERE id=%s
            """,
            (visitor_id,),
        )
        row = c.fetchone()
    return dict(zip(keys, row)) if row else None


# ============================================================
# Visitor photo storage (Supabase)
# ============================================================

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
_supabase = create_client(SUPABASE_URL, SUPABASE_KEY) if SUPABASE_URL and SUPABASE_KEY else None

VISITOR_PHOTOS_BUCKET = "visitor-photos"


def upload_visitor_photo(
    image_bytes: bytes,
    session_id_hint: str,
    content_type: str = "image/jpeg",
) -> str | None:
    if _supabase is None:
        return None

    extension = ".png" if content_type.lower() == "image/png" else ".jpg"
    storage_content_type = "image/png" if extension == ".png" else "image/jpeg"
    now = local_now()
    path = (
        f"{now.date().isoformat()}/{session_id_hint}_"
        f"{now.strftime('%H%M%S%f')}_{uuid.uuid4().hex[:8]}"
        f"{extension}"
    )
    _supabase.storage.from_(VISITOR_PHOTOS_BUCKET).upload(
        path,
        image_bytes,
        {"content-type": storage_content_type},
    )
    return path


def _delete_visitor_photo(photo_path: str | None):
    """Best-effort removal for a visitor photo that is no longer referenced."""
    if _supabase is None or not photo_path:
        return

    try:
        _supabase.storage.from_(VISITOR_PHOTOS_BUCKET).remove([photo_path])
    except Exception as error:
        # A stale object should not undo a successful database update.
        logger.warning("Could not remove replaced visitor photo: %s", type(error).__name__)


def replace_visitor_national_id_photo(
    visitor_id: int,
    image_bytes: bytes,
    content_type: str,
) -> str | None:
    """Upload an ID scan without replacing the visitor's camera photo."""
    if _supabase is None:
        return None

    new_photo_path = upload_visitor_photo(
        image_bytes,
        session_id_hint=f"visitor_{visitor_id}_national_id",
        content_type=content_type,
    )

    if not new_photo_path:
        return None

    try:
        with _cursor(commit=True) as c:
            c.execute(
                "SELECT national_id_photo_path FROM visitors WHERE id=%s FOR UPDATE",
                (visitor_id,),
            )
            existing = c.fetchone()
            if existing is not None:
                c.execute(
                    "UPDATE visitors SET national_id_photo_path=%s WHERE id=%s",
                    (new_photo_path, visitor_id),
                )
    except Exception:
        _delete_visitor_photo(new_photo_path)
        raise

    if existing is None:
        _delete_visitor_photo(new_photo_path)
        return None

    previous_photo_path = existing[0]
    if previous_photo_path != new_photo_path:
        _delete_visitor_photo(previous_photo_path)

    return new_photo_path


def _visitor_column(visitor_id, column):
    with _cursor() as c:
        c.execute(f"SELECT {column} FROM visitors WHERE id=%s", (visitor_id,))
        row = c.fetchone()
    return row[0] if row else None


def get_visitor_national_id_photo_path(visitor_id):
    return _visitor_column(visitor_id, "national_id_photo_path")


def get_visitor_photo_path(visitor_id):
    return _visitor_column(visitor_id, "photo_path")


def get_visitor_photo_url(photo_path, expires_in=60):
    if _supabase is None:
        return None
    signed = _supabase.storage.from_(VISITOR_PHOTOS_BUCKET).create_signed_url(photo_path, expires_in)
    return signed.get("signedURL") or signed.get("signedUrl")
