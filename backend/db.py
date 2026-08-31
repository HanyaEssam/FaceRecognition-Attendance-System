"""
db.py — PostgreSQL storage for enrolled employees and attendance records.

Attendance is now SESSION-based: each check-in creates a NEW row rather
than reusing/overwriting a single row per employee per day. This allows
an employee to check in/out multiple times in a day (e.g. lunch break),
with every attempt preserved as its own row instead of being overwritten.
An "open" session is a row with check_in set and check_out still NULL.

Connections are pooled (psycopg2.pool.SimpleConnectionPool) rather than
opened fresh per query -- against a remote Postgres (Supabase), each new
connection pays a full TCP + TLS handshake, which adds up fast when a
single check-in request can trigger 3-4 separate queries. Pooling reuses
already-open connections instead.
"""
import os
import uuid
import psycopg2
import psycopg2.pool
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from datetime import datetime, date, timedelta
from supabase import create_client

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/attendance"
)

_engine = create_engine(DATABASE_URL)

# minconn=1, maxconn=10 -- 10 is comfortably above what a single-process
# Railway deployment will need concurrently; raise it only if you move to
# multiple worker processes.
_pool = psycopg2.pool.SimpleConnectionPool(1, 10, DATABASE_URL)


def get_conn():
    return _pool.getconn()


def release_conn(conn):
    """Returns a connection to the pool instead of closing the socket."""
    _pool.putconn(conn)


def init_db():
    conn = get_conn()
    c = conn.cursor()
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
    c.execute("""
        CREATE TABLE IF NOT EXISTS plate_logs (
            id SERIAL PRIMARY KEY,
            plate TEXT NOT NULL,
            detected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            image BYTEA NOT NULL,
            image_content_type TEXT NOT NULL DEFAULT 'image/jpeg'
        )
    """)
    c.execute("CREATE INDEX IF NOT EXISTS plate_logs_detected_at_idx ON plate_logs (detected_at DESC)")
    c.execute("CREATE INDEX IF NOT EXISTS plate_logs_plate_idx ON plate_logs (plate)")
    c.execute("ALTER TABLE plate_logs ADD COLUMN IF NOT EXISTS vehicle_type TEXT NOT NULL DEFAULT 'unknown'")
    c.execute("ALTER TABLE plate_logs ADD COLUMN IF NOT EXISTS plate_color TEXT NOT NULL DEFAULT 'unknown'")
    c.execute("ALTER TABLE plate_logs ADD COLUMN IF NOT EXISTS plate_type TEXT NOT NULL DEFAULT 'غير معروف'")
    c.execute("ALTER TABLE plate_logs ADD COLUMN IF NOT EXISTS plate_type_confidence REAL NOT NULL DEFAULT 0")
    conn.commit()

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
    conn.commit()
    c.execute("UPDATE visitors SET check_in = detected_at WHERE check_in IS NULL")
    conn.commit()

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
        "working_days": "TEXT DEFAULT '0,1,2,3,4'",
        "notes": "TEXT",
    }
    for col, coltype in extra_emp_cols.items():
        c.execute(f"ALTER TABLE employees ADD COLUMN IF NOT EXISTS {col} {coltype}")
    c.execute("""
        UPDATE employees
        SET hire_date = COALESCE(NULLIF(SUBSTRING(enrolled_at FROM 1 FOR 10), ''), CURRENT_DATE::TEXT)
        WHERE hire_date IS NULL
    """)
    conn.commit()

    c.close()
    release_conn(conn)


def add_plate_logs(plates, image_bytes, image_content_type="image/jpeg"):
    """Store one log row per detected plate and return their generated IDs."""
    detected_plates = [str(plate.get("text") or "").strip() for plate in plates]
    if not detected_plates:
        return []

    conn = get_conn()
    c = conn.cursor()
    ids = []
    try:
        for plate, result in zip(detected_plates, plates):
            c.execute(
                """INSERT INTO plate_logs
                   (plate, vehicle_type, plate_color, plate_type, plate_type_confidence, image, image_content_type)
                   VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (
                    plate, result.get("vehicle_type", "unknown"),
                    result.get("plate_color", "unknown"), result.get("plate_type", "غير معروف"),
                    result.get("plate_type_confidence", 0.0), psycopg2.Binary(image_bytes), image_content_type,
                ),
            )
            ids.append(c.fetchone()[0])
        conn.commit()
        return ids
    except Exception:
        conn.rollback()
        raise
    finally:
        c.close()
        release_conn(conn)


def get_plate_logs_df(start_date=None, end_date=None, search=None, vehicle_type=None, plate_type=None):
    clauses = []
    values = []
    if start_date:
        clauses.append("detected_at::date >= %s::date")
        values.append(start_date)
    if end_date:
        clauses.append("detected_at::date <= %s::date")
        values.append(end_date)
    if search:
        clauses.append("(plate ILIKE %s OR id::text ILIKE %s)")
        term = f"%{search}%"
        values.extend([term, term])
    if vehicle_type:
        clauses.append("vehicle_type = %s")
        values.append(vehicle_type)
    if plate_type:
        clauses.append("plate_type = %s")
        values.append(plate_type)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    conn = get_conn()
    try:
        return pd.read_sql_query(
            f"""SELECT id AS car_id, plate, vehicle_type, plate_color,
                       plate_type, plate_type_confidence,
                       (detected_at AT TIME ZONE 'Africa/Cairo')::date::text AS date,
                       TO_CHAR(detected_at AT TIME ZONE 'Africa/Cairo', 'HH24:MI:SS') AS entry_time
                FROM plate_logs {where} ORDER BY detected_at DESC, id DESC""",
            conn,
            params=values,
        )
    finally:
        release_conn(conn)


def get_plate_log_image(car_id):
    conn = get_conn()
    c = conn.cursor()
    try:
        c.execute("SELECT image, image_content_type FROM plate_logs WHERE id=%s", (car_id,))
        row = c.fetchone()
        return (bytes(row[0]), row[1]) if row else None
    finally:
        c.close()
        release_conn(conn)


def add_employee(name, department, embedding, shift_start="09:00", shift_end="17:00",
                  national_id=None, job_title=None, gender=None, religion=None,
                  marital_status=None, birth_date=None, address=None,
                  employee_status="whitelist", hire_date=None,
                  termination_date=None, working_days="0,1,2,3,4", notes=None):
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "INSERT INTO employees (name, department, shift_start, shift_end, embedding, enrolled_at, "
        "national_id, job_title, gender, religion, marital_status, birth_date, address, employee_status, "
        "hire_date, termination_date, working_days, notes) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (name, department, shift_start, shift_end,
         psycopg2.Binary(np.asarray(embedding, dtype=np.float32).tobytes()),
         datetime.now().isoformat(),
         national_id, job_title, gender, religion, marital_status, birth_date, address, employee_status,
         hire_date or date.today().isoformat(), termination_date, working_days, notes)
    )
    conn.commit()
    c.close()
    release_conn(conn)


def update_employee_profile(employee_id, **fields):
    allowed = {"name", "department", "shift_start", "shift_end", "national_id", "job_title",
               "gender", "religion", "marital_status", "birth_date", "address", "employee_status",
               "hire_date", "termination_date", "working_days", "notes"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return
    conn = get_conn()
    c = conn.cursor()
    set_clause = ", ".join(f"{k}=%s" for k in updates)
    c.execute(f"UPDATE employees SET {set_clause} WHERE id=%s", (*updates.values(), employee_id))
    conn.commit()
    c.close()
    release_conn(conn)


def get_all_employees():
    conn = get_conn()
    c = conn.cursor()
    c.execute("""SELECT id, name, department, shift_start, shift_end, embedding,
                        national_id, job_title, gender, religion, marital_status,
                        birth_date, address, employee_status, hire_date, termination_date,
                        working_days, notes
                 FROM employees""")
    rows = c.fetchall()
    c.close()
    release_conn(conn)
    employees = []
    for r in rows:
        emb = np.frombuffer(bytes(r[5]), dtype=np.float32)
        employees.append({
            "id": r[0], "name": r[1], "department": r[2],
            "shift_start": r[3], "shift_end": r[4], "embedding": emb,
            "national_id": r[6], "job_title": r[7], "gender": r[8],
            "religion": r[9], "marital_status": r[10], "birth_date": r[11],
            "address": r[12], "employee_status": r[13], "hire_date": r[14],
            "termination_date": r[15], "working_days": r[16] or "0,1,2,3,4",
            "notes": r[17],
        })
    return employees


def get_employee(employee_id):
    """Return one employee, including the embedding for internal matching callers."""
    return next((employee for employee in get_all_employees() if employee["id"] == employee_id), None)


def get_employee_attendance_df(employee_id, start_date=None, end_date=None):
    df = get_attendance_df()
    if df.empty:
        return df
    df = df[df["employee_id"] == employee_id]
    if start_date:
        df = df[df["date"] >= start_date]
    if end_date:
        df = df[df["date"] <= end_date]
    return df


def get_open_session(employee_id):
    """
    Returns (session_id, check_in_time) for the most recent OPEN session
    today (check_in set, check_out still NULL) -- or (None, None) if the
    employee has no open session right now. This replaces the old
    "one row per employee per day" model: an employee can have several
    CLOSED sessions today plus at most one OPEN one.
    """
    today = date.today().isoformat()
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "SELECT id, check_in FROM attendance "
        "WHERE employee_id=%s AND date=%s AND check_out IS NULL "
        "ORDER BY id DESC LIMIT 1",
        (employee_id, today)
    )
    row = c.fetchone()
    c.close()
    release_conn(conn)
    if row is None:
        return None, None
    return row[0], row[1]


def get_today_status(employee_id):
    """
    Public wrapper, kept for compatibility with existing kiosk logic.
    Returns (check_in_str_or_None, check_out_str_or_None) describing the
    CURRENT open session only. check_out is always None here by
    definition (a session with check_out set is closed, not open) --
    kiosk logic that checks "if check_out_time is not None" simply never
    triggers anymore, which is intentional now that multiple sessions
    per day are allowed.
    """
    _, check_in_time = get_open_session(employee_id)
    return check_in_time, None


def log_check_in(employee_id, shift_start="09:00", grace_minutes=10):
    """
    Starts a NEW session for today, as long as no session is currently
    open. Only the FIRST session of the day gets an on_time/late status
    computed against the shift start -- any later session that day
    (e.g. returning from lunch) gets status "returned" instead, since
    comparing a midday re-entry against the morning shift start doesn't
    mean anything.
    """
    today = date.today().isoformat()
    now = datetime.now()

    open_session_id, _ = get_open_session(employee_id)
    if open_session_id is not None:
        return "already_checked_in"

    conn = get_conn()
    c = conn.cursor()

    c.execute(
        "SELECT COUNT(*) FROM attendance WHERE employee_id=%s AND date=%s",
        (employee_id, today)
    )
    sessions_today = c.fetchone()[0]

    if sessions_today == 0:
        sh, sm = map(int, shift_start.split(":"))
        shift_dt = now.replace(hour=sh, minute=sm, second=0, microsecond=0)
        late_cutoff = shift_dt.timestamp() + grace_minutes * 60
        status = "on_time" if now.timestamp() <= late_cutoff else "late"
    else:
        status = "returned"

    c.execute(
        "INSERT INTO attendance (employee_id, date, check_in, status) VALUES (%s, %s, %s, %s)",
        (employee_id, today, now.strftime("%H:%M:%S"), status)
    )
    conn.commit()
    c.close()
    release_conn(conn)
    return status


def log_check_out(employee_id):
    """Closes the current open session, if one exists."""
    now = datetime.now()
    open_session_id, _ = get_open_session(employee_id)
    if open_session_id is None:
        return "no_check_in_found"
    conn = get_conn()
    c = conn.cursor()
    c.execute("UPDATE attendance SET check_out=%s WHERE id=%s",
              (now.strftime("%H:%M:%S"), open_session_id))
    conn.commit()
    c.close()
    release_conn(conn)
    return "checked_out"


def _session_seconds(start_time, end_time):
    """Return exact elapsed seconds between two same-day HH:MM:SS values."""
    if pd.isna(start_time) or pd.isna(end_time):
        return None

    fmt = "%H:%M:%S"
    start = datetime.strptime(start_time, fmt)
    end = datetime.strptime(end_time, fmt)
    elapsed = int((end - start).total_seconds())
    return elapsed if elapsed >= 0 else None


def _add_session_metrics(df):
    """
    Add working time and time spent outside between consecutive sessions.

    The outside interval belongs to the returned session: it starts at the
    previous session's check-out and ends at this session's check-in.
    """
    if df.empty:
        return df

    df = df.copy()

    def work_seconds(row):
        return _session_seconds(row["check_in"], row["check_out"])

    df["work_seconds"] = df.apply(work_seconds, axis=1)
    df["work_hours"] = df["work_seconds"].apply(
        lambda seconds: round(seconds / 3600, 2)
        if not pd.isna(seconds)
        else None
    )
    df["outside_minutes"] = np.nan
    df["outside_seconds"] = np.nan

    chronological = df.sort_values(
        ["employee_id", "date", "check_in", "attendance_id"],
        ascending=True,
        na_position="last",
    )

    for _, sessions in chronological.groupby(
        ["employee_id", "date"],
        sort=False,
    ):
        previous_check_out = None

        for index, session in sessions.iterrows():
            if previous_check_out is not None:
                outside_seconds = _session_seconds(
                    previous_check_out,
                    session["check_in"],
                )
                if outside_seconds is not None:
                    df.at[index, "outside_seconds"] = outside_seconds
                    df.at[index, "outside_minutes"] = outside_seconds / 60

            previous_check_out = (
                session["check_out"]
                if not pd.isna(session["check_out"])
                else None
            )

    return df


def get_attendance_df():
    """
    Returns every attendance SESSION as its own row (no longer collapsed
    to one row per employee per day). With the new log_check_in behavior,
    a day with multiple check-in/out cycles now naturally produces
    multiple rows here.
    """
    df = pd.read_sql_query("""
        SELECT a.id AS attendance_id, e.id AS employee_id, e.name, e.department, a.date,
               a.check_in, a.check_out, a.status
        FROM attendance a JOIN employees e ON a.employee_id = e.id
        ORDER BY a.date DESC, a.check_in DESC
    """, _engine)

    return _add_session_metrics(df)


def get_daily_hours_summary(start_date=None, end_date=None):
    """
    Groups attendance sessions by employee + date and sums work_hours
    across all that day's sessions -- feeds the new summary table above
    the raw logs table. Days with no completed (check_in + check_out)
    session show None rather than 0, via min_count=1.
    """
    df = get_attendance_df()
    if df.empty:
        return df
    if start_date:
        df = df[df["date"] >= start_date]
    if end_date:
        df = df[df["date"] <= end_date]
    if df.empty:
        return df

    grouped = df.groupby(
        ["employee_id", "name", "department", "date"], as_index=False
    )[["work_hours", "work_seconds", "outside_minutes", "outside_seconds"]].sum(min_count=1)
    grouped = grouped.rename(columns={
        "work_hours": "total_work_hours",
        "work_seconds": "total_work_seconds",
        "outside_minutes": "total_outside_minutes",
        "outside_seconds": "total_outside_seconds",
    })
    grouped = grouped.sort_values(["date", "name"], ascending=[False, True])
    return grouped


def _parse_working_days(value):
    try:
        days = {int(day) for day in (value or "0,1,2,3,4").split(",")}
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
    last = min(end, termination, date.today())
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
    if not value:
        return None
    parsed = datetime.strptime(value[:5], "%H:%M")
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


def get_employee_insights(employee_id, start_date, end_date):
    employee = get_employee(employee_id)
    if employee is None:
        return None
    start = date.fromisoformat(start_date)
    end = min(date.fromisoformat(end_date), date.today())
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
        day_outside_minutes = day_outside_seconds / 60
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
            "outside_minutes": day_outside_minutes,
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

    buckets = {}
    for item in daily:
        day_value = date.fromisoformat(item["date"])
        week_start = (day_value - timedelta(days=day_value.weekday())).isoformat()
        bucket = buckets.setdefault(week_start, {"period": week_start, "on_time": 0, "present": 0, "absent": 0, "late": 0, "hours": 0})
        if item["scheduled"]:
            if item["present"]:
                bucket["late" if item["status"] == "late" else ("on_time" if item["status"] == "on_time" else "present")] += 1
            else:
                bucket["absent"] += 1
        bucket["hours"] = round(bucket["hours"] + (item["work_hours"] or 0), 2)

    months = {}
    for item in daily:
        month_key = item["date"][:7]
        bucket = months.setdefault(month_key, {"period": month_key, "on_time": 0, "present": 0, "absent": 0, "late": 0, "hours": 0})
        if item["scheduled"]:
            if item["present"]:
                bucket["late" if item["status"] == "late" else ("on_time" if item["status"] == "on_time" else "present")] += 1
            else:
                bucket["absent"] += 1
        bucket["hours"] = round(bucket["hours"] + (item["work_hours"] or 0), 2)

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
        "average_late_minutes": round(sum(item["late_minutes"] for item in attended_scheduled) / len(attended_scheduled), 1) if attended_scheduled else 0,
        "average_early_departure_minutes": round(sum(item["early_departure_minutes"] for item in attended_scheduled) / len(attended_scheduled), 1) if attended_scheduled else 0,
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
        "weekly": list(buckets.values()),
        "monthly": list(months.values()),
    }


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
    now = datetime.now()
    today = now.date().isoformat()

    conn = get_conn()
    c = conn.cursor()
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
    c.close()
    release_conn(conn)

    employees = [
        {
            "id": row[0],
            "name": row[1],
            "department": row[2],
            "job_title": row[3],
            "shift_start": row[4],
            "shift_end": row[5],
            "hire_date": row[6],
            "termination_date": row[7],
            "working_days": row[8],
        }
        for row in employee_rows
    ]
    sessions_by_employee = {}
    for row in rows:
        sessions_by_employee.setdefault(row[1], []).append({
            "attendance_id": row[0],
            "check_in": row[2],
            "check_out": row[3],
            "status": row[4],
        })

    records = [
        _employee_presence_record(
            employee,
            sessions_by_employee.get(employee["id"], []),
            now,
        )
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


def get_today_summary():
    """Returns (total_employees, attended_today, absent_today)."""
    today = date.today().isoformat()
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM employees")
    total = c.fetchone()[0]
    c.execute(
        "SELECT COUNT(DISTINCT employee_id) FROM attendance WHERE date=%s AND check_in IS NOT NULL",
        (today,)
    )
    attended = c.fetchone()[0]
    c.close()
    release_conn(conn)
    return total, attended, max(total - attended, 0)


def delete_employee(employee_id):
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT to_regclass('public.attendance_audit')")
    if c.fetchone()[0] is not None:
        c.execute("DELETE FROM attendance_audit WHERE employee_id=%s", (employee_id,))
    c.execute("DELETE FROM attendance WHERE employee_id=%s", (employee_id,))
    c.execute("DELETE FROM employees WHERE id=%s", (employee_id,))
    conn.commit()
    c.close()
    release_conn(conn)


def get_open_visitor_sessions():
    conn = get_conn()
    c = conn.cursor()
    c.execute("""
        SELECT id, embedding, check_in
        FROM visitors
        WHERE check_in IS NOT NULL
          AND check_out IS NULL
          AND embedding IS NOT NULL
    """)
    rows = c.fetchall()
    c.close()
    release_conn(conn)
    return [
        {"id": row[0], "embedding": np.frombuffer(bytes(row[1]), dtype=np.float32), "check_in": row[2]}
        for row in rows
    ]


def log_visitor_check_in(embedding, camera="main gate in", best_similarity=None, photo_path=None):
    now = datetime.now()
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "INSERT INTO visitors (detected_at, date, camera, camera_in, check_in, best_similarity, embedding, photo_path) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
        (now.strftime("%H:%M:%S"), date.today().isoformat(), camera, camera,
         now.strftime("%H:%M:%S"), best_similarity,
         psycopg2.Binary(np.asarray(embedding, dtype=np.float32).tobytes()),
         photo_path)
    )
    conn.commit()
    c.close()
    release_conn(conn)


def log_visitor_check_out(session_id, camera="main gate out"):
    now = datetime.now()
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT check_in FROM visitors WHERE id=%s", (session_id,))
    row = c.fetchone()
    if row is None or row[0] is None:
        c.close()
        release_conn(conn)
        return None

    check_in_time = datetime.strptime(row[0], "%H:%M:%S")
    check_out_text = now.strftime("%H:%M:%S")
    check_out_time = datetime.strptime(check_out_text, "%H:%M:%S")
    duration_seconds = int((check_out_time - check_in_time).total_seconds())
    duration_minutes = duration_seconds / 60

    c.execute("UPDATE visitors SET check_out=%s, camera_out=%s WHERE id=%s",
              (check_out_text, camera, session_id))
    conn.commit()
    c.close()
    release_conn(conn)
    return duration_minutes


def get_visitors_df():
    df = pd.read_sql_query(
        "SELECT id, date, check_in, check_out, camera_in, camera_out, "
        "best_similarity, photo_path, national_id_photo_path, full_name, national_id, address, "
        "identity_verified, identity_updated_at::TEXT AS identity_updated_at "
        "FROM visitors ORDER BY date DESC, check_in DESC", _engine
    )
    if not df.empty:
        def duration(row):
            if pd.isna(row["check_in"]) or pd.isna(row["check_out"]):
                return None, None
            fmt = "%H:%M:%S"
            t_in = datetime.strptime(row["check_in"], fmt)
            t_out = datetime.strptime(row["check_out"], fmt)
            seconds = int((t_out - t_in).total_seconds())
            if seconds < 0:
                return None, None
            return seconds, seconds / 60
        durations = df.apply(duration, axis=1)
        df["duration_seconds"] = durations.apply(lambda value: value[0])
        df["duration_minutes"] = durations.apply(lambda value: value[1])
    return df


def update_visitor_identity(
    visitor_id,
    full_name,
    national_id,
    address=None,
    identity_verified=True,
):
    """Attach receptionist-confirmed identity data to a visitor session."""
    conn = get_conn()
    c = conn.cursor()
    try:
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
            (
                full_name,
                national_id,
                address,
                identity_verified,
                visitor_id,
            ),
        )
        row = c.fetchone()
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        c.close()
        release_conn(conn)

    if row is None:
        return None

    return {
        "id": row[0],
        "full_name": row[1],
        "national_id": row[2],
        "address": row[3],
        "identity_verified": row[4],
        "identity_updated_at": row[5],
    }


def get_visitor_by_national_id(national_id):
    """Return the most recent visitor session matching a National ID."""
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        """
        SELECT id, full_name, national_id, address, identity_verified,
               identity_updated_at::TEXT, date, check_in, check_out
        FROM visitors
        WHERE national_id=%s
        ORDER BY date DESC, check_in DESC, id DESC
        LIMIT 1
        """,
        (national_id,),
    )
    row = c.fetchone()
    c.close()
    release_conn(conn)

    if row is None:
        return None

    return {
        "id": row[0],
        "full_name": row[1],
        "national_id": row[2],
        "address": row[3],
        "identity_verified": row[4],
        "identity_updated_at": row[5],
        "date": row[6],
        "check_in": row[7],
        "check_out": row[8],
    }


def get_visitor(visitor_id):
    """Return one visitor session, including full identity data for editing."""
    conn = get_conn()
    c = conn.cursor()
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
    c.close()
    release_conn(conn)

    if row is None:
        return None

    keys = (
        "id",
        "date",
        "check_in",
        "check_out",
        "camera_in",
        "camera_out",
        "best_similarity",
        "photo_path",
        "national_id_photo_path",
        "full_name",
        "national_id",
        "address",
        "identity_verified",
        "identity_updated_at",
    )
    return dict(zip(keys, row))


def get_visitor_count_today():
    conn = get_conn()
    c = conn.cursor()
    today = date.today().isoformat()
    c.execute("SELECT COUNT(*) FROM visitors WHERE date=%s", (today,))
    count = c.fetchone()[0]
    c.close()
    release_conn(conn)
    return count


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

    normalized_content_type = content_type.lower()
    extension = ".png" if normalized_content_type == "image/png" else ".jpg"
    storage_content_type = (
        "image/png" if extension == ".png" else "image/jpeg"
    )
    path = (
        f"{date.today().isoformat()}/{session_id_hint}_"
        f"{datetime.now().strftime('%H%M%S%f')}_{uuid.uuid4().hex[:8]}"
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
        print("Could not remove replaced visitor photo:", type(error).__name__)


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

    conn = get_conn()
    c = conn.cursor()
    previous_photo_path = None

    try:
        c.execute(
            "SELECT national_id_photo_path FROM visitors WHERE id=%s FOR UPDATE",
            (visitor_id,),
        )
        existing = c.fetchone()

        if existing is None:
            conn.rollback()
            _delete_visitor_photo(new_photo_path)
            return None

        previous_photo_path = existing[0]
        c.execute(
            """
            UPDATE visitors
            SET national_id_photo_path=%s
            WHERE id=%s
            """,
            (new_photo_path, visitor_id),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        _delete_visitor_photo(new_photo_path)
        raise
    finally:
        c.close()
        release_conn(conn)

    if previous_photo_path != new_photo_path:
        _delete_visitor_photo(previous_photo_path)

    return new_photo_path


def get_visitor_national_id_photo_path(visitor_id):
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "SELECT national_id_photo_path FROM visitors WHERE id=%s",
        (visitor_id,),
    )
    row = c.fetchone()
    c.close()
    release_conn(conn)
    return row[0] if row else None


def get_visitor_photo_path(visitor_id):
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT photo_path FROM visitors WHERE id=%s", (visitor_id,))
    row = c.fetchone()
    c.close()
    release_conn(conn)
    return row[0] if row else None


def get_visitor_photo_url(photo_path, expires_in=60):
    if _supabase is None:
        return None
    signed = _supabase.storage.from_(VISITOR_PHOTOS_BUCKET).create_signed_url(photo_path, expires_in)
    return signed.get("signedURL") or signed.get("signedUrl")
