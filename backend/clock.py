"""
clock.py -- one place that decides what "now" and "today" mean.

Attendance times are stored as local wall-clock text (HH:MM:SS) and dates
as YYYY-MM-DD, so they must always be produced in the site's timezone --
not in whatever timezone the server happens to run in (cloud hosts are
usually UTC). Configure with APP_TIMEZONE; defaults to Africa/Cairo.
"""
import os
from datetime import date, datetime
from zoneinfo import ZoneInfo

APP_TIMEZONE = os.environ.get("APP_TIMEZONE", "Africa/Cairo")
_TZ = ZoneInfo(APP_TIMEZONE)


def local_now() -> datetime:
    """Current site-local time as a naive datetime (matches stored values)."""
    return datetime.now(_TZ).replace(tzinfo=None)


def local_today() -> date:
    return local_now().date()
