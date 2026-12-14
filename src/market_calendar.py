"""Ortak NYSE piyasa takvimi (resmi tatiller ve erken kapanis gunleri)."""
from datetime import date, timedelta


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last_day = nxt - timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=offset)


def _good_friday(year: int) -> date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day) - timedelta(days=2)


def is_nyse_holiday(dt: date) -> bool:
    y = dt.year
    holidays = {
        _nth_weekday(y, 1, 0, 3),   # MLK Day
        _nth_weekday(y, 2, 0, 3),   # Presidents' Day
        _good_friday(y),            # Good Friday
        _last_weekday(y, 5, 0),     # Memorial Day
        _nth_weekday(y, 9, 0, 1),   # Labor Day
        _nth_weekday(y, 11, 3, 4),  # Thanksgiving Day
    }
    fixed = [
        date(y, 1, 1),    # New Year's Day
        date(y, 6, 19),   # Juneteenth
        date(y, 7, 4),    # Independence Day
        date(y, 12, 25),  # Christmas Day
    ]
    for h in fixed:
        if h.weekday() == 5:
            if h.month != 1:
                holidays.add(h - timedelta(days=1))
        elif h.weekday() == 6:
            holidays.add(h + timedelta(days=1))
        else:
            holidays.add(h)
    return dt in holidays


def is_nyse_early_close(dt: date) -> bool:
    """NYSE 13:00 ET erken kapanis gunleri: Black Friday, Christmas Eve (hafta ici), 3 Temmuz (hafta ici)."""
    if dt.weekday() >= 5 or is_nyse_holiday(dt):
        return False
    thanksgiving = _nth_weekday(dt.year, 11, 3, 4)
    if dt == thanksgiving + timedelta(days=1):
        return True
    if dt == date(dt.year, 12, 24):
        return True
    if dt == date(dt.year, 7, 3) and not is_nyse_holiday(dt):
        return True
    return False


def is_trading_day(dt: date) -> bool:
    return dt.weekday() < 5 and not is_nyse_holiday(dt)


def trading_days_between(start_exclusive: date, end_inclusive: date) -> int:
    """(start, end] araligindaki NYSE islem gunu sayisi."""
    n, d = 0, start_exclusive + timedelta(days=1)
    while d <= end_inclusive:
        if is_trading_day(d):
            n += 1
        d += timedelta(days=1)
    return n
