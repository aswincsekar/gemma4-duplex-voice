"""Real, zero-API-key tools for the scalable full-duplex voice agent registry.

Covers:
  - Live Weather (`tool_check_weather_live` via Open-Meteo Geocoding + Forecast API, any city worldwide!)
  - Live Web Search (`tool_web_search` via DuckDuckGo Instant Answer + Wikipedia OpenSearch)
  - Live Wikipedia Summary (`tool_wiki_summary` via Wikipedia REST API)
  - World Clock & Timezones (`tool_get_time` via Python stdlib `zoneinfo`)
  - Safe Math Calculator (`tool_calculate` via AST evaluator)
  - Unit Converter (`tool_convert_units`: miles/km, lbs/kg, F/C, gal/L, mph/kph, ft/m, oz/g)
  - Async Countdown Timer (`tool_set_timer`: interruptible real countdown with live remaining-time progress)
  - Persistent Voice Notes (`tool_save_note`, `tool_read_notes` -> `artifacts/voice_notes.json`)
  - Local Mac System Status (`tool_system_status`: CPU load, disk free, battery)
  - Workspace File Search (`tool_search_files`)
  - Highway Route Distance & HOS Estimate (`tool_estimate_route`)
"""

from __future__ import annotations

import ast
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as futures_wait
import datetime
import json
import math
import operator
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo


NOTES_PATH = Path("artifacts/voice_notes.json")

_WMO_CODES: Dict[int, str] = {
    0: "clear skies",
    1: "mostly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "freezing fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "light rain showers",
    81: "rain showers",
    82: "heavy rain showers",
    95: "thunderstorms",
    96: "thunderstorms with hail",
}

_CITY_TIMEZONES: Dict[str, str] = {
    "pune": "Asia/Kolkata",
    "mumbai": "Asia/Kolkata",
    "delhi": "Asia/Kolkata",
    "new delhi": "Asia/Kolkata",
    "bengaluru": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata",
    "hyderabad": "Asia/Kolkata",
    "chennai": "Asia/Kolkata",
    "kolkata": "Asia/Kolkata",
    "jalna": "Asia/Kolkata",
    "india": "Asia/Kolkata",
    "new york": "America/New_York",
    "nyc": "America/New_York",
    "boston": "America/New_York",
    "atlanta": "America/New_York",
    "miami": "America/New_York",
    "chicago": "America/Chicago",
    "dallas": "America/Chicago",
    "houston": "America/Chicago",
    "austin": "America/Chicago",
    "denver": "America/Denver",
    "phoenix": "America/Phoenix",
    "los angeles": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles",
    "san diego": "America/Los_Angeles",
    "seattle": "America/Los_Angeles",
    "london": "Europe/London",
    "paris": "Europe/Paris",
    "berlin": "Europe/Berlin",
    "dubai": "Asia/Dubai",
    "singapore": "Asia/Singapore",
    "tokyo": "Asia/Tokyo",
    "sydney": "Australia/Sydney",
    "utc": "UTC",
}

_CITY_COORDS: Dict[str, Tuple[float, float]] = {
    "dallas": (32.7767, -96.7970),
    "atlanta": (33.7490, -84.3880),
    "chicago": (41.8781, -87.6298),
    "denver": (39.7392, -104.9903),
    "miami": (25.7617, -80.1918),
    "los angeles": (34.0522, -118.2437),
    "phoenix": (33.4484, -112.0740),
    "austin": (30.2672, -97.7431),
    "houston": (29.7604, -95.3698),
    "seattle": (47.6062, -122.3321),
    "new york": (40.7128, -74.0060),
    "san francisco": (37.7749, -122.4194),
    "boston": (42.3601, -71.0589),
    "pune": (18.5204, 73.8567),
    "mumbai": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090),
    "bengaluru": (12.9716, 77.5946),
    "bangalore": (12.9716, 77.5946),
    "jalna": (19.8347, 75.8800),
    "hyderabad": (17.3850, 78.4867),
}


_WIKI_USER_AGENT = "FullDuplexVoiceAgent/1.0 (https://github.com/local-voice-agent; contact@local.invalid)"
_WIKI_SEMAPHORE = threading.Semaphore(3)
_HTTP_JSON_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_HTTP_CACHE_LOCK = threading.Lock()
_HTTP_CACHE_TTL_S = 300.0
_HTTP_SESSION_LOCK = threading.Lock()
_HTTP_SESSION: Any = None
_PREWARM_STARTED = False


def _get_http_session() -> Any:
    """Return a shared keep-alive `requests.Session` (pooled TCP+TLS reuse across searches), or None if unavailable."""
    global _HTTP_SESSION
    if _HTTP_SESSION is not None:
        return _HTTP_SESSION
    with _HTTP_SESSION_LOCK:
        if _HTTP_SESSION is not None:
            return _HTTP_SESSION
        try:
            import requests
            from requests.adapters import HTTPAdapter

            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=12, pool_maxsize=24, max_retries=0)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            sess.headers.update(
                {
                    "User-Agent": _WIKI_USER_AGENT,
                    "Connection": "keep-alive",
                }
            )
            _HTTP_SESSION = sess
        except Exception:
            _HTTP_SESSION = False
    return _HTTP_SESSION if _HTTP_SESSION is not False else None


def prewarm_web_search_connections(blocking: bool = False) -> None:
    """Pre-open TLS keep-alive sockets to OpenAI, Wikipedia & Wikidata so the first search saves ~1.2-1.4s."""
    global _PREWARM_STARTED
    if _PREWARM_STARTED and not blocking:
        return
    _PREWARM_STARTED = True

    def _run() -> None:
        _load_dotenv_once()
        sess = _get_http_session()
        if sess is None:
            return
        targets: List[Tuple[str, Dict[str, str]]] = [
            ("https://en.wikipedia.org/w/api.php?action=query&meta=siteinfo&format=json", {}),
            ("https://www.wikidata.org/w/api.php?action=wbgetentities&ids=Q14211&props=labels&languages=en&format=json", {}),
            ("https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en", {}),
        ]
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if openai_key:
            targets.append(
                ("https://api.openai.com/v1/models/gpt-4o-mini", {"Authorization": f"Bearer {openai_key}"})
            )

        def _ping(url: str, hdrs: Dict[str, str]) -> None:
            try:
                sess.get(url, headers=hdrs or None, timeout=3.5)
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=len(targets)) as pool:
            futs = [pool.submit(_ping, u, h) for u, h in targets]
            for f in futs:
                try:
                    f.result(timeout=4.0)
                except Exception:
                    pass

    if blocking:
        _run()
    else:
        t = threading.Thread(target=_run, daemon=True, name="web-search-tls-prewarm")
        t.start()


def _http_get_json(url: str, timeout: float = 4.0, headers: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    is_wikimedia = ("wikipedia.org" in url) or ("wikidata.org" in url)
    now = time.monotonic()
    if is_wikimedia and not headers:
        with _HTTP_CACHE_LOCK:
            cached = _HTTP_JSON_CACHE.get(url)
            if cached and (now - cached[0]) < _HTTP_CACHE_TTL_S:
                return cached[1]

    sess = _get_http_session()
    attempts = 2 if is_wikimedia else 1
    for attempt in range(attempts):
        try:
            if sess is not None:
                if is_wikimedia:
                    with _WIKI_SEMAPHORE:
                        resp = sess.get(url, headers=headers, timeout=timeout)
                else:
                    resp = sess.get(url, headers=headers, timeout=timeout)
                if resp.status_code in (429, 503) and attempt + 1 < attempts:
                    time.sleep(0.35)
                    continue
                if resp.status_code >= 400:
                    return None
                data = resp.json()
            else:
                req_hdrs = {"User-Agent": _WIKI_USER_AGENT}
                if headers:
                    req_hdrs.update(headers)
                req = urllib.request.Request(url, headers=req_hdrs)
                if is_wikimedia:
                    with _WIKI_SEMAPHORE:
                        with urllib.request.urlopen(req, timeout=timeout) as resp:
                            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                else:
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            if is_wikimedia and not headers and isinstance(data, dict):
                with _HTTP_CACHE_LOCK:
                    if len(_HTTP_JSON_CACHE) > 256:
                        _HTTP_JSON_CACHE.clear()
                    _HTTP_JSON_CACHE[url] = (time.monotonic(), data)
            return data
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt + 1 < attempts:
                time.sleep(0.35)
                continue
            return None
        except Exception:
            if attempt + 1 < attempts:
                time.sleep(0.2)
                continue
            return None
    return None


def _http_get_text(url: str, timeout: float = 4.0) -> Optional[str]:
    sess = _get_http_session()
    try:
        if sess is not None:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code >= 400:
                return None
            return resp.text
        req = urllib.request.Request(url, headers={"User-Agent": _WIKI_USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None


def tool_check_weather_live(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Live weather via Open-Meteo (geocoding + current & daily forecast, zero API key, graceful offline fallback)."""
    raw_loc = str(
        args.get("route", args.get("city", args.get("location", args.get("raw", args.get("value", "")))))
    ).strip()
    if not raw_loc:
        return {"error": "No city or location provided."}

    # Extract clean city name if caller passed e.g. "I-70 Denver to Atlanta" or "Pune, India"
    query_city = re.sub(r"\bI-\d+\b", "", raw_loc, flags=re.IGNORECASE).strip()
    if " to " in query_city.lower():
        query_city = query_city.split(" to ", 1)[0].strip()
    query_city = query_city.split(",")[0].strip() or raw_loc

    if progress_cb:
        progress_cb(f"locating {query_city}")
    if cancel_event.is_set():
        return {"cancelled": True}

    # Map common US state names to their primary metro so Open-Meteo doesn't match tiny foreign villages
    _STATE_TO_CITY = {
        "new jersey": "Newark",
        "jersey": "Newark",
        "california": "Los Angeles",
        "texas": "Dallas",
        "florida": "Miami",
        "illinois": "Chicago",
        "georgia": "Atlanta",
        "massachusetts": "Boston",
        "colorado": "Denver",
        "arizona": "Phoenix",
        "maharashtra": "Mumbai",
        "karnataka": "Bengaluru",
        "tamil nadu": "Chennai",
    }
    lookup_city = _STATE_TO_CITY.get(query_city.lower(), query_city)
    geo_url = (
        "https://geocoding-api.open-meteo.com/v1/search?"
        + urllib.parse.urlencode({"name": lookup_city, "count": 5, "language": "en", "format": "json"})
    )
    geo = _http_get_json(geo_url, timeout=3.0)
    lat = lon = None
    resolved_name = query_city
    if geo and geo.get("results"):
        # Pick the highest-population match so major cities beat obscure hamlets
        r0 = max(geo["results"], key=lambda r: int(r.get("population") or 0))
        lat, lon = float(r0["latitude"]), float(r0["longitude"])
        admin = r0.get("admin1") or ""
        country = r0.get("country") or ""
        resolved_name = ", ".join(p for p in [r0.get("name", query_city), admin, country] if p)
    elif lookup_city.lower() in _CITY_COORDS:
        lat, lon = _CITY_COORDS[lookup_city.lower()]

    if cancel_event.is_set():
        return {"cancelled": True}

    if lat is not None and lon is not None:
        if progress_cb:
            progress_cb(f"fetching live forecast for {query_city}")
        wx_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "auto",
                    "forecast_days": 1,
                }
            )
        )
        wx = _http_get_json(wx_url, timeout=3.5)
        if wx and wx.get("current"):
            cur = wx["current"]
            temp_c = float(cur.get("temperature_2m", 22.0))
            temp_f = temp_c * 9.0 / 5.0 + 32.0
            feels_c = float(cur.get("apparent_temperature", temp_c))
            wind_kph = float(cur.get("wind_speed_10m", 0.0))
            humidity = int(cur.get("relative_humidity_2m", 50))
            cond = _WMO_CODES.get(int(cur.get("weather_code", 0)), "fair conditions")
            daily = wx.get("daily") or {}
            hi_c = daily.get("temperature_2m_max", [temp_c])[0]
            lo_c = daily.get("temperature_2m_min", [temp_c])[0]
            rain_p = daily.get("precipitation_probability_max", [0])[0]
            return {
                "location": resolved_name,
                "live": True,
                "condition": cond,
                "temperature": f"{round(temp_c)}°C ({round(temp_f)}°F)",
                "feels_like": f"{round(feels_c)}°C",
                "humidity": f"{humidity}%",
                "wind": f"{round(wind_kph)} km/h",
                "today_range": f"{round(lo_c)}°C to {round(hi_c)}°C",
                "rain_chance": f"{rain_p}%",
            }

    # Offline fallback when network is unavailable
    return {
        "location": resolved_name,
        "live": False,
        "forecast": f"Live weather service is unreachable right now; no weather alerts cached for {resolved_name}.",
    }


def _expand_compound_query(query: str) -> List[str]:
    """Split multi-entity factual queries like 'current Prime Minister of the UK, Canada, and Norway' into focused sub-queries."""
    q = " ".join(query.strip().split())
    # Match "<prefix> of/in/for <A>, <B>, and <C>" or "<prefix> of/in/for <A> and <B>" (including plural titles & PM/CM!)
    m = re.match(
        r"^((?:current\s+)?(?:prime\s+ministers?|pms?|presidents?|leaders?|kings?|queens?|chancellors?|ceos?|governors?|chief\s+ministers?|cms?|capitals?|populations?|weather|time)\s+(?:of|in|for))\s+(.+)$",
        q,
        flags=re.IGNORECASE,
    )
    if not m:
        return [q]
    prefix = m.group(1).strip()
    # Singularize plural office titles so each split sub-query matches Wikidata cleanly
    prefix = re.sub(
        r"\b(prime\s+minister|president|leader|king|queen|chancellor|ceo|governor|chief\s+minister|capital|population)s\b",
        r"\1",
        prefix,
        flags=re.IGNORECASE,
    )
    tail = m.group(2).strip(" ?.")
    # Split on ", and ", " and ", ", "
    parts = [p.strip(" ,") for p in re.split(r",\s*and\s+|\s+and\s+|,\s*", tail, flags=re.IGNORECASE) if p.strip(" ,")]
    if len(parts) < 2 or len(parts) > 5:
        return [q]
    return [f"{prefix} {p}" for p in parts]


def _has_real_end_date(stmt: Dict[str, Any]) -> bool:
    """True only if Wikidata qualifier P582 (end time) has an actual value (NOT 'novalue' = still in office!)."""
    p582 = (stmt.get("qualifiers") or {}).get("P582") or []
    return any(isinstance(q, dict) and q.get("snaktype") == "value" for q in p582)


_MONTH_NAMES = (
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


def _format_wikidata_time(val: Dict[str, Any]) -> Optional[str]:
    """Format a Wikidata time datavalue (`+2026-07-20T00:00:00Z`) into clean natural English."""
    if not isinstance(val, dict):
        return None
    raw = str(val.get("time", "")).strip()
    m = re.match(r"^\+?(\d{4})-(\d{2})-(\d{2})T", raw)
    if not m:
        return None
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    prec = int(val.get("precision") or 11)
    if prec >= 11 and 1 <= month <= 12 and 1 <= day <= 31:
        return f"{_MONTH_NAMES[month]} {day}, {year}"
    if prec >= 10 and 1 <= month <= 12:
        return f"{_MONTH_NAMES[month]} {year}"
    if prec >= 9:
        return str(year)
    return None


def _extract_wikidata_date_raw_and_fmt(stmt: Dict[str, Any], prop: str) -> Tuple[str, Optional[str]]:
    """Extract `(iso_sort_key, formatted_english_date)` from Wikidata qualifier `P580` (start) or `P582` (end)."""
    quals = (stmt.get("qualifiers") or {}).get(prop) or []
    for q in quals:
        if isinstance(q, dict) and q.get("snaktype") == "value":
            dv = (q.get("datavalue") or {}).get("value")
            if isinstance(dv, dict):
                raw = str(dv.get("time", "")).strip().lstrip("+")
                formatted = _format_wikidata_time(dv)
                if formatted:
                    return raw, formatted
    return "", None


def _extract_wikidata_start_date(stmt: Dict[str, Any]) -> Optional[str]:
    """Extract formatted start date from Wikidata qualifier P580 (start time) if present."""
    _, fmt = _extract_wikidata_date_raw_and_fmt(stmt, "P580")
    return fmt


def _fetch_wikidata_incumbent(qid: str, cancel_event: threading.Event, include_previous: bool = True) -> Optional[str]:
    """Fetch current officeholder + up to 2 recent predecessors in ONE `wbgetentities` call (`P1308`, `P6`, `P35`, `P169`)."""
    if not qid or cancel_event.is_set():
        return None

    # Query focused claims (`wbgetclaims` is ~3x faster than downloading all entity claims!)
    for prop in ("P1308", "P6", "P35", "P169"):
        if cancel_event.is_set():
            return None
        resp = _http_get_json(
            "https://www.wikidata.org/w/api.php?"
            + urllib.parse.urlencode({"action": "wbgetclaims", "entity": qid, "property": prop, "format": "json"}),
            timeout=4.0,
        )
        if resp is None:
            return None
        stmts = (resp.get("claims") or {}).get(prop) or []
        if not stmts:
            continue
        valid_stmts = [
            c
            for c in stmts
            if c.get("rank") != "deprecated"
            and isinstance(c.get("mainsnak", {}).get("datavalue", {}).get("value"), dict)
            and c["mainsnak"]["datavalue"]["value"].get("id")
        ]
        active = [c for c in valid_stmts if not _has_real_end_date(c)]
        if not active:
            continue
        pref = [c for c in active if c.get("rank") == "preferred"]
        chosen_stmt = pref[-1] if pref else active[-1]
        target_id = str(chosen_stmt["mainsnak"]["datavalue"]["value"]["id"])
        start_date = _extract_wikidata_start_date(chosen_stmt)

        # Collect up to 2 most recent predecessors from BOTH `P1365` (replaces) qualifier AND ended statements!
        prev_entries: List[Tuple[str, str, Optional[str], Optional[str]]] = []  # (sort_key, qid, start_fmt, end_fmt)
        if include_previous:
            # 1) Direct `P1365` (replaces) qualifier on the active incumbent statement
            for rq in (chosen_stmt.get("qualifiers") or {}).get("P1365") or []:
                if isinstance(rq, dict) and rq.get("snaktype") == "value":
                    rid = str(((rq.get("datavalue") or {}).get("value") or {}).get("id") or "").strip()
                    if rid and rid != target_id:
                        prev_entries.append(("9999-99-99", rid, None, start_date))
            # 2) Ended statements on the same property sorted by end_date DESC
            for c in valid_stmts:
                if not _has_real_end_date(c):
                    continue
                pid = str(c["mainsnak"]["datavalue"]["value"]["id"])
                end_iso, end_fmt = _extract_wikidata_date_raw_and_fmt(c, "P582")
                _, st_fmt = _extract_wikidata_date_raw_and_fmt(c, "P580")
                if end_iso:
                    prev_entries.append((end_iso, pid, st_fmt, end_fmt))
            prev_entries.sort(key=lambda x: x[0], reverse=True)
            # Deduplicate QIDs while preserving recency order
            dedup_prev: List[Tuple[str, Optional[str], Optional[str]]] = []
            seen_prev = {target_id}
            for _sk, pid, st_f, en_f in prev_entries:
                if pid in seen_prev:
                    continue
                seen_prev.add(pid)
                dedup_prev.append((pid, st_f, en_f))
                if len(dedup_prev) >= 2:
                    break
        else:
            dedup_prev = []

        all_ids = [target_id] + [p[0] for p in dedup_prev]
        lbl_resp = _http_get_json(
            "https://www.wikidata.org/w/api.php?"
            + urllib.parse.urlencode(
                {"action": "wbgetentities", "ids": "|".join(all_ids), "props": "labels", "languages": "en", "format": "json"}
            ),
            timeout=3.0,
        )
        ents = (lbl_resp or {}).get("entities") or {}
        lbl = ents.get(target_id, {}).get("labels", {}).get("en", {}).get("value")
        if lbl:
            name = str(lbl).strip()
            cur_str = f"{name} (in office since {start_date})" if start_date else name
            prev_strs: List[str] = []
            for pid, st_f, en_f in dedup_prev:
                plbl = ents.get(pid, {}).get("labels", {}).get("en", {}).get("value")
                if not plbl:
                    continue
                pname = str(plbl).strip()
                if st_f and en_f:
                    prev_strs.append(f"{pname} ({st_f} to {en_f})")
                elif en_f:
                    prev_strs.append(f"{pname} (until {en_f})")
                else:
                    prev_strs.append(pname)
            if prev_strs:
                return f"{cur_str}; previous: {', '.join(prev_strs)}"
            return cur_str
    return None


_HISTORICAL_DATE_QUERY_RE = re.compile(
    r"\b(when\s+did|exact\s+date|what\s+date|died|die|death|pass(?:ed)?\s+away|born|birth|how\s+long\s+(?:ago|has\s+it\s+been)|how\s+many\s+(?:days|months|years)\s+since)\b",
    re.IGNORECASE,
)


def _clean_wiki_search_query(query: str) -> str:
    """Strip conversational question filler so MediaWiki gsrsearch ranks primary biographical/event articles first."""
    q = " ".join(str(query or "").strip().split()).strip(" ?.")
    # Normalize euphemisms to encyclopedic terms Wikipedia uses
    q = re.sub(r"\bpass(?:ed|ing)?\s+away\b", "death", q, flags=re.IGNORECASE)
    q = re.sub(r"\bdied\b", "death", q, flags=re.IGNORECASE)
    q = re.sub(r"\bdie\b", "death", q, flags=re.IGNORECASE)
    q = re.sub(
        r"^\s*(?:current|who(?:'s|\s+is|\s+was)|what(?:'s|\s+is|\s+was)|when\s+did|where\s+is|"
        r"exact\s+date(?:\s+of)?|what\s+exact\s+date|how\s+many\s+(?:days|months|years)\s+since|"
        r"how\s+long\s+(?:ago|has\s+it\s+been)\s+since|tell\s+me\s+about)\s+",
        "",
        q,
        flags=re.IGNORECASE,
    )
    q = re.sub(r"\b(?:come\s+into\s+office|take\s+office|took\s+office|become)\b", "", q, flags=re.IGNORECASE)
    q = " ".join(q.split()).strip(" ?.")
    return q or query


def _is_historical_or_date_query(query: str) -> bool:
    """True when the query asks for a historical/event date where Wikipedia beats anniversary news headlines."""
    return bool(_HISTORICAL_DATE_QUERY_RE.search(query or ""))


def _search_single_query(query: str, cancel_event: threading.Event, max_news: int = 3) -> List[str]:
    """Fetch Google News RSS + Wikipedia full-text summary + Wikidata incumbent in parallel for one focused query."""
    if cancel_event.is_set():
        return []

    def _fetch_news() -> List[str]:
        if cancel_event.is_set():
            return []
        news_url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
            {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
        )
        rss_xml = _http_get_text(news_url, timeout=3.5)
        if not rss_xml or cancel_event.is_set():
            return []
        out: List[Tuple[float, str]] = []
        try:
            root = ET.fromstring(rss_xml)
            for item in root.findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                if not title:
                    continue
                ts = 0.0
                pub_short = pub
                try:
                    dt = datetime.datetime.strptime(pub, "%a, %d %b %Y %H:%M:%S %Z")
                    ts = dt.timestamp()
                    pub_short = dt.strftime("%Y-%m-%d")
                except Exception:
                    pass
                out.append((ts, f"[News {pub_short}] {title[:200]}"))
        except Exception:
            return []
        out.sort(key=lambda x: x[0], reverse=True)
        return [line for _, line in out[:max_news]]

    def _fetch_wiki() -> List[str]:
        if cancel_event.is_set():
            return []
        wiki_query = _clean_wiki_search_query(query)
        # Single MediaWiki call fetches top 5 matches + intro extracts + Wikidata QIDs (halves HTTP requests & avoids REST 429s)
        wiki_q = _http_get_json(
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": wiki_query,
                    "gsrlimit": 5,
                    "prop": "extracts|pageprops",
                    "exintro": 1,
                    "explaintext": 1,
                    "exchars": 440,
                    "ppprop": "wikibase_item",
                    "format": "json",
                }
            ),
            timeout=4.0,
        )
        pages_map = (wiki_q or {}).get("query", {}).get("pages", {}) if isinstance(wiki_q, dict) else {}
        if not pages_map or cancel_event.is_set():
            return []

        hits = list(pages_map.values())
        wants_death = bool(re.search(r"\b(die|died|death|pass(?:ed)?\s+away)\b", query, flags=re.IGNORECASE))

        def _title_rank(h: Dict[str, Any]) -> Tuple[int, int, int, int]:
            t = str(h.get("title", "")).lower()
            is_list = 1 if t.startswith("list of ") else 0
            is_office_aux = 1 if ("'s office" in t or "office (" in t) else 0
            # When user asks when someone died, strongly prefer "Death..." or the person's main page over "Coronation" / "Queen Mother"
            death_penalty = 0
            if wants_death:
                if "death" in t:
                    death_penalty = -2
                elif "coronation" in t or "queen mother" in t or "wedding" in t or "jubilee" in t:
                    death_penalty = 2
            idx = int(h.get("index", 99))
            return (is_list, is_office_aux, death_penalty, idx)

        ranked_hits = sorted(hits, key=_title_rank)
        chosen = ranked_hits[0]
        title = str(chosen.get("title", "")).strip()
        if not title:
            return []
        out: List[str] = []
        qid = str((chosen.get("pageprops") or {}).get("wikibase_item", "")).strip()
        # Query Wikidata incumbent whenever user asks about a role/officeholder/CEO!
        if qid and re.search(
            r"\b(prime minister|president|premier|leader|king|queen|chancellor|ceo|chief minister|governor|mayor)\b",
            query,
            flags=re.IGNORECASE,
        ):
            incumbent = _fetch_wikidata_incumbent(qid, cancel_event)
            if incumbent:
                out.append(f"[Wikidata Live Incumbent] {title}: {incumbent}")
        # Include up to 2 top Wikipedia intros from the already-fetched batch (0 extra HTTP calls!)
        for h in ranked_hits[:2]:
            h_title = str(h.get("title", "")).strip()
            extract = " ".join(str(h.get("extract", "")).split())
            if h_title and extract:
                out.append(f"[Wikipedia: {h_title}] {extract[:440]}")
        return out

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_news = pool.submit(_fetch_news)
        f_wiki = pool.submit(_fetch_wiki)
        wiki_snips = f_wiki.result()
        news_snips = f_news.result()
        # Put verified Wikidata incumbent FIRST if found.
        # For historical/date queries ("when did X die/take office?"), put Wikipedia BEFORE anniversary news headlines!
        inc_snips = [s for s in wiki_snips if s.startswith("[Wikidata Live Incumbent]")]
        other_wiki = [s for s in wiki_snips if not s.startswith("[Wikidata Live Incumbent]")]
        if _is_historical_or_date_query(query):
            snippets = inc_snips + other_wiki + news_snips[:2]
        else:
            snippets = inc_snips + news_snips + other_wiki

    if not snippets and not cancel_event.is_set():
        ddg_url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
            {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}
        )
        ddg = _http_get_json(ddg_url, timeout=2.5)
        if ddg:
            if ddg.get("AbstractText"):
                snippets.append(str(ddg["AbstractText"])[:360])
            elif ddg.get("Answer"):
                snippets.append(str(ddg["Answer"])[:240])
    return snippets


_DOTENV_LOADED = False
_WEB_SEARCH_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_WEB_SEARCH_CACHE_LOCK = threading.Lock()
_WEB_SEARCH_CACHE_TTL_S = 120.0


def _load_dotenv_once() -> None:
    """Load key=value pairs from workspace `.env` once without overriding existing env vars."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    for candidate in (Path(".env"), Path(".env.local")):
        if not candidate.is_file():
            continue
        try:
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and v and k not in os.environ:
                    os.environ[k] = v
        except Exception:
            pass


def _strip_markdown_citations(text: str) -> str:
    """Remove inline markdown URL citations (`([gov.uk](https://...))`) and bold/italic markers for clean spoken output."""
    if not text:
        return ""
    s = re.sub(r"\(\s*\[[^\]]+\]\(https?://[^)]+\)\s*\)", "", text)
    s = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", s)
    s = re.sub(r"https?://\S+", "", s)
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    return " ".join(s.split()).strip()


def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: float = 8.0,
) -> Optional[Dict[str, Any]]:
    req_headers = {"Content-Type": "application/json", "User-Agent": _WIKI_USER_AGENT}
    req_headers.update(headers)
    sess = _get_http_session()
    try:
        if sess is not None:
            resp = sess.post(url, json=payload, headers=req_headers, timeout=timeout)
            if resp.status_code >= 400:
                return None
            return resp.json()
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None


def _search_brave(query: str, api_key: str, timeout: float = 4.0) -> Optional[Dict[str, Any]]:
    """Fast real web search via Brave Search API (~0.4-0.7s)."""
    url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode({"q": query, "count": 4})
    d = _http_get_json(
        url,
        timeout=timeout,
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": api_key,
        },
    )
    if not isinstance(d, dict):
        return None
    snippets: List[str] = []
    ib = (d.get("infobox") or {}).get("results") or []
    for item in ib[:1]:
        desc = _strip_markdown_citations(str(item.get("long_desc") or item.get("description") or ""))
        if desc:
            snippets.append(f"[Infobox] {desc[:360]}")
    web_res = (d.get("web") or {}).get("results") or []
    for r in web_res[:4]:
        title = str(r.get("title") or "").strip()
        desc = _strip_markdown_citations(str(r.get("description") or ""))
        age = str(r.get("page_age") or r.get("age") or "").strip()
        prefix = f"[{age[:10]}] " if age else ""
        if desc:
            snippets.append(f"{prefix}{title}: {desc[:260]}")
    if not snippets:
        return None
    return {"provider": "brave", "results": snippets[:4]}


def _search_tavily(query: str, api_key: str, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    """Fast real web search via Tavily Search API (~0.5-0.9s, returns direct answer + snippets)."""
    d = _http_post_json(
        "https://api.tavily.com/search",
        {
            "api_key": api_key,
            "query": query,
            "search_depth": "basic",
            "include_answer": True,
            "max_results": 3,
        },
        headers={},
        timeout=timeout,
    )
    if not isinstance(d, dict):
        return None
    ans = _strip_markdown_citations(str(d.get("answer") or ""))
    snips: List[str] = []
    for r in (d.get("results") or [])[:3]:
        title = str(r.get("title") or "").strip()
        content = _strip_markdown_citations(str(r.get("content") or ""))
        if content:
            snips.append(f"{title}: {content[:260]}")
    if not ans and not snips:
        return None
    out: Dict[str, Any] = {"provider": "tavily"}
    if ans:
        out["answer"] = ans[:500]
    if snips:
        out["results"] = snips
    return out


def _search_serper(query: str, api_key: str, timeout: float = 4.0) -> Optional[Dict[str, Any]]:
    """Fast real Google Search via Serper.dev (~0.4-0.7s, Answer Box + Knowledge Graph + organic)."""
    d = _http_post_json(
        "https://google.serper.dev/search",
        {"q": query, "num": 4},
        headers={"X-API-KEY": api_key},
        timeout=timeout,
    )
    if not isinstance(d, dict):
        return None
    snippets: List[str] = []
    ab = d.get("answerBox") or {}
    if isinstance(ab, dict):
        ans = str(ab.get("answer") or ab.get("snippet") or "").strip()
        if ans:
            snippets.append(f"[Answer] {_strip_markdown_citations(ans)[:340]}")
    kg = d.get("knowledgeGraph") or {}
    if isinstance(kg, dict) and kg.get("title"):
        desc = _strip_markdown_citations(str(kg.get("description") or ""))
        attrs = kg.get("attributes") or {}
        attr_str = "; ".join(f"{k}: {v}" for k, v in list(attrs.items())[:4]) if isinstance(attrs, dict) else ""
        line = f"[KnowledgeGraph: {kg['title']}] {desc}"
        if attr_str:
            line += f" ({attr_str})"
        snippets.append(line[:380])
    for r in (d.get("organic") or [])[:3]:
        title = str(r.get("title") or "").strip()
        snip = _strip_markdown_citations(str(r.get("snippet") or ""))
        dt = str(r.get("date") or "").strip()
        prefix = f"[{dt}] " if dt else ""
        if snip:
            snippets.append(f"{prefix}{title}: {snip[:240]}")
    if not snippets:
        return None
    return {"provider": "serper", "results": snippets[:4]}


def _search_openai_responses(
    query: str,
    api_key: str,
    today_label: str,
    timeout: float = 9.0,
) -> Optional[Dict[str, Any]]:
    """Live grounded web search via OpenAI Responses API (warm TLS pool, `gpt-4o-mini` fast default -> `gpt-5.4-nano`)."""
    prompt = (
        f"Today is {today_label}. Use live web search to give a verified, ultra-concise factual answer "
        "in 1 to 2 short plain sentences with exact names, dates, and numbers. "
        f"If asked how long ago or how many days/months/years since an event, compute exact elapsed time relative to {today_label}. "
        "Never include markdown links, citations, or URLs.\n"
        f"Query: {query}"
    )
    env_model = os.environ.get("OPENAI_WEB_SEARCH_MODEL", "").strip()
    if env_model:
        t_type = "web_search" if env_model.startswith("gpt-5") else "web_search_preview"
        candidates: Tuple[Tuple[str, str], ...] = (
            (env_model, t_type),
            ("gpt-4o-mini", "web_search_preview"),
        )
    else:
        candidates = (
            ("gpt-4o-mini", "web_search_preview"),
            ("gpt-5.4-nano", "web_search"),
        )
    for model_name, tool_type in candidates:
        req_body: Dict[str, Any] = {
            "model": model_name,
            "tools": [{"type": tool_type, "search_context_size": "low"}],
            "input": prompt,
            "max_output_tokens": 140,
        }
        if model_name.startswith("gpt-5"):
            req_body["reasoning"] = {"effort": "none"}
        d = _http_post_json(
            "https://api.openai.com/v1/responses",
            req_body,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        if not isinstance(d, dict):
            continue
        texts: List[str] = []
        for item in d.get("output") or []:
            if not isinstance(item, dict):
                continue
            for c in item.get("content") or []:
                if isinstance(c, dict) and c.get("type") in ("output_text", "text") and c.get("text"):
                    texts.append(str(c["text"]))
        if not texts and d.get("output_text"):
            texts.append(str(d["output_text"]))
        cleaned = _strip_markdown_citations(" ".join(texts))
        if cleaned:
            return {
                "provider": f"openai:{model_name}",
                "answer": cleaned[:620],
            }
    return None


_INCUMBENT_FAST_RE = re.compile(
    r"\b(prime\s+minister|pm|president|premier|chancellor|king|queen|monarch|ceo|chief\s+executive|chief\s+minister|cm|governor|mayor|pope|secretary[\s-]+general)\b",
    re.IGNORECASE,
)
_INCUMBENT_BLOCK_RE = re.compile(
    r"\b(news|said|speech|policy|election|poll|scandal|controversy|age|wife|husband|married|net\s+worth|salary|party|first|how\s+many|how\s+long|compare|versus|\bvs\b|and)\b",
    re.IGNORECASE,
)
_HISTORICAL_BLOCK_RE = re.compile(
    r"\b(current|today|now|latest|how\s+many|how\s+long|incumbent|take\s+office|took\s+office|come\s+into\s+(?:office|power)|since\s+when)\b",
    re.IGNORECASE,
)


def _normalize_office_search_query(query: str) -> str:
    """Normalize a conversational officeholder/predecessor question into a clean Wikidata entity query."""
    q = " ".join(str(query or "").strip().split()).strip(" ?.")
    q = re.sub(
        r"^\s*(?:who(?:'s|\s+is|\s+was)|when\s+did|since\s+when(?:\s+has|\s+is)?|what(?:'s|\s+is)\s+the\s+name\s+of)\s+",
        "",
        q,
        flags=re.IGNORECASE,
    )
    # Strip "before <Person Name>" tail so "previous Chief Minister of Maharashtra before Devendra Fadnavis" -> "Chief Minister of Maharashtra"
    q = re.sub(r"\s+before\s+.+$", "", q, flags=re.IGNORECASE)
    q = re.sub(
        r"\b(?:come\s+into\s+(?:power|office)|came\s+into\s+(?:power|office)|take\s+office|took\s+office|become\s+the|been\s+in\s+(?:power|office)|right\s+now|currently|current|previous|former|preceding|predecessor|last|ex-?)\b",
        " ",
        q,
        flags=re.IGNORECASE,
    )
    q = re.sub(r"^\s*the\s+", "", q, flags=re.IGNORECASE)
    q = re.sub(r"\b(?:the\s+)?UK\b", "the United Kingdom", q, flags=re.IGNORECASE)
    q = re.sub(r"\b(?:the\s+)?U\.?S\.?A?\.?\b", "the United States", q)
    q = re.sub(r"\bPM\b", "Prime Minister", q, flags=re.IGNORECASE)
    q = re.sub(r"\bCM\b", "Chief Minister", q, flags=re.IGNORECASE)
    q = re.sub(r"^\s*the\s+", "", q, flags=re.IGNORECASE)
    q = " ".join(q.split()).strip(" ?.,")
    return q


def _search_fast_wikidata_incumbent(query: str, cancel_event: threading.Event) -> Optional[Dict[str, Any]]:
    """Fast (~1.1-1.5s warm) live Wikidata P1308+P580 lookup for crisp officeholder/incumbent queries."""
    if cancel_event.is_set() or "," in query:
        return None
    if not _INCUMBENT_FAST_RE.search(query) or _INCUMBENT_BLOCK_RE.search(query):
        return None
    wants_start_date = bool(
        re.search(r"\b(when\s+did|since\s+when|come\s+into|take\s+office|took\s+office)\b", query, flags=re.IGNORECASE)
    )
    clean_q = _normalize_office_search_query(query)
    if not clean_q or len(clean_q.split()) > 8:
        return None

    search_d = _http_get_json(
        "https://www.wikidata.org/w/api.php?"
        + urllib.parse.urlencode(
            {"action": "wbsearchentities", "search": clean_q, "language": "en", "limit": 3, "format": "json"}
        ),
        timeout=2.6,
    )
    hits = (search_d or {}).get("search") or []
    if not hits and not cancel_event.is_set():
        # Fallback: resolve office title -> Wikidata QID via Wikipedia search + pageprops
        wp_d = _http_get_json(
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": clean_q,
                    "gsrlimit": 2,
                    "prop": "pageprops",
                    "ppprop": "wikibase_item",
                    "format": "json",
                }
            ),
            timeout=2.2,
        )
        pages = (wp_d or {}).get("query", {}).get("pages", {}) if isinstance(wp_d, dict) else {}
        for pg in sorted(pages.values(), key=lambda p: int(p.get("index", 99))):
            qid = str((pg.get("pageprops") or {}).get("wikibase_item") or "").strip()
            lbl = str(pg.get("title") or "").strip()
            if qid and lbl:
                hits.append({"id": qid, "label": lbl})
    if not hits or cancel_event.is_set():
        return None

    q_words = {w.lower() for w in re.findall(r"[a-zA-Z]{2,}", clean_q) if w.lower() not in ("of", "in", "for")}
    for hit in hits[:2]:
        qid = str(hit.get("id") or "").strip()
        lbl = str(hit.get("label") or "").strip()
        if not qid or not lbl:
            continue
        lbl_words = {w.lower() for w in re.findall(r"[a-zA-Z]{2,}", lbl)}
        if q_words and len(q_words & lbl_words) < max(1, min(2, len(q_words))):
            continue
        inc = _fetch_wikidata_incumbent(qid, cancel_event)
        if not inc:
            continue
        if wants_start_date and "in office since" not in inc.lower():
            continue
        return {
            "provider": "wikidata:live_incumbent",
            "answer": f"The current {lbl} is {inc}.",
        }
    return None


def _search_fast_wiki_historical(query: str, cancel_event: threading.Event) -> Optional[Dict[str, Any]]:
    """Fast (~0.5-0.7s warm) Wikipedia intro lookup for pure historical/biographical date queries."""
    if cancel_event.is_set():
        return None
    if not _is_historical_or_date_query(query) or _HISTORICAL_BLOCK_RE.search(query):
        return None
    wiki_q = _clean_wiki_search_query(query)
    if not wiki_q:
        return None
    d = _http_get_json(
        "https://en.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode(
            {
                "action": "query",
                "generator": "search",
                "gsrsearch": wiki_q,
                "gsrlimit": 3,
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "exchars": 420,
                "format": "json",
            }
        ),
        timeout=2.2,
    )
    pages_map = (d or {}).get("query", {}).get("pages", {}) if isinstance(d, dict) else {}
    if not pages_map or cancel_event.is_set():
        return None
    wants_death = bool(re.search(r"\b(die|died|death|pass(?:ed)?\s+away)\b", query, flags=re.IGNORECASE))

    def _rank(h: Dict[str, Any]) -> Tuple[int, int]:
        t = str(h.get("title", "")).lower()
        pen = 0
        if wants_death:
            if "death" in t:
                pen = -2
            elif any(x in t for x in ("coronation", "wedding", "jubilee", "queen mother")):
                pen = 2
        return (pen, int(h.get("index", 99)))

    best = sorted(pages_map.values(), key=_rank)[0]
    extract = " ".join(str(best.get("extract") or "").split())
    title = str(best.get("title") or "").strip()
    if not extract or not re.search(r"\b(1\d{3}|20\d{2})\b", extract):
        return None
    # Require at least one non-trivial subject word overlap with title/extract
    subj_words = [
        w.lower()
        for w in re.findall(r"[a-zA-Z]{3,}", wiki_q)
        if w.lower() not in ("death", "born", "birth", "date", "year", "exact")
    ]
    hay = (title + " " + extract).lower()
    if subj_words and not all(w in hay for w in subj_words[:2]):
        return None
    return {
        "provider": "wikipedia:fast",
        "answer": extract[:460],
    }


def _try_fast_knowledge_search(query: str, cancel_event: threading.Event) -> Optional[Dict[str, Any]]:
    """Dispatch fast zero-LLM knowledge lookup (Wikipedia historical date or Wikidata live incumbent) when applicable."""
    if _is_historical_or_date_query(query) and not _HISTORICAL_BLOCK_RE.search(query):
        res = _search_fast_wiki_historical(query, cancel_event)
        if res is not None:
            return res
    if _INCUMBENT_FAST_RE.search(query) and not _INCUMBENT_BLOCK_RE.search(query):
        return _search_fast_wikidata_incumbent(query, cancel_event)
    return None


def _normalize_search_cache_key(query: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(query or "").lower()).split())


def tool_web_search(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Live factual web search: real search APIs (Brave/Tavily/Serper/OpenAI Responses) with Wikidata+Wikipedia+News fallback."""
    _load_dotenv_once()
    query = str(
        args.get(
            "query",
            args.get(
                "q",
                args.get(
                    "search_query",
                    args.get("topic", args.get("question", args.get("raw", args.get("value", args.get("text", ""))))),
                ),
            ),
        )
    ).strip()
    if not query:
        return {"error": "No search query provided."}
    if progress_cb:
        progress_cb(f"searching web for {query}")
    if cancel_event.is_set():
        return {"cancelled": True}

    force_refresh = bool(args.get("force_refresh", False))
    cache_key = "v6:" + _normalize_search_cache_key(query)
    now_m = time.monotonic()
    if not force_refresh and cache_key:
        with _WEB_SEARCH_CACHE_LOCK:
            cached = _WEB_SEARCH_CACHE.get(cache_key)
            if cached and (now_m - cached[0]) < _WEB_SEARCH_CACHE_TTL_S:
                hit = dict(cached[1])
                hit["cached"] = True
                return hit

    now_local = datetime.datetime.now().astimezone()
    today_iso = now_local.date().isoformat()
    today_label = f"{now_local.strftime('%A, %B %d, %Y')} ({now_local.tzinfo})"
    pref = str(os.environ.get("WEB_SEARCH_PROVIDER", "auto")).strip().lower()

    # 1. Try real fast search APIs in priority order (unless explicitly forced to 'fallback')
    if pref != "fallback":
        provider_chain: List[Tuple[str, Callable[[], Optional[Dict[str, Any]]]]] = []
        brave_key = os.environ.get("BRAVE_API_KEY", "").strip()
        tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
        serper_key = os.environ.get("SERPER_API_KEY", "").strip()
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

        if brave_key and pref in ("auto", "brave"):
            provider_chain.append(("brave", lambda: _search_brave(query, brave_key)))
        if tavily_key and pref in ("auto", "tavily"):
            provider_chain.append(("tavily", lambda: _search_tavily(query, tavily_key)))
        if serper_key and pref in ("auto", "serper"):
            provider_chain.append(("serper", lambda: _search_serper(query, serper_key)))
        if openai_key and pref in ("auto", "openai"):
            provider_chain.append(("openai", lambda: _search_openai_responses(query, openai_key, today_label)))

        # When only OpenAI is available in auto mode, race eligible fast knowledge lookups
        # (Wikidata live incumbent ~1.2s / Wikipedia historical date ~0.6s) in parallel with OpenAI
        # so simple factual lookups finish 3-5x faster with 0ms penalty if fast-path returns None!
        if (
            pref == "auto"
            and len(provider_chain) == 1
            and provider_chain[0][0] == "openai"
            and (
                (_INCUMBENT_FAST_RE.search(query) and not _INCUMBENT_BLOCK_RE.search(query))
                or (_is_historical_or_date_query(query) and not _HISTORICAL_BLOCK_RE.search(query))
            )
        ):
            pool = ThreadPoolExecutor(max_workers=2)
            try:
                fut_fast = pool.submit(_try_fast_knowledge_search, query, cancel_event)
                fut_oai = pool.submit(_search_openai_responses, query, openai_key, today_label)
                pending = {fut_fast, fut_oai}
                winner: Optional[Dict[str, Any]] = None
                while pending and winner is None and not cancel_event.is_set():
                    done, pending = futures_wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                    for fut in done:
                        try:
                            cand = fut.result()
                        except Exception:
                            cand = None
                        if cand:
                            winner = cand
                            break
                if cancel_event.is_set():
                    return {"cancelled": True}
                if winner:
                    payload = {
                        "query": query,
                        "as_of": today_iso,
                        "live": True,
                        **winner,
                    }
                    if cache_key:
                        with _WEB_SEARCH_CACHE_LOCK:
                            if len(_WEB_SEARCH_CACHE) > 128:
                                _WEB_SEARCH_CACHE.clear()
                            _WEB_SEARCH_CACHE[cache_key] = (time.monotonic(), dict(payload))
                    return payload
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        else:
            for _, fn in provider_chain:
                if cancel_event.is_set():
                    return {"cancelled": True}
                api_res = fn()
                if api_res:
                    payload = {
                        "query": query,
                        "as_of": today_iso,
                        "live": True,
                        **api_res,
                    }
                    if cache_key:
                        with _WEB_SEARCH_CACHE_LOCK:
                            if len(_WEB_SEARCH_CACHE) > 128:
                                _WEB_SEARCH_CACHE.clear()
                            _WEB_SEARCH_CACHE[cache_key] = (time.monotonic(), dict(payload))
                    return payload

    # 2. Zero-API-key fallback: parallel Wikidata P580 + cleaned Wikipedia top-2 + Google News RSS
    sub_queries = _expand_compound_query(query)
    if len(sub_queries) == 1:
        snippets = _search_single_query(sub_queries[0], cancel_event, max_news=3)
        if snippets:
            payload = {
                "query": query,
                "as_of": today_iso,
                "live": True,
                "provider": "wiki_news_fallback",
                "results": snippets[:4],
            }
            if cache_key:
                with _WEB_SEARCH_CACHE_LOCK:
                    _WEB_SEARCH_CACHE[cache_key] = (time.monotonic(), dict(payload))
            return payload
        return {"query": query, "live": False, "summary": f"No live search results found for '{query}'."}

    # Parallel multi-entity lookup (e.g., UK + Canada + Norway simultaneously!)
    grouped: Dict[str, List[str]] = {}
    with ThreadPoolExecutor(max_workers=min(4, len(sub_queries))) as pool:
        futs = [(sq, pool.submit(_search_single_query, sq, cancel_event, 2)) for sq in sub_queries]
        for sq, fut in futs:
            res_list = fut.result()
            if res_list:
                grouped[sq] = res_list[:3]

    if grouped:
        payload = {
            "query": query,
            "as_of": today_iso,
            "live": True,
            "provider": "wiki_news_fallback",
            "sub_results": grouped,
        }
        if cache_key:
            with _WEB_SEARCH_CACHE_LOCK:
                _WEB_SEARCH_CACHE[cache_key] = (time.monotonic(), dict(payload))
        return payload
    return {"query": query, "live": False, "summary": f"No live search results found for '{query}'."}


def tool_wiki_summary(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Fetch a concise Wikipedia summary for a topic, place, or person."""
    topic = str(args.get("topic", args.get("query", args.get("raw", args.get("value", ""))))).strip()
    if not topic:
        return {"error": "No topic provided."}
    if progress_cb:
        progress_cb(f"looking up {topic} on Wikipedia")
    if cancel_event.is_set():
        return {"cancelled": True}

    summ = _http_get_json(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(topic.replace(' ', '_'))}",
        timeout=3.0,
    )
    if not summ or not summ.get("extract"):
        # Search for closest title
        sr = _http_get_json(
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode({"action": "opensearch", "search": topic, "limit": 1, "format": "json"}),
            timeout=3.0,
        )
        if isinstance(sr, list) and len(sr) >= 2 and sr[1]:
            summ = _http_get_json(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(str(sr[1][0]).replace(' ', '_'))}",
                timeout=3.0,
            )
    if summ and summ.get("extract"):
        return {
            "title": summ.get("title", topic),
            "summary": str(summ["extract"])[:450],
        }
    return {"topic": topic, "summary": f"Could not find a Wikipedia article for '{topic}'."}


_WORLD_FACT_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_WORLD_FACT_CACHE_LOCK = threading.Lock()
_WORLD_FACT_TTL_S = 300.0
_WORLD_FACT_DB_PATH = Path("artifacts/world_facts_cache.sqlite")
_WORLD_FACT_DB_LOCK = threading.Lock()


def _sqlite_cache_get(key: str) -> Optional[Dict[str, Any]]:
    """Read a non-expired cached world fact from persistent SQLite (<1 ms across restarts)."""
    if not _WORLD_FACT_DB_PATH.exists():
        return None
    import sqlite3

    now = time.time()
    try:
        with _WORLD_FACT_DB_LOCK:
            con = sqlite3.connect(str(_WORLD_FACT_DB_PATH), timeout=1.0)
            try:
                row = con.execute(
                    "SELECT payload, expires_at FROM world_facts WHERE key = ?",
                    (key,),
                ).fetchone()
            finally:
                con.close()
        if row and float(row[1]) > now:
            data = json.loads(row[0])
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return None


def _sqlite_cache_put(key: str, payload: Dict[str, Any], ttl_sec: float = 21600.0) -> None:
    """Persist a verified live world fact to SQLite for instant recall across sessions."""
    import sqlite3

    try:
        _WORLD_FACT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        with _WORLD_FACT_DB_LOCK:
            con = sqlite3.connect(str(_WORLD_FACT_DB_PATH), timeout=1.0)
            try:
                con.execute(
                    "CREATE TABLE IF NOT EXISTS world_facts ("
                    "key TEXT PRIMARY KEY, payload TEXT NOT NULL, expires_at REAL NOT NULL)"
                )
                con.execute(
                    "INSERT OR REPLACE INTO world_facts (key, payload, expires_at) VALUES (?, ?, ?)",
                    (key, json.dumps(payload, ensure_ascii=False), now + float(ttl_sec)),
                )
                # Keep table bounded
                con.execute("DELETE FROM world_facts WHERE expires_at < ?", (now,))
                con.commit()
            finally:
                con.close()
    except Exception:
        pass


_COMPANY_ROLE_RE = re.compile(
    r"(?:who(?:'s|\s+is|\s+are)?\s+(?:the\s+)?)?(?:current\s+)?"
    r"(?:ceo|chief\s+executive(?:\s+officer)?|founder|founders|co-?founder|chairman|chairperson|president|head|owner|leader)"
    r"\s+(?:of|at)\s+([A-Za-z0-9&.,' \-]{2,45})",
    re.IGNORECASE,
)
_NEWS_INTENT_RE = re.compile(
    r"\b(news|headlines|breaking|latest\s+(?:news|update|updates|happening)|today(?:'s)?\s+news|"
    r"what\s+happened\s+(?:today|yesterday|this\s+week)|score|match\s+result|won\s+yesterday)\b",
    re.IGNORECASE,
)


def _extract_company_role_target(query: str) -> Optional[str]:
    """Extract organization name for corporate leadership queries (e.g. 'CEO of OpenAI' -> 'OpenAI')."""
    m = _COMPANY_ROLE_RE.search(str(query or "").strip())
    if not m:
        return None
    target = m.group(1).strip(" ?.,!\"'")
    # Exclude country/political offices handled better by officeholder pages (e.g. 'President of France')
    low = target.lower()
    if any(
        pol in query.lower()
        for pol in ("prime minister", "chief minister", "monarch", "king ", "queen ", "governor", "mayor", "chancellor")
    ):
        return None
    if low in {
        "france", "india", "united states", "us", "usa", "uk", "united kingdom",
        "canada", "russia", "china", "germany", "japan", "brazil", "mexico",
        "ukraine", "israel", "italy", "spain", "australia", "south korea",
    }:
        return None
    return target if len(target) >= 2 else None


def _fetch_google_news_rss(
    query: str,
    cancel_event: threading.Event,
    max_items: int = 5,
) -> Optional[Dict[str, Any]]:
    """Fast (~300-600 ms) zero-API-key live news headlines via Google News RSS."""
    if cancel_event.is_set():
        return None
    import xml.etree.ElementTree as ET

    q = str(query or "").strip()
    if not q or q.lower() in {"top", "headlines", "today", "latest", "world", "breaking", "news", "latest news"}:
        url = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"
    else:
        url = (
            "https://news.google.com/rss/search?"
            + urllib.parse.urlencode({"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"})
        )
    xml_text = _http_get_text(url, timeout=2.8)
    if not xml_text or cancel_event.is_set():
        return None
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return None
    items: List[str] = []
    for item in root.findall(".//item")[:max_items]:
        title = " ".join((item.findtext("title") or "").split())
        pub = " ".join((item.findtext("pubDate") or "").split())
        # Shorten pubDate e.g. 'Sat, 19 Dec 2026 18:00:00 GMT' -> '19 Dec 2026'
        date_m = re.search(r"\d{1,2}\s+[A-Za-z]{3}\s+\d{4}", pub)
        date_str = f" ({date_m.group(0)})" if date_m else ""
        if title:
            items.append(f"{title}{date_str}")
    if not items:
        return None
    return {
        "query": q or "top headlines",
        "live": True,
        "source": "google_news:rss",
        "headlines": items,
        "fact": " | ".join(items[:4]),
    }


def tool_latest_news(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Fetch live breaking news & top headlines on any topic (zero API key, ~300-600 ms)."""
    topic = str(args.get("topic", args.get("query", args.get("raw", args.get("value", ""))))).strip()
    if progress_cb:
        progress_cb(f"checking live news for {topic or 'top headlines'}")
    if cancel_event.is_set():
        return {"cancelled": True}

    cache_key = "news:" + _normalize_search_cache_key(topic or "top")
    cached = _sqlite_cache_get(cache_key)
    if cached:
        cached["cached"] = True
        return cached

    res = _fetch_google_news_rss(topic, cancel_event, max_items=5)
    if res:
        _sqlite_cache_put(cache_key, res, ttl_sec=900.0)  # 15-min TTL for live news
        return res
    return tool_web_search({"query": f"{topic} latest news".strip()}, cancel_event, progress_cb=progress_cb)


def _clean_wikitext_value(raw: str) -> str:
    """Strip MediaWiki links, refs, templates, and HTML tags into crisp plain text."""
    s = str(raw or "")
    s = re.sub(r"<ref[^>]*>[\s\S]*?</ref>", "", s, flags=re.IGNORECASE)
    s = re.sub(r"<ref[^/>]*/>", "", s, flags=re.IGNORECASE)
    s = re.sub(r"<!--[\s\S]*?-->", "", s)
    # Replace [[Target|Display]] -> Display and [[Target]] -> Target
    s = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    # Unwrap list templates like {{ubl|Elon Musk|Sam Altman|...}} -> "Elon Musk, Sam Altman, ..."
    def _unwrap_list(m: re.Match) -> str:
        items = [p.strip() for p in m.group(1).split("|") if p.strip() and "=" not in p]
        return ", ".join(items)
    s = re.sub(r"\{\{(?:ubl|unbulleted\s+list|plainlist|hlist|flatlist)\s*\|([^{}]+)\}\}", _unwrap_list, s, flags=re.IGNORECASE)
    # Unwrap simple date / nowrap / small templates
    s = re.sub(r"\{\{(?:nowrap|small|abbr|lang\|[^|}]+)\|([^}]+)\}\}", r"\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"'{2,}", "", s)
    return " ".join(s.split()).strip(" ,;|")


def _extract_infobox_facts(wikitext: str, title: str) -> Dict[str, str]:
    """Extract crisp structured live facts (incumbent, since, CEO/key_people, capital, elevation, population) from section 0."""
    if not wikitext:
        return {}
    # Strip <ref> blocks first so citation parameters (|last=...) never confuse infobox field boundaries!
    wt = re.sub(r"<ref[^>]*>[\s\S]*?</ref>", "", wikitext, flags=re.IGNORECASE)
    wt = re.sub(r"<ref[^/>]*/>", "", wt, flags=re.IGNORECASE)
    facts: Dict[str, str] = {}

    def _first_field(*names: str) -> str:
        pat = r"^\s*\|\s*(?:" + "|".join(names) + r")\s*=\s*([^\n]+)"
        m = re.search(pat, wt, flags=re.IGNORECASE | re.MULTILINE)
        return _clean_wikitext_value(m.group(1)) if m else ""

    inc = _first_field("incumbent", "officeholder", "chief_minister", "head_of_government")
    since = _first_field("incumbent_since", "incumbentsince", "since")
    if inc and not inc.lower().startswith(("vacant", "none", "n/a")):
        facts["incumbent"] = f"{inc} (in office since {since})" if since else inc

    # Multi-line key_people block (e.g. CEO of OpenAI/Apple/Google)
    kp_m = re.search(
        r"^\s*\|\s*key_people\s*=\s*([\s\S]{1,900}?)(?=\n\s*\|\s*[a-z_]+\s*=|\n\}\})",
        wt,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if kp_m:
        raw_kp = kp_m.group(1)
        kp_lines = [_clean_wikitext_value(ln.lstrip("|* ")) for ln in raw_kp.splitlines()]
        kp_clean = [
            ln
            for ln in kp_lines
            if ln and not ln.lower().startswith(("{{", "}}", "unbulleted", "plainlist", "ubl", "class="))
        ]
        if kp_clean:
            facts["key_people"] = "; ".join(kp_clean[:4])

    for label, field_names in (
        ("founder", ("founder", "founders")),
        ("capital", ("capital",)),
        ("elevation", ("elevation_m", "elevation")),
        ("population", ("population_estimate", "population_census", "population_total")),
    ):
        val = _first_field(*field_names)
        if val:
            facts[label] = val
    return facts


def _wiki_single_rtt_extract(query: str, cancel_event: threading.Event) -> Optional[Dict[str, Any]]:
    """Single HTTP round-trip Wikipedia search + section-0 infobox facts + intro extract."""
    if cancel_event.is_set():
        return None
    wiki_q = _clean_wiki_search_query(query) or query
    d = _http_get_json(
        "https://en.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode(
            {
                "action": "query",
                "generator": "search",
                "gsrsearch": wiki_q,
                "gsrlimit": 2,
                "prop": "revisions|extracts|description",
                "rvprop": "content",
                "rvsection": 0,
                "rvslots": "main",
                "exintro": 1,
                "explaintext": 1,
                "exchars": 1000,
                "format": "json",
                "formatversion": 2,
            }
        ),
        timeout=2.6,
    )
    pages_list = (d or {}).get("query", {}).get("pages", []) if isinstance(d, dict) else []
    if not pages_list or cancel_event.is_set():
        return None
    best = sorted(pages_list, key=lambda h: int(h.get("index", 99)))[0]
    extract = " ".join(str(best.get("extract") or "").split())
    title = str(best.get("title") or "").strip()
    desc = str(best.get("description") or "").strip()
    wt = (((best.get("revisions") or [{}])[0]).get("slots") or {}).get("main", {}).get("content", "")
    ibox = _extract_infobox_facts(wt, title)

    parts: List[str] = []
    if ibox.get("incumbent"):
        parts.append(f"The current {title} is {ibox['incumbent']}.")
    if ibox.get("key_people"):
        parts.append(f"Key leadership of {title}: {ibox['key_people']}.")
    if ibox.get("founder"):
        parts.append(f"Founder(s) of {title}: {ibox['founder']}.")
    for k in ("capital", "elevation", "population"):
        if ibox.get(k):
            parts.append(f"{k.capitalize()}: {ibox[k]}.")
    if extract:
        parts.append(extract[:850])

    if not parts:
        return None
    return {
        "provider": "wikipedia:infobox+extract" if ibox else "wikipedia:single_rtt",
        "title": title,
        "description": desc,
        "has_incumbent": bool(ibox.get("incumbent") or ibox.get("key_people")),
        "answer": " ".join(parts)[:1050],
    }


def _wiki_rest_direct_summary(topic: str, cancel_event: threading.Event) -> Optional[Dict[str, Any]]:
    """Fast direct REST summary when query is already a crisp entity/topic title (~150-250 ms warm)."""
    if cancel_event.is_set():
        return None
    clean = _clean_wiki_search_query(topic) or topic
    if not clean or len(clean.split()) > 6:
        return None
    summ = _http_get_json(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(clean.replace(' ', '_'))}",
        timeout=2.0,
    )
    if not summ or not summ.get("extract") or summ.get("type") == "disambiguation":
        return None
    return {
        "provider": "wikipedia:rest_direct",
        "title": str(summ.get("title") or clean),
        "description": str(summ.get("description") or ""),
        "answer": " ".join(str(summ["extract"]).split())[:480],
    }


def _fetch_wiki_person_predecessor(person_name: str, cancel_event: threading.Event) -> Optional[str]:
    """Fetch `| preceded =` / `| predecessor =` from a Wikipedia person's section-0 infobox (~200 ms warm)."""
    if not person_name or cancel_event.is_set():
        return None
    d = _http_get_json(
        "https://en.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode(
            {
                "action": "query",
                "titles": person_name,
                "redirects": 1,
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "rvsection": 0,
                "format": "json",
            }
        ),
        timeout=2.2,
    )
    pages = (d or {}).get("query", {}).get("pages", {}) if isinstance(d, dict) else {}
    for pg in pages.values():
        wt = ((pg.get("revisions") or [{}])[0].get("slots", {}).get("main", {}).get("*") or "")
        if not wt:
            continue
        wt_clean = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^/>]*/\s*>", "", wt, flags=re.DOTALL | re.IGNORECASE)
        m = re.search(r"^\s*\|\s*(?:preceded|predecessor)\d*\s*=\s*(.+)$", wt_clean, flags=re.MULTILINE | re.IGNORECASE)
        if m:
            val = _clean_wikitext_value(m.group(1))
            if val and val.lower() not in ("none", "office established", "position established"):
                return val[:120]
    return None


def tool_world_fact(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Ultra-fast live world-fact lookup racing Wikidata live incumbents + Wikipedia single-RTT + REST summary.

    Solves current officeholders (Prime Ministers, Presidents, Monarchs, CEOs), capitals, populations,
    science, geography, history, and biographies in ~200-500 ms over pre-warmed keep-alive sockets,
    with automatic fallback to `tool_web_search` if Wikipedia/Wikidata miss.
    """
    query = str(
        args.get(
            "query",
            args.get(
                "q",
                args.get(
                    "search_query",
                    args.get("topic", args.get("question", args.get("raw", args.get("value", args.get("text", ""))))),
                ),
            ),
        )
    ).strip()
    if not query:
        return {"error": "No query provided."}
    if cancel_event.is_set():
        return {"cancelled": True}

    # Expand common Indian/global office abbreviations BEFORE cache & lookup so "current CM of Andhra Pradesh"
    # resolves identically to "current Chief Minister of Andhra Pradesh"!
    query = re.sub(r"\bCM\b(?=\s+(?:of|in|for)\b)", "Chief Minister", query, flags=re.IGNORECASE)
    query = re.sub(r"\bPM\b(?=\s+(?:of|in|for)\b)", "Prime Minister", query, flags=re.IGNORECASE)
    query = re.sub(r"\b(current|previous|former|new|present)\s+CM\b", r"\1 Chief Minister", query, flags=re.IGNORECASE)
    query = re.sub(r"\b(current|previous|former|new|present)\s+PM\b", r"\1 Prime Minister", query, flags=re.IGNORECASE)

    sub_queries = _expand_compound_query(query)
    cache_prefix = "v8cmp:" if len(sub_queries) > 1 else "v6:"
    cache_key = cache_prefix + _normalize_search_cache_key(query)
    now = time.monotonic()
    with _WORLD_FACT_CACHE_LOCK:
        cached = _WORLD_FACT_CACHE.get(cache_key)
        if cached and (now - cached[0]) < _WORLD_FACT_TTL_S:
            out = dict(cached[1])
            out["cached"] = True
            return out

    disk_cached = _sqlite_cache_get(cache_key)
    if disk_cached:
        disk_cached["cached"] = True
        with _WORLD_FACT_CACHE_LOCK:
            _WORLD_FACT_CACHE[cache_key] = (now, disk_cached)
        return disk_cached

    if progress_cb:
        progress_cb(f"looking up {query}")

    # Fast lane 0: Compound multi-entity query (e.g. "current Prime Minister of the UK, Norway, and France")
    # Fan out in parallel across every entity so ALL answers arrive in ~1 single RTT!
    if len(sub_queries) > 1:
        sub_results: List[Optional[Dict[str, Any]]] = [None] * len(sub_queries)
        pool_cmp = ThreadPoolExecutor(max_workers=min(5, len(sub_queries)))
        try:
            fmap = {
                pool_cmp.submit(tool_world_fact, {"query": sq}, cancel_event, None): idx
                for idx, sq in enumerate(sub_queries)
            }
            for fut in fmap:
                idx = fmap[fut]
                try:
                    sub_results[idx] = fut.result(timeout=4.5)
                except Exception:
                    sub_results[idx] = None
        finally:
            pool_cmp.shutdown(wait=False, cancel_futures=True)

        facts_list: List[str] = []
        items_out: List[Dict[str, Any]] = []
        for sq, sr in zip(sub_queries, sub_results):
            if isinstance(sr, dict) and sr.get("fact"):
                facts_list.append(str(sr["fact"]))
                items_out.append({"query": sq, "fact": str(sr["fact"]), "source": sr.get("source", "")})
        if facts_list:
            combined = {
                "query": query,
                "live": True,
                "source": "world_fact:compound_parallel",
                "fact": " | ".join(facts_list),
                "facts": items_out,
            }
            if len(facts_list) == len(sub_queries):
                _sqlite_cache_put(cache_key, combined, ttl_sec=21600.0)
                with _WORLD_FACT_CACHE_LOCK:
                    _WORLD_FACT_CACHE[cache_key] = (time.monotonic(), combined)
            return combined

    # Fast lane 1: Breaking news / current events -> Google News RSS (~350 ms)
    if _NEWS_INTENT_RE.search(query):
        news_res = _fetch_google_news_rss(query, cancel_event, max_items=4)
        if news_res:
            _sqlite_cache_put(cache_key, news_res, ttl_sec=900.0)
            with _WORLD_FACT_CACHE_LOCK:
                _WORLD_FACT_CACHE[cache_key] = (time.monotonic(), news_res)
            return news_res

    # Fast lane 2: Corporate leadership ('CEO of OpenAI' / 'CEO of Apple' -> query company infobox directly!)
    company_target = _extract_company_role_target(query)
    if company_target:
        comp_res = _wiki_single_rtt_extract(company_target, cancel_event)
        if not comp_res or not comp_res.get("has_incumbent"):
            # Disambiguate ambiguous names like Apple (fruit), Amazon (river), Meta, Oracle, Shell
            comp_res2 = _wiki_single_rtt_extract(f"{company_target} company", cancel_event)
            if comp_res2 and comp_res2.get("answer"):
                comp_res = comp_res2
        if comp_res and comp_res.get("answer"):
            chosen_comp = {
                "query": query,
                "live": True,
                "source": f"{comp_res['provider']}:company",
                "title": comp_res.get("title", company_target),
                "fact": comp_res["answer"],
            }
            _sqlite_cache_put(cache_key, chosen_comp, ttl_sec=21600.0)
            with _WORLD_FACT_CACHE_LOCK:
                _WORLD_FACT_CACHE[cache_key] = (time.monotonic(), chosen_comp)
            return chosen_comp

    is_incumbent = bool(_INCUMBENT_FAST_RE.search(query) and not _INCUMBENT_BLOCK_RE.search(query))

    # Race Wikipedia single-RTT (w/ section-0 infobox!) + Wikidata live incumbent + REST summary in parallel;
    # return IMMEDIATELY on the first authoritative hit!
    chosen: Optional[Dict[str, Any]] = None
    backup_wiki: Optional[Dict[str, Any]] = None
    pool = ThreadPoolExecutor(max_workers=3)
    try:
        from concurrent.futures import as_completed

        futs: Dict[Any, str] = {}
        futs[pool.submit(_wiki_single_rtt_extract, query, cancel_event)] = "wiki"
        if is_incumbent:
            futs[pool.submit(_search_fast_wikidata_incumbent, query, cancel_event)] = "wikidata"
        else:
            futs[pool.submit(_wiki_rest_direct_summary, query, cancel_event)] = "rest"

        for fut in as_completed(list(futs.keys()), timeout=3.0):
            kind = futs[fut]
            try:
                res = fut.result()
            except Exception:
                res = None
            if not res or not res.get("answer"):
                continue
            if kind == "wikidata":
                chosen = {
                    "query": query,
                    "live": True,
                    "source": res["provider"],
                    "fact": res["answer"],
                }
                break
            if kind == "wiki":
                if not is_incumbent:
                    chosen = {
                        "query": query,
                        "live": True,
                        "source": res["provider"],
                        "title": res.get("title", ""),
                        "fact": res["answer"],
                    }
                    break
                # For officeholder / predecessor queries, hold Wikipedia as instant fallback while letting
                # Wikidata return BOTH current incumbent AND previous officeholders!
                if backup_wiki is None or res.get("has_incumbent"):
                    backup_wiki = res
            if kind == "rest" and not is_incumbent:
                chosen = {
                    "query": query,
                    "live": True,
                    "source": res["provider"],
                    "title": res.get("title", ""),
                    "fact": res["answer"],
                }
                break
    except Exception:
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if chosen is None and backup_wiki is not None:
        # If this is an officeholder query and Wikipedia only returned a generic job description with NO incumbent name,
        # skip it so we fall back cleanly to universal live web_search instead of feeding a useless intro to the LLM!
        if is_incumbent and not backup_wiki.get("has_incumbent") and not re.search(r"The current .+? is ", str(backup_wiki.get("answer", ""))):
            backup_wiki = None

    if chosen is None and backup_wiki is not None:
        fact_txt = str(backup_wiki["answer"])
        # If Wikipedia infobox gave an incumbent without predecessor info, grab `| preceded =` from the incumbent's page (~200 ms)
        if is_incumbent and "previous:" not in fact_txt.lower():
            m_inc = re.search(r"The current .+? is ([^()\n;]+?)(?:\s*\(|$)", fact_txt)
            if m_inc and not cancel_event.is_set():
                inc_name = m_inc.group(1).strip(" .")
                pred = _fetch_wiki_person_predecessor(inc_name, cancel_event)
                if pred:
                    # Insert `; previous: <pred>` right after the first closing `)` or end of incumbent sentence
                    m_sent = re.search(r"\)\.", fact_txt[m_inc.end(1) :])
                    if m_sent:
                        ins = m_inc.end(1) + m_sent.end()
                        head = fact_txt[:ins].rstrip(". ")
                        tail = fact_txt[ins:].strip()
                        fact_txt = f"{head}; previous: {pred}. {tail}".strip()
                    else:
                        fact_txt = f"{fact_txt}; previous: {pred}."
        # Keep incumbent facts crisp so LLM KV cache stays lean and conversational
        if is_incumbent and len(fact_txt) > 380:
            fact_txt = fact_txt[:380].rsplit(".", 1)[0] + "."
        chosen = {
            "query": query,
            "live": True,
            "source": backup_wiki["provider"],
            "title": backup_wiki.get("title", ""),
            "fact": fact_txt,
        }

    if chosen is None and not cancel_event.is_set():
        # Fallback to full web_search (news / live prices / non-Wikipedia facts)
        return tool_web_search({"query": query}, cancel_event, progress_cb=progress_cb)

    if chosen is not None:
        ttl = 21600.0 if is_incumbent else 86400.0
        _sqlite_cache_put(cache_key, chosen, ttl_sec=ttl)
        with _WORLD_FACT_CACHE_LOCK:
            if len(_WORLD_FACT_CACHE) > 256:
                _WORLD_FACT_CACHE.clear()
            _WORLD_FACT_CACHE[cache_key] = (time.monotonic(), chosen)
        return chosen
    return {"cancelled": True}


_LOCAL_TIME_ALIASES = {"", "local", "here", "current", "local time", "my location", "my city", "today", "system"}


def tool_get_time(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Return exact current local time and date for any city or timezone (or the Mac's own local timezone)."""
    loc = str(args.get("city", args.get("timezone", args.get("location", args.get("raw", args.get("value", "")))))).strip()
    if loc.lower() in _LOCAL_TIME_ALIASES:
        now = datetime.datetime.now().astimezone()
        return {
            "location": "local time",
            "time": now.strftime("%I:%M %p").lstrip("0"),
            "date": now.strftime("%A, %B %d, %Y"),
            "timezone": str(now.tzinfo),
        }
    tz_name = _CITY_TIMEZONES.get(loc.lower()) or loc
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = datetime.datetime.now().astimezone().tzinfo
        tz_name = str(tz)
    now = datetime.datetime.now(tz)
    return {
        "location": loc,
        "timezone": tz_name,
        "time": now.strftime("%I:%M %p").lstrip("0"),
        "date": now.strftime("%A, %B %d, %Y"),
    }


_SAFE_OPS: Dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_SAFE_FUNCS: Dict[str, Any] = {
    "sqrt": math.sqrt,
    "round": round,
    "abs": abs,
    "pow": pow,
    "min": min,
    "max": max,
}


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_math_node(node.left), _eval_math_node(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_math_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        fn_args = [_eval_math_node(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*fn_args))
    raise ValueError("Unsupported math expression")


def tool_calculate(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Evaluate a mathematical expression safely (arithmetic, percentages, margins, rates per mile)."""
    expr = str(args.get("expression", args.get("expr", args.get("raw", args.get("value", ""))))).strip()
    if not expr:
        return {"error": "No math expression provided."}
    clean = expr.replace(",", "").replace("$", "").replace("%", "/100").replace("^", "**")
    try:
        tree = ast.parse(clean, mode="eval")
        val = _eval_math_node(tree.body)
        formatted = f"{int(val):,}" if abs(val - round(val)) < 1e-9 else f"{val:,.4f}".rstrip("0").rstrip(".")
        return {"expression": expr, "result": formatted}
    except Exception as exc:
        return {"expression": expr, "error": f"Could not evaluate expression: {exc}"}


def tool_convert_units(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Convert between common length, weight, volume, speed, and temperature units."""
    try:
        val = float(args.get("value", 0.0))
    except Exception:
        return {"error": "Invalid numeric value."}
    frm = str(args.get("from_unit", args.get("from", ""))).strip().lower()
    to = str(args.get("to_unit", args.get("to", ""))).strip().lower()

    aliases = {
        "mile": "mi", "miles": "mi", "mi": "mi",
        "km": "km", "kilometer": "km", "kilometers": "km", "kilometres": "km",
        "ft": "ft", "foot": "ft", "feet": "ft",
        "m": "m", "meter": "m", "meters": "m", "metre": "m",
        "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
        "kg": "kg", "kilogram": "kg", "kilograms": "kg",
        "oz": "oz", "ounce": "oz", "ounces": "oz",
        "g": "g", "gram": "g", "grams": "g",
        "gal": "gal", "gallon": "gal", "gallons": "gal",
        "l": "l", "liter": "l", "liters": "l", "litre": "l",
        "mph": "mph", "kph": "kph", "km/h": "kph", "kmh": "kph",
        "f": "f", "fahrenheit": "f", "°f": "f",
        "c": "c", "celsius": "c", "°c": "c",
    }
    u1, u2 = aliases.get(frm, frm), aliases.get(to, to)

    if u1 == "f" and u2 == "c":
        res = (val - 32.0) * 5.0 / 9.0
    elif u1 == "c" and u2 == "f":
        res = val * 9.0 / 5.0 + 32.0
    else:
        factors: Dict[Tuple[str, str], float] = {
            ("mi", "km"): 1.609344, ("km", "mi"): 1.0 / 1.609344,
            ("ft", "m"): 0.3048, ("m", "ft"): 1.0 / 0.3048,
            ("lb", "kg"): 0.45359237, ("kg", "lb"): 1.0 / 0.45359237,
            ("oz", "g"): 28.349523, ("g", "oz"): 1.0 / 28.349523,
            ("gal", "l"): 3.785411784, ("l", "gal"): 1.0 / 3.785411784,
            ("mph", "kph"): 1.609344, ("kph", "mph"): 1.0 / 1.609344,
        }
        if u1 == u2:
            res = val
        elif (u1, u2) in factors:
            res = val * factors[(u1, u2)]
        else:
            return {"error": f"Unsupported unit conversion from '{frm}' to '{to}'."}
    return {"input": f"{val} {frm}", "result": f"{round(res, 2)} {to}"}


def tool_set_timer(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run a real interruptible background countdown timer and notify when complete."""
    raw_sec = args.get("seconds", args.get("duration_seconds", 0))
    raw_min = args.get("minutes", 0)
    try:
        total_sec = float(raw_sec or 0) + 60.0 * float(raw_min or 0)
    except Exception:
        total_sec = 10.0
    total_sec = max(1.0, min(total_sec, 3600.0))
    label = str(args.get("label", "Timer")).strip() or "Timer"

    t0 = time.monotonic()
    while True:
        rem = total_sec - (time.monotonic() - t0)
        if rem <= 0.0:
            break
        if progress_cb:
            progress_cb(f"{int(math.ceil(rem))}s remaining on {label}")
        if cancel_event.wait(timeout=min(1.0, rem)):
            return {"cancelled": True, "label": label}
    return {"label": label, "status": "Timer finished!", "duration_seconds": int(round(total_sec))}


def tool_save_note(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Save a quick persistent note or reminder locally to `artifacts/voice_notes.json`."""
    content = str(args.get("text", args.get("note", args.get("content", "")))).strip()
    if not content:
        return {"error": "No note text provided."}
    NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    notes: List[Dict[str, str]] = []
    if NOTES_PATH.exists():
        try:
            notes = json.loads(NOTES_PATH.read_text(encoding="utf-8"))
        except Exception:
            notes = []
    entry = {
        "id": f"note_{len(notes) + 1}",
        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "text": content,
    }
    notes.append(entry)
    NOTES_PATH.write_text(json.dumps(notes[-50:], indent=2), encoding="utf-8")
    return {"saved": True, "note": entry, "total_notes": len(notes)}


def tool_read_notes(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Read saved persistent voice notes/reminders."""
    limit = int(args.get("limit", 5))
    if not NOTES_PATH.exists():
        return {"count": 0, "notes": []}
    try:
        notes = json.loads(NOTES_PATH.read_text(encoding="utf-8"))
    except Exception:
        notes = []
    return {"count": len(notes), "notes": notes[-max(1, limit) :]}


def tool_system_status(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Check local Mac CPU load, free disk space, and battery level."""
    load1, _, _ = os.getloadavg()
    disk = shutil.disk_usage("/")
    free_gb = round(disk.free / (1024.0 ** 3), 1)
    battery = "unknown"
    try:
        out = subprocess.check_output(["pmset", "-g", "batt"], timeout=1.5).decode(errors="ignore")
        m = re.search(r"(\d+%[^;\n]*)", out)
        if m:
            battery = m.group(1).strip()
    except Exception:
        pass
    return {
        "cpu_load_1m": round(load1, 2),
        "disk_free": f"{free_gb} GB",
        "battery": battery,
    }


def tool_search_files(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Find files in the current workspace matching a keyword or filename pattern."""
    query = str(args.get("query", args.get("pattern", ""))).strip().lower()
    root = Path(".")
    matches: List[str] = []
    for p in root.rglob("*"):
        if cancel_event.is_set():
            return {"cancelled": True}
        if any(part.startswith(".") or part in {"__pycache__", "artifacts"} for part in p.parts):
            continue
        if p.is_file() and (not query or query in p.name.lower() or query in str(p).lower()):
            matches.append(str(p))
            if len(matches) >= 10:
                break
    return {"query": query, "count": len(matches), "files": matches}


def _haversine_miles(c1: Tuple[float, float], c2: Tuple[float, float]) -> float:
    r = 3958.8
    p1, p2 = math.radians(c1[0]), math.radians(c2[0])
    dp = math.radians(c2[0] - c1[0])
    dl = math.radians(c2[1] - c1[1])
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def tool_estimate_route(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Estimate highway road distance, driving hours, and commercial HOS days between two cities."""
    orig = str(args.get("origin", "")).strip()
    dest = str(args.get("destination", "")).strip()
    c1 = _CITY_COORDS.get(orig.split(",")[0].strip().lower())
    c2 = _CITY_COORDS.get(dest.split(",")[0].strip().lower())
    if not c1 or not c2:
        return {"origin": orig, "destination": dest, "error": "One or both cities not in local coordinate table."}
    road_miles = int(round(_haversine_miles(c1, c2) * 1.18))
    road_km = int(round(road_miles * 1.60934))
    drive_hrs = round(road_miles / 58.0, 1)
    hos_days = max(1, int(math.ceil(drive_hrs / 10.5)))
    return {
        "origin": orig,
        "destination": dest,
        "estimated_distance": f"{road_miles:,} miles ({road_km:,} km)",
        "estimated_drive_time": f"{drive_hrs} hours",
        "hos_driving_days": hos_days,
    }


# ---------------------------------------------------------------------------
# Code-First & Bash-Powered Workspace Tools (`run_bash`, `grep_files`, `read_file`)
# ---------------------------------------------------------------------------

_BASH_BLOCK_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"(?:^|[;&|]\s*)sudo\b", re.IGNORECASE), "sudo is blocked"),
    (re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(?:/\s*$|/\b|/\*|~|\$HOME|\.\s*$|\.\.)", re.IGNORECASE), "destructive rm target is blocked"),
    (re.compile(r"\b(?:mkfs|fdisk|diskutil\s+erase|shutdown|reboot|halt|poweroff)\b", re.IGNORECASE), "system administration command is blocked"),
    (re.compile(r"\bdd\s+if=", re.IGNORECASE), "raw disk dd is blocked"),
    (re.compile(r":\(\)\s*\{.*:\|:.*\}", re.IGNORECASE), "fork bomb pattern is blocked"),
    (re.compile(r"\b(?:curl|wget)\b[^|]*\|\s*(?:ba|z)?sh\b", re.IGNORECASE), "piping remote script to shell is blocked"),
    (re.compile(r">\s*/dev/(?:sd|disk|nvme|mem)", re.IGNORECASE), "writing to raw device is blocked"),
    (re.compile(r"\bgit\s+(?:push\s+.*--force|push\s+-f\b|reset\s+--hard\b|clean\s+-[a-zA-Z]*f)", re.IGNORECASE), "destructive git operation is blocked"),
    (re.compile(r"\bkill\s+-9\s+-1\b", re.IGNORECASE), "mass process kill is blocked"),
]

_WORKSPACE_IGNORE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "node_modules",
    "artifacts",
    "runs",
    ".DS_Store",
}


def is_safe_bash_command(command: str) -> Tuple[bool, str]:
    """Check whether a shell command passes safety guardrails for voice-triggered execution."""
    cmd = (command or "").strip()
    if not cmd:
        return False, "empty command"
    if len(cmd) > 2000:
        return False, "command exceeds 2000-character safety limit"
    for pat, reason in _BASH_BLOCK_PATTERNS:
        if pat.search(cmd):
            return False, reason
    return True, "ok"


def _resolve_workspace_path(rel_or_abs: str, workspace_root: Optional[Path] = None) -> Tuple[Optional[Path], Optional[str]]:
    root = (workspace_root or Path.cwd()).resolve()
    raw = (rel_or_abs or ".").strip()
    target = (Path(raw) if Path(raw).is_absolute() else (root / raw)).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None, f"Path '{raw}' escapes workspace root."
    return target, None


def tool_run_bash(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Execute a safe, timeout-bounded bash command inside the workspace (with `nova-tool` CLI on PATH)."""
    command = str(args.get("command", args.get("cmd", ""))).strip()
    ok, reason = is_safe_bash_command(command)
    if not ok:
        return {"command": command, "ok": False, "blocked": True, "error": f"Blocked unsafe command: {reason}"}

    cwd_arg = str(args.get("cwd", ".") or ".").strip()
    ws_root = Path.cwd().resolve()
    work_dir, err = _resolve_workspace_path(cwd_arg, ws_root)
    if err or work_dir is None or not work_dir.is_dir():
        return {"command": command, "ok": False, "error": err or f"Working directory not found: {cwd_arg}"}

    try:
        timeout_s = float(args.get("timeout", 10.0) or 10.0)
    except (TypeError, ValueError):
        timeout_s = 10.0
    timeout_s = max(1.0, min(20.0, timeout_s))

    env = dict(os.environ)
    bin_dir = str(ws_root / "bin")
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["NOVA_PYTHON"] = sys.executable
    env["NOVA_WORKSPACE"] = str(ws_root)

    if progress_cb:
        progress_cb(f"running bash: {command[:40]}")

    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(
            ["/bin/bash", "-lc", command],
            cwd=str(work_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except Exception as exc:
        return {"command": command, "ok": False, "error": f"Failed to start bash: {exc}"}

    timed_out = False
    cancelled = False
    deadline = t0 + timeout_s
    while proc.poll() is None:
        if cancel_event.is_set():
            cancelled = True
            break
        if time.monotonic() >= deadline:
            timed_out = True
            break
        time.sleep(0.04)

    if cancelled or timed_out:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            out_s, err_s = proc.communicate(timeout=1.0)
        except Exception:
            out_s, err_s = "", ""
        if cancelled:
            return {"command": command, "ok": False, "cancelled": True}
        return {
            "command": command,
            "ok": False,
            "timed_out": True,
            "timeout_s": timeout_s,
            "stdout": (out_s or "")[:1200].strip(),
            "stderr": (err_s or "")[:600].strip(),
            "error": f"Command timed out after {timeout_s:.0f}s.",
        }

    out_s, err_s = proc.communicate()
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    max_out = 2400
    max_err = 800
    truncated = len(out_s or "") > max_out or len(err_s or "") > max_err
    stdout_clean = (out_s or "")[:max_out].strip()
    stderr_clean = (err_s or "")[:max_err].strip()
    return {
        "command": command,
        "ok": proc.returncode == 0,
        "exit_code": int(proc.returncode),
        "stdout": stdout_clean,
        "stderr": stderr_clean,
        "truncated": truncated,
        "elapsed_ms": elapsed_ms,
    }


def tool_grep_files(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Search file contents across the workspace using ripgrep (or Python regex fallback)."""
    pattern = str(args.get("pattern", args.get("query", ""))).strip()
    if not pattern:
        return {"error": "Missing required 'pattern' argument."}
    rel_path = str(args.get("path", ".") or ".").strip()
    glob_pat = str(args.get("glob", "") or "").strip()
    case_i = bool(args.get("case_insensitive", False))
    try:
        max_matches = max(1, min(50, int(args.get("max_matches", 25) or 25)))
    except (TypeError, ValueError):
        max_matches = 25

    ws_root = Path.cwd().resolve()
    target, err = _resolve_workspace_path(rel_path, ws_root)
    if err or target is None or not target.exists():
        return {"pattern": pattern, "path": rel_path, "error": err or f"Path not found: {rel_path}"}

    rg_bin = shutil.which("rg")
    matches: List[Dict[str, Any]] = []
    truncated = False

    if rg_bin:
        cmd = [rg_bin, "-n", "--no-heading", "--color", "never", "--max-filesize", "2M"]
        if case_i:
            cmd.append("-i")
        if glob_pat:
            cmd.extend(["-g", glob_pat])
        for ig in sorted(_WORKSPACE_IGNORE_DIRS):
            cmd.extend(["-g", f"!{ig}/**"])
        cmd.extend(["--", pattern, str(target)])
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=6.0)
            for ln in (res.stdout or "").splitlines():
                if cancel_event.is_set():
                    return {"cancelled": True}
                parts = ln.split(":", 2)
                if len(parts) < 3:
                    continue
                fpath, lno_s, text = parts
                try:
                    rel_f = str(Path(fpath).resolve().relative_to(ws_root))
                except Exception:
                    rel_f = fpath
                try:
                    lno = int(lno_s)
                except ValueError:
                    lno = 0
                matches.append({"file": rel_f, "line": lno, "text": text.strip()[:200]})
                if len(matches) >= max_matches:
                    truncated = True
                    break
        except Exception:
            rg_bin = None  # Fall through to Python implementation

    if not rg_bin:
        flags = re.IGNORECASE if case_i else 0
        try:
            rx = re.compile(pattern, flags)
        except re.error:
            rx = re.compile(re.escape(pattern), flags)
        files = [target] if target.is_file() else target.rglob("*")
        for fp in files:
            if cancel_event.is_set():
                return {"cancelled": True}
            if not fp.is_file():
                continue
            if any(part in _WORKSPACE_IGNORE_DIRS for part in fp.parts):
                continue
            if glob_pat and not fp.match(glob_pat):
                continue
            try:
                if fp.stat().st_size > 2_000_000:
                    continue
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            rel_f = str(fp.resolve().relative_to(ws_root))
            for lno, line in enumerate(txt.splitlines(), start=1):
                if rx.search(line):
                    matches.append({"file": rel_f, "line": lno, "text": line.strip()[:200]})
                    if len(matches) >= max_matches:
                        truncated = True
                        break
            if truncated:
                break

    return {
        "pattern": pattern,
        "path": rel_path,
        "match_count": len(matches),
        "matches": matches,
        "truncated": truncated,
    }


def tool_read_file(
    args: Dict[str, Any],
    cancel_event: threading.Event,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Read a line-bounded snippet of a workspace text file safely."""
    del cancel_event, progress_cb
    rel_path = str(args.get("path", args.get("file", ""))).strip()
    if not rel_path:
        return {"error": "Missing required 'path' argument."}
    ws_root = Path.cwd().resolve()
    target, err = _resolve_workspace_path(rel_path, ws_root)
    if err or target is None or not target.is_file():
        return {"path": rel_path, "error": err or f"File not found: {rel_path}"}
    try:
        start_line = max(1, int(args.get("start_line", 1) or 1))
    except (TypeError, ValueError):
        start_line = 1
    try:
        raw_end = args.get("end_line")
        end_line = int(raw_end) if raw_end is not None else (start_line + 99)
    except (TypeError, ValueError):
        end_line = start_line + 99
    end_line = max(start_line, min(start_line + 199, end_line))
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    chunk = lines[start_line - 1 : min(total, end_line)]
    numbered = "\n".join(f"{start_line + i}: {ln}" for i, ln in enumerate(chunk))
    if len(numbered) > 3200:
        numbered = numbered[:3200] + "\n... [truncated]"
    return {
        "path": str(target.relative_to(ws_root)),
        "start_line": start_line,
        "end_line": min(total, end_line),
        "total_lines": total,
        "content": numbered,
    }
