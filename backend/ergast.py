import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

ERGAST_BASE = "http://ergast.com/api/f1"
CACHE_TTL = 60 * 60  # 1 hour

BASE_DIR = Path(__file__).resolve().parent
FALLBACK_RACES_PATH = BASE_DIR / "races_fallback.json"
FALLBACK_STANDINGS_PATH = BASE_DIR / "standings_fallback.json"

_cache: Dict[str, Dict[str, Any]] = {"standings": {}, "races": {}}
_lock = asyncio.Lock()


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
async def _fetch_json(endpoint: str) -> Dict[str, Any]:
    url = f"{ERGAST_BASE}/{endpoint}"
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.json()


def _now() -> float:
    return time.time()


def _load_fallback(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


async def get_driver_standings(force: bool = False) -> List[Dict[str, Any]]:
    async with _lock:
        cached = _cache.get("standings", {})
        if cached and not force and (_now() - cached.get("ts", 0) < CACHE_TTL):
            return cached["data"]

    drivers: List[Dict[str, Any]] = []
    try:
        raw = await _fetch_json("current/driverStandings.json")
        standings = raw.get("MRData", {}).get("StandingsTable", {}).get("StandingsLists", [])
        if standings:
            for entry in standings[0].get("DriverStandings", []):
                driver = entry.get("Driver", {})
                constructors = entry.get("Constructors", [])
                constructor_name = constructors[0].get("name") if constructors else ""
                drivers.append(
                    {
                        "position": int(entry.get("position", 0)),
                        "points": float(entry.get("points", 0)),
                        "wins": int(entry.get("wins", 0)),
                        "driverId": driver.get("driverId"),
                        "code": driver.get("code"),
                        "givenName": driver.get("givenName"),
                        "familyName": driver.get("familyName"),
                        "constructor": constructor_name,
                        "nationality": driver.get("nationality"),
                    }
                )
    except Exception:
        drivers = []

    if not drivers:
        drivers = _load_fallback(FALLBACK_STANDINGS_PATH)

    async with _lock:
        _cache["standings"] = {"ts": _now(), "data": drivers}
    return drivers


async def get_race_schedule(force: bool = False) -> List[Dict[str, Any]]:
    async with _lock:
        cached = _cache.get("races", {})
        if cached and not force and (_now() - cached.get("ts", 0) < CACHE_TTL):
            return cached["data"]

    simplified: List[Dict[str, Any]] = []
    try:
        raw = await _fetch_json("current.json")
        races = raw.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        for race in races:
            simplified.append(
                {
                    "round": int(race.get("round", 0)),
                    "raceName": race.get("raceName"),
                    "circuitId": race.get("Circuit", {}).get("circuitId"),
                    "country": race.get("Circuit", {}).get("Location", {}).get("country"),
                    "date": race.get("date"),
                    "time": race.get("time"),
                    "url": race.get("url"),
                    "type": race.get("type") or "grand_prix",
                }
            )
    except Exception:
        simplified = []

    if not simplified:
        simplified = _load_fallback(FALLBACK_RACES_PATH)

    async with _lock:
        _cache["races"] = {"ts": _now(), "data": simplified}
    return simplified