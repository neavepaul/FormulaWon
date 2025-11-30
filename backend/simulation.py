import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np

RACE_POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
SPRINT_POINTS = [8, 7, 6, 5, 4, 3, 2, 1]


CONSTRUCTOR_BASE = {
    "red bull": 1.07,
    "ferrari": 1.03,
    "mercedes": 1.02,
    "mclaren": 1.04,
    "aston martin": 1.0,
    "rb": 0.97,
    "alpine": 0.96,
    "williams": 0.95,
    "haas": 0.94,
    "sauber": 0.93,
    "stake": 0.93,
}

CONSTRUCTOR_RELIABILITY = {
    "red bull": 0.02,
    "ferrari": 0.015,
    "mercedes": 0.02,
    "mclaren": 0.018,
    "aston martin": 0.01,
    "rb": 0.0,
    "alpine": -0.005,
    "williams": -0.008,
    "haas": -0.01,
    "sauber": -0.012,
    "stake": -0.012,
}

TRACK_STYLES = {
    "interlagos": "balanced",
    "yas_marina": "power",
    "losail": "fast",
    "cota": "balanced",
    "americas": "balanced",
    "vegas": "power",
    "monza": "power",
    "spa": "fast",
    "jeddah": "street",
    "singapore": "street",
    "baku": "street",
}

TRACK_BIASES = {
    "power": {
        "red bull": 1.05,
        "ferrari": 1.04,
        "mercedes": 1.02,
        "mclaren": 1.03,
        "default": 0.98,
    },
    "fast": {
        "red bull": 1.04,
        "mclaren": 1.04,
        "ferrari": 1.02,
        "mercedes": 1.01,
        "default": 0.99,
    },
    "street": {
        "ferrari": 1.03,
        "red bull": 1.02,
        "mercedes": 1.02,
        "mclaren": 1.01,
        "default": 1.0,
    },
    "balanced": {
        "red bull": 1.03,
        "mercedes": 1.02,
        "ferrari": 1.02,
        "mclaren": 1.02,
        "default": 1.0,
    },
}


@dataclass
class DriverProfile:
    driver_id: str
    code: str
    name: str
    constructor: str
    position: int
    points: float
    wins: int
    performance_weight: float
    reliability: float


def normalize_constructor(name: str) -> str:
    if not name:
        return ""
    return name.lower()


def _track_bias(circuit_id: str, constructor: str) -> float:
    base_style = TRACK_STYLES.get(circuit_id, "balanced")
    bias_map = TRACK_BIASES.get(base_style, TRACK_BIASES["balanced"])
    return bias_map.get(constructor, bias_map.get("default", 1.0))


def _build_profiles(standings: List[Dict[str, Any]]) -> List[DriverProfile]:
    if not standings:
        return []
    leader_points = max(s.get("points", 0) for s in standings) or 1
    drivers: List[DriverProfile] = []
    total_drivers = len(standings)
    for s in standings:
        constructor = normalize_constructor(s.get("constructor", ""))
        base = 0.55 + 0.45 * (s.get("points", 0) / leader_points)
        base += 0.01 * s.get("wins", 0)
        base *= CONSTRUCTOR_BASE.get(constructor, 0.96)
        reliability = 0.9 + 0.1 * (1 - (s.get("position", 1) - 1) / max(total_drivers - 1, 1))
        reliability += CONSTRUCTOR_RELIABILITY.get(constructor, 0.0)
        reliability = max(0.88, min(0.995, reliability))
        drivers.append(
            DriverProfile(
                driver_id=s.get("driverId"),
                code=s.get("code") or s.get("driverId"),
                name=f"{s.get('givenName', '')} {s.get('familyName', '')}".strip(),
                constructor=constructor,
                position=int(s.get("position", 0)),
                points=float(s.get("points", 0)),
                wins=int(s.get("wins", 0)),
                performance_weight=base,
                reliability=reliability,
            )
        )
    return drivers


def _select_final_races(races: List[Dict[str, Any]], count: int = 3) -> List[Dict[str, Any]]:
    if not races:
        return []
    sorted_races = sorted(races, key=lambda r: r.get("round", 0))
    return sorted_races[-count:]


def _enumerate_top_three(standings: List[Dict[str, Any]], races: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Enumerate all permutations for top-three drivers across the final three events."""
    if len(standings) < 3:
        return {"scenarios": [], "championCounts": {}}
    top_three = sorted(standings, key=lambda s: s.get("position", 99))[:3]
    driver_ids = [d.get("driverId") for d in top_three]
    base_points = {d.get("driverId"): float(d.get("points", 0)) for d in top_three}

    final_races = _select_final_races(races, 3)
    if not final_races:
        final_races = [{"raceName": f"Round {i+1}", "type": "grand_prix"} for i in range(3)]

    permutations = []
    for a in driver_ids:
        for b in driver_ids:
            if b == a:
                continue
            for c in driver_ids:
                if c in (a, b):
                    continue
                permutations.append([a, b, c])

    scenarios = []
    champion_counts = defaultdict(int)

    for perm1 in permutations:
        for perm2 in permutations:
            for perm3 in permutations:
                totals = base_points.copy()
                perm_seq = [perm1, perm2, perm3][: len(final_races)]
                for race, order in zip(final_races, perm_seq):
                    is_sprint = str(race.get("type", "")).lower() == "sprint"
                    table = SPRINT_POINTS if is_sprint else RACE_POINTS
                    for idx, driver_id in enumerate(order):
                        if idx < len(table):
                            totals[driver_id] += table[idx]
                max_points = max(totals.values())
                champs = [d for d, pts in totals.items() if math.isclose(pts, max_points)]
                for champ in champs:
                    champion_counts[champ] += 1
                scenarios.append(
                    {
                        "sequence": [
                            {
                                "race": final_races[i].get("raceName"),
                                "type": final_races[i].get("type", "grand_prix"),
                                "order": perm_seq[i],
                            }
                            for i in range(len(perm_seq))
                        ],
                        "totals": totals,
                        "champions": champs,
                    }
                )
    return {"scenarios": scenarios, "championCounts": dict(champion_counts)}


def _simulate_event(profiles: List[DriverProfile], race: Dict[str, Any], is_sprint: bool):
    results: List[Tuple[str, float]] = []
    for p in profiles:
        if random.random() > p.reliability:
            continue  # DNF
        bias = _track_bias(race.get("circuitId", ""), p.constructor)
        mean = p.performance_weight * bias
        score = random.gauss(mean, 0.18) + random.random() * 0.04
        results.append((p.driver_id, score))

    if not results:
        return [], {}

    results.sort(key=lambda item: item[1], reverse=True)
    finishing_order = [d for d, _ in results]
    points_table = SPRINT_POINTS if is_sprint else RACE_POINTS
    points_awarded: Dict[str, int] = {}
    for idx, driver_id in enumerate(finishing_order[: len(points_table)]):
        points_awarded[driver_id] = points_table[idx]
    return finishing_order, points_awarded


def run_monte_carlo_simulation(
    standings: List[Dict[str, Any]],
    races: List[Dict[str, Any]],
    iterations: int = 60000,
) -> Dict[str, Any]:
    profiles = _build_profiles(standings)
    if not profiles:
        return {"message": "No standings data"}

    final_races = _select_final_races(races, 3)
    if not final_races:
        final_races = [
            {"round": i + 1, "raceName": f"Round {i+1}", "circuitId": "balanced", "type": "grand_prix"}
            for i in range(3)
        ]

    driver_ids = [p.driver_id for p in profiles]
    points_baseline = {p.driver_id: p.points for p in profiles}
    win_counter = defaultdict(int)
    podium_counter = defaultdict(int)
    position_counts: Dict[str, Dict[str, Dict[int, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    final_point_samples: Dict[str, List[float]] = {d: [] for d in driver_ids}

    for _ in range(iterations):
        totals = points_baseline.copy()

        for race in final_races:
            is_sprint = str(race.get("type", "")).lower() == "sprint"
            order, pts_awarded = _simulate_event(profiles, race, is_sprint=is_sprint)
            for driver_id, pts in pts_awarded.items():
                totals[driver_id] += pts
            label = race.get("raceName", "Grand Prix")
            for pos, driver_id in enumerate(order[:5], start=1):
                position_counts[label][driver_id][pos] += 1

        max_points = max(totals.values())
        champions = [d for d, val in totals.items() if math.isclose(val, max_points)]
        for champ in champions:
            win_counter[champ] += 1

        sorted_totals = sorted(totals.items(), key=lambda x: x[1], reverse=True)
        for idx, (driver_id, _) in enumerate(sorted_totals[:3]):
            podium_counter[driver_id] += 1

        for driver_id, pts in totals.items():
            final_point_samples[driver_id].append(pts)

    probabilities = {d: win_counter[d] / iterations for d in driver_ids}
    podium_probabilities = {d: podium_counter[d] / iterations for d in driver_ids}
    expected_points = {d: float(np.mean(final_point_samples[d])) for d in driver_ids}
    distributions: Dict[str, Dict[str, List[float]]] = {}
    cdf: Dict[str, List[Tuple[float, float]]] = {}

    for driver_id, samples in final_point_samples.items():
        bin_count = 20
        counts, edges = np.histogram(samples, bins=bin_count)
        distributions[driver_id] = {
            "bins": edges[:-1].tolist(),
            "counts": counts.tolist(),
        }
        sorted_samples = sorted(samples)
        cdf_points = []
        for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
            cdf_points.append((q, float(np.percentile(sorted_samples, q * 100))))
        cdf[driver_id] = cdf_points

    race_probabilities: Dict[str, Dict[str, Any]] = {}
    for race_name, driver_positions in position_counts.items():
        race_probabilities[race_name] = {}
        for driver_id in driver_ids:
            total_runs = iterations
            pos_probs = {pos: driver_positions.get(driver_id, {}).get(pos, 0) / total_runs for pos in range(1, 6)}
            race_probabilities[race_name][driver_id] = {
                "win": pos_probs.get(1, 0.0),
                "podium": sum(pos_probs.get(p, 0.0) for p in range(1, 4)),
                "top5": sum(pos_probs.values()),
            }

    profiles_summary = [
        {
            "driverId": p.driver_id,
            "code": p.code,
            "name": p.name,
            "constructor": p.constructor,
            "performance": round(p.performance_weight, 3),
            "reliability": round(p.reliability, 3),
            "current_points": p.points,
        }
        for p in profiles
    ]

    return {
        "iterations": iterations,
        "usedRaces": final_races,
        "winProbabilities": probabilities,
        "podiumProbabilities": podium_probabilities,
        "expectedPoints": expected_points,
        "distributions": distributions,
        "cdf": cdf,
        "raceProbabilities": race_probabilities,
        "profiles": profiles_summary,
        "topThreeExhaustive": _enumerate_top_three(standings, races),
    }