import os
from typing import Any, Dict, List

from groq import Groq

SYSTEM_PROMPT = (
    "You are an F1 strategist writing concise, vivid summaries. "
    "Weave probabilities into narrative, use race locations and sprint flags, under 250 words."
)


def _format_probabilities(win_probs: Dict[str, float], profiles: List[Dict[str, Any]]) -> str:
    name_lookup = {p["driverId"]: p.get("name", p.get("code")) for p in profiles}
    entries = []
    for driver_id, prob in sorted(win_probs.items(), key=lambda x: x[1], reverse=True):
        entries.append(f"{name_lookup.get(driver_id, driver_id)}: {prob*100:.1f}%")
    return ", ".join(entries)


def _race_line(races: List[Dict[str, Any]]) -> str:
    bits = []
    for r in races[-3:]:
        bits.append(f"{r.get('raceName')} in {r.get('country')} ({r.get('type', 'grand_prix')})")
    return "; ".join(bits)


def _top_three_summary(simulation_result: Dict[str, Any]) -> str:
    top_exh = simulation_result.get("topThreeExhaustive", {})
    champ_counts = top_exh.get("championCounts", {})
    total = sum(champ_counts.values()) or 1
    parts = []
    for driver_id, count in sorted(champ_counts.items(), key=lambda x: x[1], reverse=True):
        parts.append(f"{driver_id}: {count/total*100:.1f}% of enumerated outcomes")
    return ", ".join(parts)


def generate_story(
    standings: List[Dict[str, Any]],
    simulation_result: Dict[str, Any],
    races: List[Dict[str, Any]],
    tone: str = "dramatic",
    focus_driver: str | None = None,
) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "GROQ_API_KEY not set. Provide it to unlock narrative generation."

    client = Groq(api_key=api_key)

    win_probs = simulation_result.get("winProbabilities", {})
    profiles = simulation_result.get("profiles", [])
    prob_line = _format_probabilities(win_probs, profiles)

    leader = standings[0] if standings else None
    leader_name = f"{leader.get('givenName', '')} {leader.get('familyName', '')}".strip() if leader else "the title leader"
    focus = focus_driver or leader_name

    race_line = _race_line(races)
    top_three_line = _top_three_summary(simulation_result)

    prompt = f"Tone: {tone}. Championship outlook for the final three rounds. "
    prompt += f"Races: {race_line}. Win odds: {prob_line}. Focus on {focus}. "
    prompt += f"Deterministic top-three permutations: {top_three_line}. "
    prompt += "Highlight where swings happen (sprint vs full races) and mention reliability surprises."

    completion = client.chat.completions.create(
        model="llama3-70b-8192",
        temperature=0.6,
        max_tokens=320,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    return completion.choices[0].message.content.strip()