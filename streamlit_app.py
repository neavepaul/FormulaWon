import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="F1 Championship Predictor", layout="wide")

API_BASE = os.getenv("BACKEND_URL", "http://localhost:8000")
DEFAULT_ITERATIONS = 60000


@st.cache_data(ttl=3600)
def fetch_standings() -> List[Dict[str, Any]]:
    resp = requests.get(f"{API_BASE}/api/standings", timeout=20)
    resp.raise_for_status()
    return resp.json().get("standings", [])


@st.cache_data(ttl=3600)
def fetch_races() -> List[Dict[str, Any]]:
    resp = requests.get(f"{API_BASE}/api/races", timeout=20)
    resp.raise_for_status()
    return resp.json().get("races", [])


def run_simulation(iterations: int) -> Dict[str, Any]:
    resp = requests.get(f"{API_BASE}/api/simulate", params={"iterations": iterations}, timeout=None)
    resp.raise_for_status()
    return resp.json()


def generate_story_api() -> Dict[str, Any]:
    resp = requests.get(f"{API_BASE}/api/story", timeout=None)
    resp.raise_for_status()
    return resp.json()


def header():
    st.markdown(
        """
        <style>
        .main, body {background: radial-gradient(circle at 10% 20%, #0c1c3f, #030712 60%);} 
        h1,h2,h3,h4,h5 {font-family: 'Fira Sans', sans-serif; color: #f0f4ff;}
        .metric-card {background: linear-gradient(135deg, #1d2b4f, #0b1327); padding: 12px 16px; border-radius: 12px; color: #eef;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("F1 Championship Predictor & Narrative Engine")
    st.caption("Live data via Ergast + Monte Carlo engine + Groq stories")


def plot_win_probabilities(sim: Dict[str, Any]):
    probs = sim.get("winProbabilities", {})
    profiles = sim.get("profiles", [])
    lookup = {p["driverId"]: p for p in profiles}
    df = pd.DataFrame([
        {
            "Driver": lookup.get(k, {}).get("code", k),
            "Probability": v * 100,
        }
        for k, v in sorted(probs.items(), key=lambda x: x[1], reverse=True)
    ])
    fig = px.bar(df, x="Driver", y="Probability", title="Championship Win Probability", color="Probability",
                 color_continuous_scale="Bluered")
    fig.update_layout(yaxis_title="%", template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)


def plot_heatmap(sim: Dict[str, Any]):
    race_probs = sim.get("raceProbabilities", {})
    profiles = sim.get("profiles", [])
    rows = []
    for race, driver_probs in race_probs.items():
        for p in profiles:
            driver_id = p.get("driverId")
            rows.append({
                "Race": race,
                "Driver": p.get("code"),
                "Win%": driver_probs.get(driver_id, {}).get("win", 0) * 100,
                "Podium%": driver_probs.get(driver_id, {}).get("podium", 0) * 100,
            })
    if not rows:
        st.info("Simulation needed for heatmaps")
        return
    df = pd.DataFrame(rows)
    pivot = df.pivot(index="Driver", columns="Race", values="Win%")
    fig = px.imshow(pivot, text_auto=".1f", color_continuous_scale="Viridis", aspect="auto",
                    title="Race Win Probability Heatmap")
    st.plotly_chart(fig, use_container_width=True)


def plot_points_distribution(sim: Dict[str, Any], driver_id: str):
    dist = sim.get("distributions", {}).get(driver_id)
    if not dist:
        return
    bins = dist["bins"]
    counts = dist["counts"]
    centers = [(bins[i] + bins[i + 1]) / 2 if i + 1 < len(bins) else bins[i] for i in range(len(bins))]
    df = pd.DataFrame({"Points": centers, "Frequency": counts})
    fig = px.bar(df, x="Points", y="Frequency", title=f"Final Points Distribution ({driver_id})")
    st.plotly_chart(fig, use_container_width=True)


def plot_stacked_curves(sim: Dict[str, Any]):
    distributions = sim.get("distributions", {})
    if not distributions:
        return
    fig = go.Figure()
    for driver_id, dist in list(distributions.items())[:6]:  # avoid clutter
        bins = dist["bins"]
        counts = np.array(dist["counts"], dtype=float)
        cumulative = np.cumsum(counts)
        cumulative /= cumulative[-1] if cumulative[-1] else 1
        centers = [(bins[i] + bins[i + 1]) / 2 if i + 1 < len(bins) else bins[i] for i in range(len(bins))]
        fig.add_trace(
            go.Scatter(
                x=centers,
                y=cumulative,
                mode="lines",
                fill="tonexty",
                name=driver_id,
            )
        )
    fig.update_layout(title="Stacked Probability Curves (CDF of final points)", xaxis_title="Points", yaxis_title="Cumulative probability", template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)


def top_three_table(sim: Dict[str, Any]):
    top_data = sim.get("topThreeExhaustive", {}) or {}
    champ_counts = top_data.get("championCounts", {})
    if not champ_counts:
        return
    total = sum(champ_counts.values()) or 1
    rows = []
    for driver_id, count in sorted(champ_counts.items(), key=lambda x: x[1], reverse=True):
        rows.append({"Driver": driver_id, "Share of permutations %": count / total * 100})
    st.subheader("Top-three exhaustive outcomes")
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def simulation_page():
    st.subheader("Simulation")
    if "sim_result" not in st.session_state:
        with st.spinner("Thinking... crunching scenarios"):
            st.session_state["sim_result"] = run_simulation(DEFAULT_ITERATIONS)
    sim = st.session_state.get("sim_result")
    if not sim:
        st.error("Simulation unavailable")
        return
    profiles = sim.get("profiles", [])
    st.success(f"Auto-run simulation: {sim.get('iterations')} iterations across {len(profiles)} drivers")
    with st.expander("Driver model factors"):
        st.dataframe(pd.DataFrame(profiles))

    plot_win_probabilities(sim)
    plot_heatmap(sim)
    plot_stacked_curves(sim)

    if profiles:
        first_driver = profiles[0].get("driverId")
        plot_points_distribution(sim, first_driver)

    top_three_table(sim)


def standings_page():
    st.subheader("Live Standings (cached)")
    try:
        data = fetch_standings()
    except Exception as exc:
        st.error(f"Failed to load standings: {exc}")
        return
    df = pd.DataFrame(data)
    df = df[["position", "code", "givenName", "familyName", "constructor", "points", "wins"]]
    df.rename(columns={
        "position": "Pos",
        "code": "Code",
        "givenName": "First",
        "familyName": "Last",
        "constructor": "Team",
        "points": "Pts",
        "wins": "Wins",
    }, inplace=True)
    st.dataframe(df, hide_index=True)

    races = fetch_races()
    if races:
        race_df = pd.DataFrame(races)[["round", "raceName", "country", "type"]]
        st.markdown("**Upcoming rounds (with sprint/GP flag)**")
        st.dataframe(race_df, hide_index=True)


def story_page():
    st.subheader("Story Generation")
    if "story_result" not in st.session_state:
        with st.spinner("Thinking... crafting narrative"):
            try:
                st.session_state["story_result"] = generate_story_api()
            except Exception as exc:
                st.error(f"Story failed: {exc}")
                return
    result = st.session_state.get("story_result", {})
    st.markdown(result.get("story", ""))
    with st.expander("Simulation snapshot"):
        st.json(result.get("simulation", {}))


def main():
    header()
    page = st.sidebar.radio("Navigate", ["Simulation", "Live Standings", "Story"], index=0)
    if page == "Simulation":
        simulation_page()
    elif page == "Live Standings":
        standings_page()
    else:
        story_page()


if __name__ == "__main__":
    main()