from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .ergast import get_driver_standings, get_race_schedule
from .simulation import run_monte_carlo_simulation
from .story import generate_story

app = FastAPI(title="F1 Championship Predictor & Narrative Engine", version="1.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_SIM_ITERS = 60000
DEFAULT_STORY_ITERS = 30000


@app.get("/api/standings")
async def standings():
    data = await get_driver_standings()
    return {"standings": data}


@app.get("/api/races")
async def races():
    data = await get_race_schedule()
    return {"races": data}


@app.get("/api/simulate")
async def simulate(iterations: int = DEFAULT_SIM_ITERS):
    standings = await get_driver_standings()
    races = await get_race_schedule()
    try:
        result = run_monte_carlo_simulation(standings, races, iterations=iterations)
    except Exception as exc:  # pragma: no cover - safety net
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return result


@app.get("/api/story")
async def story(tone: str = "dramatic, data-driven", driver: str | None = None):
    standings = await get_driver_standings()
    races = await get_race_schedule()
    simulation = run_monte_carlo_simulation(standings, races, iterations=DEFAULT_STORY_ITERS)
    content = generate_story(standings, simulation, races=races, tone=tone, focus_driver=driver)
    return {"story": content, "simulation": simulation}


@app.get("/")
async def root():
    return {
        "message": "F1 Championship Predictor API",
        "endpoints": ["/api/standings", "/api/races", "/api/simulate", "/api/story"],
    }