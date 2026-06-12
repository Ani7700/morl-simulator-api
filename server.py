"""
server.py — Live HTTP API around the MORL SDE simulator.

Turns simulators/sde_simulator.py:SDESimEnv into a web API the frontend can
call. The ensemble logic here mirrors try_sim.py (one_run / run_ensemble /
quantile_band), so a /simulate response has the SAME JSON shape as one cell
of sim_outputs/grid.json:

    { "I": {"lo":[...], "med":[...], "hi":[...]},
      "D": {"lo":[...], "med":[...], "hi":[...]},
      "samples": [[...], ...] }

Run locally:
    cd offline_morl-main
    pip install -r requirements-api.txt        # fastapi + uvicorn
    uvicorn server:app --reload                # -> http://localhost:8000
    # interactive docs at http://localhost:8000/docs

Then point the frontend's fetch() at http://localhost:8000/simulate.
"""

import os
import sys

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Make `from simulators.sde_simulator import SDESimEnv` work regardless of the
# directory uvicorn is launched from.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from simulators.sde_simulator import SDESimEnv  # noqa: E402
import diseases  # noqa: E402  (per-disease parameter sets)


# ---------------------------------------------------------------------------
# Defaults — kept identical to try_sim.py so the API and the precomputed
# grid produce comparable numbers.
# ---------------------------------------------------------------------------
DT = 1e-2                 # 100 inner steps per day
INITIAL_INFECTED = 100    # seed the outbreak
SEED_BASE = 42
N_SAMPLES_EXPORT = 8

# ONS mid-2024 population estimates (same table try_sim.py uses).
REGIONS = {
    "London":             9_089_736,
    "South East":         9_642_942,
    "East of England":    6_576_306,
    "North West":         7_737_414,
    "West Midlands":      6_187_204,
    "Yorkshire & Humber": 5_672_962,
    "North East":         2_760_678,
}


# ---------------------------------------------------------------------------
# Core simulation (mirror of try_sim.py)
# ---------------------------------------------------------------------------
def one_run(population: int, coverage: float, days: int, seed: int, disease: str):
    """One stochastic trajectory. Returns I[day], D[day] for `days` days.

    `disease` selects a parameter set derived from published epidemiology
    (see diseases.py). Coverage is multiplied by the disease's vaccine
    efficacy to get the actually-protected fraction.
    """
    np.random.seed(seed)

    params = diseases.derive_params(disease)
    env = SDESimEnv(population=population, T=days, dt=DT)
    env.params.update({k: params[k] for k in ("sigma", "phi", "nu", "delta")})

    # Initial protected fraction = coverage * vaccine efficacy (an imperfect
    # vaccine leaves coverage*(1-VE) of "vaccinated" people still susceptible).
    ve = diseases.vaccine_efficacy(disease)
    H0 = int(coverage * ve * population)
    I0 = INITIAL_INFECTED
    S0 = population - H0 - I0
    state = (float(S0), float(H0), float(I0), 0.0, 0.0)

    steps_per_day = int(round(1.0 / DT))
    I_trace = np.empty(days, dtype=np.float64)
    D_trace = np.empty(days, dtype=np.float64)
    no_intervention = (0, 0, 0)  # coverage is the only lever

    for day in range(days):
        for _ in range(steps_per_day):
            state, _, _ = env.step(no_intervention, *state)
        I_trace[day] = state[2]
        D_trace[day] = state[4]

    return I_trace, D_trace


def run_ensemble(population: int, coverage: float, days: int, n_runs: int, disease: str):
    """`n_runs` stochastic trajectories, each shaped (days,)."""
    I_runs = np.zeros((n_runs, days), dtype=np.float64)
    D_runs = np.zeros((n_runs, days), dtype=np.float64)
    for i in range(n_runs):
        I, D = one_run(population, coverage, days, SEED_BASE + i, disease)
        I_runs[i] = I
        D_runs[i] = D
    return I_runs, D_runs


def quantile_band(runs: np.ndarray):
    return {
        "lo":  np.quantile(runs, 0.05, axis=0).round().astype(int).tolist(),
        "med": np.quantile(runs, 0.50, axis=0).round().astype(int).tolist(),
        "hi":  np.quantile(runs, 0.95, axis=0).round().astype(int).tolist(),
    }


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MORL Pandemic Simulator API",
    description="Live ensemble runs of the SDE epidemic simulator.",
    version="1.0.0",
)

# Allow the frontend (different origin: file://, github.io, localhost:8000 page)
# to call this API from the browser. Lock this down to your real domain in prod.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SimRequest(BaseModel):
    # Disease name ('measles') OR UI vaccine code ('mmr2'/'mmr1'/'dtap').
    disease: str = Field(default="measles", description="Disease or vaccine code; selects the parameter set.")
    # Either pass a region name (population looked up) OR a raw population.
    region: str | None = Field(default=None, description="One of the named regions; overrides population if given.")
    population: int | None = Field(default=None, ge=1000, description="Population if no region is given.")
    coverage: float = Field(..., ge=0.0, le=1.0, description="Vaccine coverage (protected fraction = coverage x efficacy).")
    days: int = Field(default=180, ge=1, le=720)
    n_runs: int = Field(default=50, ge=1, le=200)


@app.get("/regions")
def regions():
    """Region names + populations the frontend can offer as presets."""
    return REGIONS


@app.get("/diseases")
def disease_list():
    """Diseases the simulator is calibrated for, with their source inputs."""
    return {d: {"label": v["label"], **{k: v[k] for k in ("R0", "infectious_days", "cfr", "vaccine_efficacy")}}
            for d, v in diseases.DISEASE_INPUTS.items()}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/simulate")
def simulate(req: SimRequest):
    """Run an ensemble and return quantile bands + raw samples.

    Same JSON shape as one cell of sim_outputs/grid.json.
    """
    try:
        disease = diseases.resolve_disease(req.disease)
    except KeyError as e:
        return {"error": str(e)}

    if req.region is not None:
        if req.region not in REGIONS:
            return {"error": f"Unknown region '{req.region}'. Options: {list(REGIONS)}"}
        population = REGIONS[req.region]
    elif req.population is not None:
        population = req.population
    else:
        return {"error": "Provide either 'region' or 'population'."}

    I_runs, D_runs = run_ensemble(population, req.coverage, req.days, req.n_runs, disease)

    return {
        "meta": {
            "disease": disease,
            "disease_params": diseases.derive_params(disease)["_derived_from"],
            "population": population,
            "region": req.region,
            "coverage": req.coverage,
            "days": req.days,
            "n_runs": req.n_runs,
        },
        "I": quantile_band(I_runs),
        "D": quantile_band(D_runs),
        "samples": I_runs[:N_SAMPLES_EXPORT].round().astype(int).tolist(),
    }
