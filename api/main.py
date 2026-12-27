"""FastAPI service.   Run: uvicorn api.main:app --reload     Docs: http://localhost:8000/docs"""
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import MIN_HISTORY
from src.predict import Predictor

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = Predictor()      # load models once at startup
    yield


app = FastAPI(title="Ludhiana Traffic Condition Prediction API",
              description="Forecasts traffic speed and congestion 15 minutes ahead.",
              version="1.0.0", lifespan=lifespan)


class Reading(BaseModel):
    timestamp: datetime
    traffic_speed_kmph: float = Field(gt=0, le=200)
    traffic_volume_1min: float = Field(ge=0)
    road_occupancy_pct: float = Field(ge=0, le=100)
    congestion_index: float = Field(ge=0, le=1)


class ReplayRequest(BaseModel):
    location: str = Field(description="Road segment, e.g. 'Mall Road'")
    timestamp: datetime = Field(description="A timestamp that exists in the stored dataset (IST)")


class LiveRequest(BaseModel):
    location: str
    readings: List[Reading] = Field(min_length=MIN_HISTORY,
                                    description=f"At least {MIN_HISTORY} consecutive 1-minute readings, no gaps")


class Prediction(BaseModel):
    location: str
    timestamp: str
    forecast_for: str
    current_speed: float
    predicted_speed: float
    current_congestion_index: float
    predicted_congestion_index: float
    condition_current: str
    condition_predicted: str
    models: Dict[str, str]
    actual_next_speed: Optional[float] = None
    actual_next_congestion_index: Optional[float] = None


def _run(fn, *args):
    try:
        return fn(*args)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok", "models": state["predictor"].model_names}


@app.get("/locations")
def locations():
    return {"locations": state["predictor"].locations}


@app.get("/model/info")
def model_info():
    p = state["predictor"]
    return {"models": p.model_names, "n_features": len(p.features), "features": p.features,
            "min_history_readings": MIN_HISTORY}


@app.post("/predict", response_model=Prediction)
def predict(req: ReplayRequest):
    """Replay mode: forecast t+15min for a timestamp in the stored dataset."""
    return _run(state["predictor"].predict_at, req.location, req.timestamp)


@app.post("/predict/readings", response_model=Prediction)
def predict_readings(req: LiveRequest):
    """Live mode: send the last 61+ one-minute readings, get the 15-minute-ahead forecast."""
    return _run(state["predictor"].predict_from_readings, req.location,
                [r.model_dump() for r in req.readings])
