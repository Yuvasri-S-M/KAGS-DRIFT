"""FastAPI service around DriftEngine (one engine per domain: retail, mule, pair).

Env vars:
  KAGS_MODEL_PATH        retail model artifact (default models/gbm.joblib), required
  KAGS_MODEL_PATH_MULE   optional new-account / mule model artifact
  KAGS_MODEL_PATH_PAIR   optional maker-checker pair model artifact
  KAGS_API_KEY           if set, every /v1 request must send header X-API-Key with this value
  KAGS_STATE_PATH        optional file to load client state from at startup and save to at shutdown
                         (non-retail domains use the same path with a .<domain> suffix)

All /v1 routes take an optional ?domain= query parameter (default "retail"), so existing clients keep
working unchanged. Reference implementation: single process, in-memory state.
"""
from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from . import __version__
from .engine import DriftEngine
from .model import load_artifact
from .state import InvalidEventError, OutOfOrderError

_ENV_PATHS = {"retail": "KAGS_MODEL_PATH", "mule": "KAGS_MODEL_PATH_MULE", "pair": "KAGS_MODEL_PATH_PAIR"}


class Event(BaseModel):
    client_id: str = Field(min_length=1, max_length=128)
    timestamp: datetime = Field(description="ISO 8601; naive values are treated as UTC")
    features: dict[str, float] = Field(description="one value per behavior channel, see GET /v1/schema")
    signals: dict[str, float] = Field(default_factory=dict,
                                      description="optional precursor counts (retail): failed_logins, "
                                                  "reset_requests, support_contacts")


class BatchEvents(BaseModel):
    events: list[Event] = Field(min_length=1, max_length=1000)


class ScoreOut(BaseModel):
    client_id: str
    status: str
    score: Optional[float] = None
    alert: bool = False
    threshold: Optional[float] = None
    kinematics: Optional[dict[str, float]] = None
    tier: Optional[str] = None
    reasons: list[str] = Field(default_factory=list)
    action: Optional[str] = None


class Verdict(BaseModel):
    verdict: Literal["genuine", "fraud"]


def _days(ts: datetime) -> float:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.timestamp() / 86400.0


def _auth(x_api_key: Optional[str] = Header(default=None)):
    key = os.environ.get("KAGS_API_KEY")
    if key and not hmac.compare_digest(x_api_key or "", key):
        raise HTTPException(status_code=401, detail="invalid or missing API key")


def _engine(request: Request, domain: str) -> DriftEngine:
    eng = request.app.state.engines.get(domain)
    if eng is None:
        raise HTTPException(status_code=404, detail=f"domain '{domain}' is not loaded")
    return eng


def _score(engine: DriftEngine, ev: Event, idx: Optional[int] = None) -> ScoreOut:
    where = f" (event {idx})" if idx is not None else ""
    try:
        r = engine.ingest(ev.client_id, _days(ev.timestamp), ev.features, ev.signals or None)
    except OutOfOrderError as e:
        raise HTTPException(status_code=409, detail=f"{e}{where}")
    except InvalidEventError as e:
        raise HTTPException(status_code=422, detail=f"{e}{where}")
    return ScoreOut(client_id=r.client_id, status=r.status, score=r.score, alert=r.alert,
                    threshold=r.threshold, kinematics=r.kinematics, tier=r.tier,
                    reasons=r.reasons, action=r.action)


def _state_file(base: str, domain: str) -> str:
    return base if domain == "retail" else f"{base}.{domain}"


def create_app(model_path: Optional[str] = None, extra_models: Optional[dict] = None) -> FastAPI:
    """model_path: retail artifact. extra_models: optional {"mule": path, "pair": path}."""
    paths = {"retail": model_path or os.environ.get("KAGS_MODEL_PATH", "models/gbm.joblib")}
    for dom in ("mule", "pair"):
        p = (extra_models or {}).get(dom) or os.environ.get(_ENV_PATHS[dom])
        if p and os.path.exists(p):
            paths[dom] = p

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engines = {d: DriftEngine(load_artifact(p)) for d, p in paths.items()}
        base = os.environ.get("KAGS_STATE_PATH")
        if base:
            for d, e in app.state.engines.items():
                if os.path.exists(_state_file(base, d)):
                    e.load_states(_state_file(base, d))
        yield
        if base:
            for d, e in app.state.engines.items():
                e.save_states(_state_file(base, d))

    app = FastAPI(title="kags-drift", version=__version__, lifespan=lifespan,
                  description="Early account-takeover, mule-account and approver-pair warning "
                              "from behavioral drift kinematics.")
    v1 = APIRouter(prefix="/v1", dependencies=[Depends(_auth)])

    @app.get("/health")
    def health(request: Request):
        engines = request.app.state.engines
        r = engines["retail"]
        return {"status": "ok", "version": __version__, "domains": sorted(engines),
                "clients_tracked": r.n_clients, "threshold": r.threshold}

    @v1.get("/schema")
    def schema(request: Request, domain: str = "retail"):
        e = _engine(request, domain)
        return {"domain": domain, "features": e.dims, "signals": e.signals, "timestamp": "ISO 8601",
                "baseline_days": e.art["base_days"],
                "baseline": "cohort" if e.art.get("baseline") else "own history"}

    @v1.post("/events", response_model=ScoreOut)
    def post_event(ev: Event, request: Request, domain: str = "retail"):
        return _score(_engine(request, domain), ev)

    @v1.post("/events/batch", response_model=list[ScoreOut])
    def post_batch(batch: BatchEvents, request: Request, domain: str = "retail"):
        e = _engine(request, domain)
        return [_score(e, ev, i) for i, ev in enumerate(batch.events)]

    @v1.get("/alerts")
    def alerts(request: Request, domain: str = "retail", limit: int = 50):
        """Ranked analyst queue: clients currently alerting and not yet resolved."""
        return _engine(request, domain).open_alerts(max(1, min(limit, 500)))

    @v1.get("/clients/{client_id}")
    def get_client(client_id: str, request: Request, domain: str = "retail"):
        s = _engine(request, domain).client_summary(client_id)
        if s is None:
            raise HTTPException(status_code=404, detail="unknown client")
        return s

    @v1.post("/clients/{client_id}/resolve")
    def resolve(client_id: str, body: Verdict, request: Request, domain: str = "retail"):
        """'genuine' re-anchors the baseline so a settled life event stops alerting; 'fraud' confirms."""
        try:
            ok = _engine(request, domain).resolve(client_id, body.verdict)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        if not ok:
            raise HTTPException(status_code=404, detail="unknown client")
        return {"client_id": client_id, "verdict": body.verdict}

    @v1.delete("/clients/{client_id}", status_code=204)
    def delete_client(client_id: str, request: Request, domain: str = "retail"):
        if not _engine(request, domain).forget(client_id):
            raise HTTPException(status_code=404, detail="unknown client")

    app.include_router(v1)
    return app


app = create_app()
