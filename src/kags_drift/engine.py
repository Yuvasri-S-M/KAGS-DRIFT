"""Live scoring engine: one causal ClientState per client plus the trained alert model."""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Mapping, Optional

import joblib
import pandas as pd

from . import triage
from .state import ClientState, InvalidEventError

_KIN = ("d", "L", "V", "A", "Vz", "E", "settle_ratio", "revert_ratio", "breadth",
        "ez_action", "prec_ratio", "creep", "creep_rate", "L_excess")


@dataclass
class ScoreResult:
    client_id: str
    status: str                       # "warming_up" or "scored"
    timestamp_day: float
    score: Optional[float] = None     # smoothed alert probability in [0, 1]
    alert: bool = False
    threshold: Optional[float] = None
    kinematics: Optional[dict] = None
    tier: Optional[str] = None        # "critical" | "high" | "watch" | None
    reasons: list = field(default_factory=list)
    action: Optional[str] = None
    model_scores: Optional[dict] = None  # individual model scores from ensemble


@dataclass
class _Record:
    state: ClientState
    recent: deque
    first_alert_day: Optional[float] = None
    last_score: Optional[float] = None
    last_alert: bool = False
    last_kin: Optional[dict] = None
    last_day: Optional[float] = None
    resolved: Optional[str] = None    # analyst verdict while the alert is still active


class DriftEngine:
    def __init__(self, artifact):
        if artifact.get("nehpfi_ref") is not None:
            raise ValueError("This model uses NEHPFI features, which are computed in batch and cannot be scored "
                             "event-by-event. Score it with `kags-drift cert-score`, or train without --nehpfi.")
        self.art = artifact
        self.domain = artifact.get("domain", "retail")
        self.dims = list(artifact["dims"])
        self.signals = list(artifact.get("signals") or [])
        self.cols = list(artifact["cols"])
        self.threshold = float(artifact["threshold"])
        self.smooth_k = int(artifact["smooth_k"])
        self._clients: dict[str, _Record] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ scoring
    def ingest(self, client_id: str, t_days: float, values: Mapping[str, float],
               signals: Optional[Mapping[str, float]] = None) -> ScoreResult:
        unknown = set(values) - set(self.dims)
        missing = [d for d in self.dims if d not in values]
        if unknown or missing:
            raise InvalidEventError(f"features must be exactly {self.dims}; missing={missing}, unknown={sorted(unknown)}")
        sig = None
        if self.signals:
            bad = set(signals or {}) - set(self.signals)
            if bad:
                raise InvalidEventError(f"unknown signals {sorted(bad)}; allowed {self.signals}")
            sig = [float((signals or {}).get(s, 0.0)) for s in self.signals]
        elif signals:
            raise InvalidEventError(f"this model ({self.domain}) takes no precursor signals")
        y = [float(values[d]) for d in self.dims]
        with self._lock:
            rec = self._clients.get(client_id)
            if rec is None:
                st = ClientState(self.dims, tuple(self.art["action_idx"]), self.art["base_days"],
                                 baseline=self.art.get("baseline"), n_signals=max(len(self.signals), 1),
                                 ext=bool(self.art.get("ext")), robust_baseline=bool(self.art.get("robust_baseline")),
                                 sd_prior=self.art.get("sd_prior"))
                rec = _Record(st, deque(maxlen=self.smooth_k))
                self._clients[client_id] = rec
            feats = rec.state.update(t_days, y, sig)          # may raise OutOfOrder / InvalidEvent
            if feats is None:
                return ScoreResult(client_id, "warming_up", float(t_days))
            row = pd.DataFrame([[feats[c] for c in self.cols]], columns=self.cols)
            
            # Get ensemble model scores if available
            model_scores = {}
            model = self.art["model"]
            if hasattr(model, 'estimators_'):
                # VotingClassifier with fitted estimators
                for name, estimator in model.estimators_:
                    try:
                        proba = estimator.predict_proba(row)[0, 1]
                        model_scores[name] = float(proba)
                    except:
                        pass
            elif hasattr(model, 'named_estimators_'):
                # StackingClassifier or other
                for name, estimator in model.named_estimators_.items():
                    try:
                        proba = estimator.predict_proba(row)[0, 1]
                        model_scores[name] = float(proba)
                    except:
                        pass
            
            rec.recent.append(float(model.predict_proba(row)[0, 1]))
            score = sum(rec.recent) / len(rec.recent)
            alert = score > self.threshold
            kin = {k: feats[k] for k in _KIN}
            reasons = triage.reason_codes({**feats, **kin}) if score > 0.7 * self.threshold else []
            t = triage.tier(score, self.threshold, reasons)
            rec.last_score, rec.last_alert, rec.last_kin, rec.last_day = score, alert, kin, float(t_days)
            if not alert:
                rec.resolved = None                           # alert cleared: re-arm for the next one
            if alert and rec.first_alert_day is None:
                rec.first_alert_day = float(t_days)
            return ScoreResult(client_id, "scored", float(t_days), score, alert, self.threshold, kin,
                               t, reasons, triage.recommended_action(t), model_scores if model_scores else None)

    # ------------------------------------------------------------------ analyst workflow
    def open_alerts(self, limit: int = 50) -> list[dict]:
        """Ranked queue of clients currently alerting and not yet resolved by an analyst."""
        with self._lock:
            out = []
            for cid, rec in self._clients.items():
                if rec.last_alert and rec.resolved is None and rec.last_kin is not None:
                    reasons = triage.reason_codes(rec.last_kin)
                    t = triage.tier(rec.last_score, self.threshold, reasons)
                    # Get model scores if available
                    model_scores = {}
                    model = self.art["model"]
                    if hasattr(model, 'estimators_') and rec.last_kin is not None:
                        # We'd need to re-compute for the current kinematics
                        pass
                    out.append(dict(client_id=cid, priority=triage.priority(rec.last_score, rec.last_kin),
                                    score=rec.last_score, tier=t, reasons=reasons,
                                    action=triage.recommended_action(t),
                                    first_alert_day=rec.first_alert_day, last_event_day=rec.last_day,
                                    kinematics={k: round(v, 3) for k, v in rec.last_kin.items() if k in _KIN},
                                    model_scores=model_scores))
            out.sort(key=lambda r: r["priority"], reverse=True)
            return out[:limit]

    def resolve(self, client_id: str, verdict: str) -> bool:
        """verdict 'genuine': accept the change (re-anchor the baseline, reset drift state);
        verdict 'fraud': mark confirmed so it leaves the open queue. Returns False for unknown clients."""
        if verdict not in ("genuine", "fraud"):
            raise InvalidEventError("verdict must be 'genuine' or 'fraud'")
        with self._lock:
            rec = self._clients.get(client_id)
            if rec is None:
                return False
            if verdict == "genuine":
                rec.state.reanchor()                         # raises ValueError while still warming up
                rec.recent.clear()
                rec.last_alert, rec.first_alert_day = False, None
            rec.resolved = verdict
            return True

    # ------------------------------------------------------------------ inspection / admin
    def client_summary(self, client_id: str) -> Optional[dict]:
        with self._lock:
            rec = self._clients.get(client_id)
            if rec is None:
                return None
            out = rec.state.summary()
            out.update(client_id=client_id, last_score=rec.last_score, alerting=rec.last_alert,
                       first_alert_day=rec.first_alert_day, threshold=self.threshold, resolved=rec.resolved)
            return out

    def forget(self, client_id: str) -> bool:
        with self._lock:
            return self._clients.pop(client_id, None) is not None

    @property
    def n_clients(self) -> int:
        return len(self._clients)

    def save_states(self, path: str):
        with self._lock:
            joblib.dump(self._clients, path, compress=3)

    def load_states(self, path: str):
        """SECURITY: pickle-based; only load state files written by this service."""
        with self._lock:
            self._clients = joblib.load(path)
