"""Warm-start state and persistent model-history cache for temporal families."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

try:
    from .main_hpc_lc_patch import ModelSpec
    from .temporal_design import TemporalBaseline, TemporalSpec, _json_safe
except ImportError:  # flat module imports
    from main_hpc_lc_patch import ModelSpec
    from temporal_design import TemporalBaseline, TemporalSpec, _json_safe

__all__ = ["TemporalModelHistory", "WarmStartState"]


@dataclass
class WarmStartState:
    """Internal coefficient state for warm starts and prediction."""

    temporal_spec: TemporalSpec
    model_spec: Any
    param_index: dict[str, Any]
    params: np.ndarray
    manual_spec: dict[str, Any]
    feature_terms: tuple[str, ...]
    family: str
    baseline: TemporalBaseline
    fit_summary: dict[str, Any] = field(default_factory=dict)
    # segment -> (deviations from the mean coefficients, their covariance)
    segment_effects: dict[str, Any] = field(default_factory=dict)


def _serialise_warm_state(state: WarmStartState) -> dict[str, Any]:
    return {
        "temporal_spec": state.temporal_spec.to_dict(),
        "model_spec": _json_safe(asdict(state.model_spec)),
        "param_index": _json_safe(state.param_index),
        "params": [float(value) for value in np.asarray(state.params).reshape(-1)],
        "manual_spec": _json_safe(state.manual_spec),
        "feature_terms": list(state.feature_terms),
        "family": state.family,
        "baseline": state.baseline.to_dict(),
        "fit_summary": _json_safe(state.fit_summary),
        "segment_effects": {
            name: [np.asarray(part).tolist() for part in parts]
            for name, parts in state.segment_effects.items()
        },
    }


def _deserialise_warm_state(payload: Mapping[str, Any]) -> WarmStartState:
    model_payload = dict(payload["model_spec"])
    return WarmStartState(
        temporal_spec=TemporalSpec.from_dict(payload["temporal_spec"]),
        model_spec=ModelSpec(**model_payload),
        param_index=dict(payload.get("param_index", {})),
        params=np.asarray(payload.get("params", []), dtype=float),
        manual_spec=dict(payload.get("manual_spec", {})),
        feature_terms=tuple(payload.get("feature_terms", ())),
        family=str(payload.get("family", "poisson")),
        baseline=TemporalBaseline.from_mapping(
            payload.get("baseline", {})
        ),
        fit_summary=dict(payload.get("fit_summary", {})),
        segment_effects={
            name: tuple(np.asarray(part, dtype=float) for part in parts)
            for name, parts in payload.get("segment_effects", {}).items()
        },
    )


class TemporalModelHistory:
    """Persistent model-history cache for temporal candidate estimates.

    A cache hit returns the stored record and held-out predictions without
    calling the prediction hook.  Use ``use_cache=False`` or a fresh history
    when a patched hook must run on held-out predictions.
    """

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.rejected: list[dict[str, Any]] = []
        self.hits = 0
        self.misses = 0
        self.selected_model_hash: Optional[str] = None
        self._cache: dict[str, int] = {}
        self._states: dict[int, WarmStartState] = {}
        self._predictions: dict[str, pd.Series] = {}
        self._context_states: dict[str, list[int]] = {}

    def add(
        self,
        record: Mapping[str, Any],
        *,
        state: Optional[WarmStartState] = None,
        predictions: Optional[pd.Series] = None,
    ) -> dict[str, Any]:
        stored = dict(record)
        stored["record_id"] = len(self.records)
        self.records.append(stored)
        if state is not None:
            self._store_state(stored["record_id"], state)
            cache_key = stored.get("cache_key")
            # Only successful fits with a stored state are reusable.
            if cache_key is not None:
                self._cache[str(cache_key)] = stored["record_id"]
                if predictions is not None:
                    self._store_predictions(cache_key, predictions)
        return stored

    def _store_state(self, record_id: int, state: WarmStartState) -> None:
        self._states[record_id] = state
        context = str(self.records[record_id].get("warm_context", ""))
        self._context_states.setdefault(context, []).append(record_id)

    def _store_predictions(
        self, cache_key: Any, predictions: pd.Series
    ) -> None:
        self._predictions[str(cache_key)] = predictions.copy()

    def get(self, cache_key: str) -> Optional[dict[str, Any]]:
        record_id = self._cache.get(str(cache_key))
        if record_id is None:
            return None
        record = dict(self.records[record_id])
        record["cache_hit"] = True
        self.hits += 1
        return record

    def get_state(self, cache_key: str) -> Optional[WarmStartState]:
        record_id = self._cache.get(str(cache_key))
        if record_id is None:
            return None
        return self._states.get(record_id)

    def get_predictions(self, cache_key: str) -> Optional[pd.Series]:
        predictions = self._predictions.get(str(cache_key))
        return None if predictions is None else predictions.copy()

    def add_rejected(self, spec: TemporalSpec, reason: str, **extra: Any) -> None:
        entry = {
            "spec": spec.to_dict(),
            "spec_hash": spec.canonical_hash(),
            "reason": reason,
        }
        entry.update(extra)
        self.rejected.append(_json_safe(entry))

    def find_warm_state(
        self, warm_context: str, feature_terms: Sequence[str]
    ) -> Optional[WarmStartState]:
        target = set(feature_terms)
        best: Optional[WarmStartState] = None
        best_score: tuple[int, int] = (-1, -1)
        for record_id in self._context_states.get(str(warm_context), []):
            state = self._states.get(record_id)
            if state is None:
                continue
            previous = set(state.feature_terms)
            overlap = len(previous & target)
            if overlap == 0:
                continue
            subset = int(previous <= target)
            score = (subset, overlap)
            if score > best_score:
                best_score = score
                best = state
        return best

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        predictions = [
            {
                "cache_key": cache_key,
                "index": _json_safe(list(series.index.tolist())),
                "values": _json_safe(series.to_numpy().tolist()),
                "name": _json_safe(series.name),
            }
            for cache_key, series in self._predictions.items()
        ]
        payload = _json_safe(
            {
                "schema": "temporal_history_v1",
                "records": self.records,
                "rejected": self.rejected,
                "hits": self.hits,
                "misses": self.misses,
                "selected_model_hash": self.selected_model_hash,
                "states": {
                    str(record_id): _serialise_warm_state(state)
                    for record_id, state in self._states.items()
                },
                "predictions": predictions,
            }
        )
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "TemporalModelHistory":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        history = cls()
        raw_records = list(payload.get("records", []))
        for index, record in enumerate(raw_records):
            stored = dict(record)
            stored["record_id"] = index
            history.records.append(stored)
        history.rejected = list(payload.get("rejected", []))
        history.hits = int(payload.get("hits", 0))
        history.misses = int(payload.get("misses", 0))
        history.selected_model_hash = payload.get("selected_model_hash")

        history._states = {}
        history._context_states = {}
        for record_id_text, state_payload in (
            payload.get("states", {}) or {}
        ).items():
            record_id = int(record_id_text)
            if not 0 <= record_id < len(history.records):
                continue
            history._store_state(
                record_id, _deserialise_warm_state(state_payload)
            )

        history._predictions = {}
        for entry in payload.get("predictions", []) or []:
            values = list(entry.get("values", []))
            index_values = entry.get("index")
            if index_values is None:
                index_values = list(range(len(values)))
            history._store_predictions(
                entry["cache_key"],
                pd.Series(
                    values,
                    index=pd.Index(index_values),
                    name=entry.get("name"),
                ),
            )

        history._cache = {}
        for index, record in enumerate(history.records):
            cache_key = record.get("cache_key")
            if cache_key is None or record.get("fit_status") != "ok":
                continue
            if index not in history._states:
                continue
            if (
                record.get("role") == "fold"
                and str(cache_key) not in history._predictions
            ):
                continue
            history._cache[str(cache_key)] = index
        return history
