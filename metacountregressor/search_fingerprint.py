"""Canonical effective-spec fingerprints and distinct-proposal search helpers.

A metaheuristic genotype may carry inactive genes (for example a mixing
distribution for a fixed-effect covariate) or encode the same likelihood in
more than one way.  This module maps a decoded specification to a canonical,
deterministic fingerprint *after* constraint repair and decoding, and provides
shared diagnostics/caching helpers so search algorithms can avoid re-fitting
the same effective specification.

The fingerprint is a structural hash, not a statement that two distinct
specifications have the same likelihood.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np

__all__ = [
    "DEFAULT_SPEC_RETRIES",
    "SearchDiagnostics",
    "ProposalResult",
    "SearchContext",
    "canonicalize_spec",
    "spec_fingerprint",
    "effective_decision_fingerprint",
    "resolve_spec_decoder",
    "default_domains",
    "score_is_failed",
    "merge_search_diagnostics",
]

DEFAULT_SPEC_RETRIES = 4

_TERM_SORT_KEYS = frozenset(
    {
        "fixed_terms",
        "rdm_terms",
        "rdm_cor_terms",
        "grouped_terms",
        "hetro_in_means",
        "hetro_in_variances",
        "zi_terms",
        "membership_terms",
        "terms",
        "fixed",
        "lower",
        "upper",
        "transform_terms",
        "transforms",
        "exposure_terms",
        "offset_terms",
        "interaction_terms",
        "hierarchy_terms",
    }
)
_DIST_TERM_KEYS = frozenset(
    {"rdm_terms", "rdm_cor_terms", "grouped_terms"}
)
_CLASS_TERM_KEYS = frozenset(
    {"class_fixed", "class_rdm_ind", "class_rdm_cor", "class_membership"}
)
_CMF_TIER_KEYS = frozenset(
    {"upper", "lower", "rand_upper", "rand_lower", "dist_upper", "dist_lower"}
)
_NON_LIKELIHOOD_KEYS = frozenset({"metadata"})
_RAW_PREFIX = "raw:"
_UNSET = object()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _canon_number(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    f = float(value)
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    if f == 0.0:
        return 0
    if f.is_integer() and abs(f) < 2**53:
        return int(f)
    return f


def _sort_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _normalise_dist_term(value: Any) -> Any:
    if isinstance(value, str) and ":" not in value:
        return f"{value}:normal"
    return value


def _canon_seq(value: Sequence[Any], key: Optional[str]) -> list[Any]:
    seq = list(value)
    if key in _TERM_SORT_KEYS:
        items = []
        for item in seq:
            if key in _DIST_TERM_KEYS:
                item = _normalise_dist_term(item)
            items.append(_canon(item, None))
        return sorted(items, key=_sort_key)
    if key in _CLASS_TERM_KEYS:
        return [
            sorted((_canon(v, None) for v in inner), key=_sort_key)
            if isinstance(inner, (list, tuple, np.ndarray)) else _canon(inner, None)
            for inner in seq
        ]
    if key in ("selected_baseline", "selected_local"):
        # Plain term sets are unordered; paired random flags are handled in
        # the legacy decoded-spec branch before reaching this helper.
        return sorted((_canon(v, None) for v in seq), key=_sort_key)
    return [_canon(v, None) for v in seq]


def _canon_mapping(obj: Mapping[str, Any]) -> dict[str, Any]:
    d = {str(k): v for k, v in obj.items()}

    # Legacy CMFMetaheuristicObjective.decode_solution() output.
    if (
        "selected_baseline" in d
        and "selected_local" in d
        and "rand_baseline" in d
        and "rand_local" in d
    ):
        def _pairs(terms, flags):
            terms = list(terms)
            flags = list(flags)
            if len(terms) != len(flags):
                return None
            return sorted(
                (
                    [_canon(t, None), bool(r)]
                    for t, r in zip(terms, flags)
                ),
                key=_sort_key,
            )

        base = _pairs(d.get("selected_baseline") or (), d.get("rand_baseline") or ())
        local = _pairs(d.get("selected_local") or (), d.get("rand_local") or ())
        if base is not None and local is not None:
            out = {
                "selected_baseline": base,
                "selected_local": local,
            }
            for extra in ("use_halton", "model"):
                if extra in d:
                    out[extra] = _canon(d[extra], extra)
            for extra in ("family", "offset_mode"):
                if extra in d:
                    out[extra] = _canon(d[extra], extra)
            return out

    # CMFAGDSObjective.spec() output: tier term lists align with random flags
    # and distribution names.  Canonicalise each tier as a sorted set of
    # (term, random, distribution) records so variable-order encodings agree.
    if all(k in d for k in ("upper", "lower")):
        def _tier(term_key, rand_key, dist_key):
            terms = list(d.get(term_key) or [])
            rand = list(d.get(rand_key) or [])
            dists = list(d.get(dist_key) or [])
            if not (len(terms) == len(rand) == len(dists)):
                return None
            records = []
            for term, rnd, dist in zip(terms, rand, dists):
                is_random = bool(rnd)
                records.append(
                    [
                        _canon(term, None),
                        is_random,
                        _canon(dist, None) if is_random else None,
                    ]
                )
            return sorted(records, key=_sort_key)

        upper = _tier("upper", "rand_upper", "dist_upper")
        lower = _tier("lower", "rand_lower", "dist_lower")
        if upper is not None and lower is not None:
            out: dict[str, Any] = {"upper": upper, "lower": lower}
            for k, v in d.items():
                if k in _CMF_TIER_KEYS or k in _NON_LIKELIHOOD_KEYS:
                    continue
                if k.startswith("_"):
                    continue
                cv = _canon(v, k)
                if cv in (None, [], {}):
                    continue
                out[k] = cv
            return out

    out = {}
    for k in sorted(d):
        if k in _NON_LIKELIHOOD_KEYS or k.startswith("_"):
            continue
        v = _canon(d[k], k)
        if v is None or v == [] or v == {}:
            continue
        out[k] = v

    # Heterogeneity terms have no likelihood effect without any random term;
    # structural signatures collapse them the same way.
    if all(k in d for k in ("rdm_terms", "rdm_cor_terms", "grouped_terms")):
        total_random = sum(
            len(list(d.get(k) or ()))
            for k in ("rdm_terms", "rdm_cor_terms", "grouped_terms")
        )
        if total_random == 0:
            out.pop("hetro_in_means", None)
            out.pop("hetro_in_variances", None)

    # Latent-class masks/membership terms are inactive in a single-class
    # model; drop them so inactive class-mask genes hash identically.
    latent = out.get("latent_classes")
    try:
        single_class = latent is not None and int(latent) <= 1
    except (TypeError, ValueError):
        single_class = False
    if single_class:
        for key in (
            "class_fixed",
            "class_rdm_ind",
            "class_rdm_cor",
            "class_membership",
            "membership_terms",
        ):
            out.pop(key, None)
    elif latent is not None:
        try:
            n_classes = int(latent)
        except (TypeError, ValueError):
            n_classes = 0
        if n_classes > 1:
            for key in ("class_fixed", "class_rdm_ind", "class_rdm_cor"):
                if isinstance(out.get(key), list):
                    out[key] = out[key][:n_classes]
            if isinstance(out.get("class_membership"), list):
                out["class_membership"] = out["class_membership"][: max(0, n_classes - 1)]
    return out


def _canon(value: Any, key: Optional[str] = None) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if _is_number(value):
        return _canon_number(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    if isinstance(value, np.ndarray):
        return _canon_seq(value.tolist(), key)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _canon_mapping(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return _canon_mapping(value)
    if isinstance(value, (set, frozenset)):
        return sorted((_canon(v, None) for v in value), key=_sort_key)
    if isinstance(value, (list, tuple)):
        return _canon_seq(value, key)
    if hasattr(value, "__dict__") and not isinstance(value, type):
        # SimpleNamespace / ordinary spec objects.
        return _canon_mapping(vars(value))
    return str(value)


def canonicalize_spec(spec: Any) -> Any:
    """Return a deterministic JSON-serialisable canonical spec structure."""

    return _canon(spec, None)


def spec_fingerprint(spec: Any) -> Optional[str]:
    """Deterministic hashable fingerprint of a decoded effective spec."""

    if spec is None:
        return None
    canonical = canonicalize_spec(spec)
    payload = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def resolve_spec_decoder(decoder: Any) -> Optional[Callable[[Any], Any]]:
    """Return a callable mapping a decision vector to its decoded spec."""

    if decoder is None:
        return None
    if callable(decoder) and not hasattr(decoder, "build_spec") and not hasattr(
        decoder, "decode_solution"
    ):
        return decoder
    if hasattr(decoder, "effective_spec"):
        fn = getattr(decoder, "effective_spec")
        if callable(fn):
            return fn
    if hasattr(decoder, "build_spec"):
        fn = getattr(decoder, "build_spec")
        return lambda decision: fn(decision)
    if hasattr(decoder, "spec") and callable(getattr(decoder, "spec")):
        fn = getattr(decoder, "spec")
        return lambda decision: fn(decision)
    if hasattr(decoder, "decode_solution"):
        fn = getattr(decoder, "decode_solution")
        return lambda decision: fn(decision)
    if hasattr(decoder, "evaluator"):
        return resolve_spec_decoder(getattr(decoder, "evaluator"))
    return None


def effective_decision_fingerprint(
    decoder: Any, decision: Any, *, repair_fn: Optional[Callable[[Any], Any]] = None
) -> Optional[str]:
    """Decode (optionally after repair) and hash the effective specification."""

    d = np.asarray(decision).copy()
    if repair_fn is not None:
        d = np.asarray(repair_fn(d))
    fn = resolve_spec_decoder(decoder)
    if fn is None:
        return _RAW_PREFIX + spec_fingerprint(
            {"decision": np.asarray(d).tolist()}
        )
    try:
        spec = fn(d)
    except Exception:
        return None
    if spec is None:
        return None
    return spec_fingerprint(spec)


def default_domains(decoder: Any, decision: Any) -> list[list[Any]]:
    """Best-effort legal gene domains for neighbour enumeration."""

    target = decoder
    if target is not None and hasattr(target, "evaluator"):
        target = getattr(target, "evaluator")
    dec = np.asarray(decision).ravel()
    n = int(dec.size)
    raw = getattr(target, "_discrete_values", None)
    if raw is not None:
        domains = [list(dict.fromkeys(list(vals))) for vals in raw]
        if len(domains) == n:
            return domains

    allowed_roles = getattr(target, "allowed_roles", None)
    variables = getattr(target, "vars", None)
    if allowed_roles and variables is not None:
        D = len(variables)
        forced = getattr(target, "_force_included_vars", set()) or set()
        banned = getattr(target, "_banned_variables", set()) or set()
        roles_domains = []
        for var in variables:
            allowed = list(
                dict.fromkeys(
                    int(r) for r in allowed_roles.get(var, [0])
                )
            )
            if var in banned and var not in forced:
                allowed = [0] or allowed
            elif var in forced:
                nonzero = [r for r in allowed if r != 0]
                if nonzero:
                    allowed = nonzero
            roles_domains.append(allowed or [0])
        domains = roles_domains
        if n >= 2 * D:
            domains += [list(range(5)) for _ in range(D)]
        if n >= 2 * D + 1:
            domains.append([0, 1])
        max_lc = int(getattr(target, "max_latent_classes", 1) or 1)
        if max_lc > 1 and n >= 2 * D + 2:
            domains.append(list(range(max_lc)))
            # Outcome and membership mask blocks.
            mask2 = list(range(max_lc + 1))
            while len(domains) < n:
                domains.append(list(mask2))
        while len(domains) < n:
            domains.append([int(dec[len(domains)])])
        return domains[:n]

    # Generic fallback: existing value plus one deterministic alternative for
    # integer codes; callers can pass explicit domains for richer spaces.
    domains = []
    for v in dec:
        try:
            iv = int(v)
            if iv == 0:
                domains.append([0, 1])
            elif abs(iv) <= 9:
                domains.append(list(range(10)))
            else:
                domains.append([iv, iv + 1])
        except Exception:
            domains.append([v])
    return domains


def score_is_failed(value: Any, limit: float = 1e12) -> bool:
    """True when an objective result carries a failure/non-finite penalty."""

    if isinstance(value, Mapping):
        vals = []
        for key in ("bic", getattr(value, "_obj_1", None) or "bic", "fitness", "score"):
            if key in value:
                vals.append(value[key])
        if not vals:
            vals = [
                v for v in value.values()
                if isinstance(v, (int, float, np.integer, np.floating))
            ]
        if not vals:
            return False
        try:
            arr = np.asarray(vals, dtype=float)
        except Exception:
            return False
        return bool((not np.isfinite(arr).all()) or (arr >= float(limit)).any())
    try:
        arr = np.asarray(value, dtype=float)
    except Exception:
        return False
    if arr.size == 0:
        return False
    return bool((not np.isfinite(arr).all()) or (arr >= float(limit)).any())


@dataclass
class SearchDiagnostics:
    """Counters for effective-spec proposal/evaluation handling."""

    raw_proposals: int = 0
    effective_proposals: int = 0
    no_op_proposals: int = 0
    retries: int = 0
    unique_evaluations: int = 0
    cache_hits: int = 0
    failed_fits: int = 0
    fallback_enumerations: int = 0
    no_distinct_neighbor: int = 0
    status: str = "ok"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def no_op_rate(self) -> float:
        return (
            float(self.no_op_proposals) / float(self.raw_proposals)
            if self.raw_proposals > 0 else 0.0
        )

    def merge(self, other: Any) -> None:
        if other is None:
            return
        if isinstance(other, SearchDiagnostics):
            other = other.as_dict()
        if not isinstance(other, Mapping):
            return
        for name in (
            "raw_proposals",
            "effective_proposals",
            "no_op_proposals",
            "retries",
            "unique_evaluations",
            "cache_hits",
            "failed_fits",
            "fallback_enumerations",
            "no_distinct_neighbor",
        ):
            try:
                setattr(self, name, int(getattr(self, name)) + int(other.get(name, 0) or 0))
            except (TypeError, ValueError):
                pass
        if other.get("status") == "no_distinct_neighbor":
            self.status = "no_distinct_neighbor"
        extra = other.get("extra")
        if isinstance(extra, Mapping):
            for k, v in extra.items():
                self.extra[k] = self.extra.get(k, 0) + v if isinstance(v, (int, float)) else v

    def as_dict(self) -> dict[str, Any]:
        return {
            "raw_proposals": int(self.raw_proposals),
            "effective_proposals": int(self.effective_proposals),
            "no_op_proposals": int(self.no_op_proposals),
            "no_op_rate": float(self.no_op_rate),
            "retries": int(self.retries),
            "unique_evaluations": int(self.unique_evaluations),
            "cache_hits": int(self.cache_hits),
            "failed_fits": int(self.failed_fits),
            "fallback_enumerations": int(self.fallback_enumerations),
            "no_distinct_neighbor": int(self.no_distinct_neighbor),
            "status": str(self.status),
            "extra": dict(self.extra),
        }


def merge_search_diagnostics(items: Iterable[Any]) -> dict[str, Any]:
    merged = SearchDiagnostics()
    for item in items:
        merged.merge(item)
    return merged.as_dict()


@dataclass
class ProposalResult:
    decision: Optional[np.ndarray]
    fingerprint: Optional[str]
    spec: Any = None
    status: str = "ok"
    attempts: int = 0
    used_fallback: bool = False


def _copy_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    if isinstance(value, list):
        return copy.deepcopy(value)
    return value


class SearchContext:
    """Shared proposal guard, fingerprint cache, and diagnostics for a run."""

    def __init__(
        self,
        decoder: Any = None,
        *,
        repair_fn: Optional[Callable[[Any], Any]] = None,
        domains: Any = None,
        max_retries: Optional[int] = None,
        diagnostics: Optional[SearchDiagnostics] = None,
        cache_store: Optional[dict[str, Any]] = None,
        evaluator: Any = None,
    ) -> None:
        self.decoder = decoder if decoder is not None else evaluator
        self.spec_fn = resolve_spec_decoder(self.decoder)
        self.repair_fn = repair_fn
        self.domains = domains
        if max_retries is None:
            try:
                max_retries = int(os.environ.get("METACOUNT_SPEC_RETRIES", DEFAULT_SPEC_RETRIES))
            except (TypeError, ValueError):
                max_retries = DEFAULT_SPEC_RETRIES
        self.max_retries = max(0, int(max_retries))
        self.diagnostics = diagnostics if diagnostics is not None else SearchDiagnostics()
        if cache_store is None:
            for candidate in (decoder, evaluator):
                if candidate is None:
                    continue
                # Only share an evaluator-style cache whose value schema is
                # the objective score.  Legacy objective adapters such as
                # CMFMetaheuristicObjective store (score, std_info) tuples in
                # their own fingerprint_cache and must pass an explicit store.
                if not callable(getattr(candidate, "fitness", None)) or not callable(
                    getattr(candidate, "build_spec", None)
                ):
                    continue
                store = getattr(candidate, "fingerprint_cache", None)
                if isinstance(store, dict):
                    cache_store = store
                    break
        self.cache_store: dict[str, Any] = cache_store if isinstance(cache_store, dict) else {}

    # ------------------------------------------------------------------
    # repair / decode / fingerprint
    # ------------------------------------------------------------------
    def repair(self, decision: Any) -> np.ndarray:
        arr = np.asarray(decision).copy()
        if self.repair_fn is not None:
            fixed = self.repair_fn(arr)
            if fixed is not None:
                arr = np.asarray(fixed)
        return arr

    def _decode(self, decision: Any) -> tuple[Optional[str], Any]:
        arr = np.asarray(decision)
        if self.spec_fn is None:
            return (
                _RAW_PREFIX + spec_fingerprint({"decision": arr.tolist()}),
                None,
            )
        try:
            spec = self.spec_fn(arr)
        except Exception:
            return None, None
        if spec is None:
            return None, None
        return spec_fingerprint(spec), spec

    def prepare(self, decision: Any) -> tuple[np.ndarray, Optional[str], Any]:
        repaired = self.repair(decision)
        fp, spec = self._decode(repaired)
        return repaired, fp, spec

    def fingerprint(self, decision: Any) -> Optional[str]:
        repaired = self.repair(decision)
        fp, _ = self._decode(repaired)
        return fp

    def raw_fingerprint(self, decision: Any) -> Optional[str]:
        """Decode/fingerprint without repair (for raw initial diagnostics)."""
        fp, _ = self._decode(np.asarray(decision))
        return fp

    def _get_domains(self, decision: Any, domains: Any = None) -> list[list[Any]]:
        dom = domains if domains is not None else self.domains
        if callable(dom):
            dom = dom(decision)
        if dom is not None:
            return [list(v) for v in dom]
        return default_domains(self.decoder, decision)

    def iter_legal_neighbours(
        self,
        current: Any,
        *,
        current_fp: Optional[str] = None,
        exclude_fps: Optional[Iterable[str]] = None,
        max_candidates: Optional[int] = None,
        max_examined: Optional[int] = None,
        domains: Any = None,
    ) -> Iterator[tuple[np.ndarray, str, Any]]:
        cur = self.repair(current)
        if current_fp is None:
            current_fp, _ = self._decode(cur)
        excluded = set()
        if current_fp:
            excluded.add(current_fp)
        if exclude_fps is not None:
            excluded.update(fp for fp in exclude_fps if fp)
        domains_list = self._get_domains(cur, domains)
        n = len(cur)
        if len(domains_list) < n:
            domains_list = list(domains_list) + [
                [cur[i]] for i in range(len(domains_list), n)
            ]
        yield_count = 0
        examined = 0
        seen: set[str] = set()
        for i in range(n):
            old = cur[i]
            for value in domains_list[i]:
                if max_examined is not None and examined >= int(max_examined):
                    return
                examined += 1
                try:
                    same = bool(value == old)
                except Exception:
                    same = False
                if same:
                    continue
                cand = cur.copy()
                cand[i] = value
                repaired = self.repair(cand)
                fp, spec = self._decode(repaired)
                if fp is None or fp in excluded or fp in seen:
                    continue
                seen.add(fp)
                yield repaired, fp, spec
                yield_count += 1
                if max_candidates is not None and yield_count >= int(max_candidates):
                    return

    # ------------------------------------------------------------------
    # proposal sampling
    # ------------------------------------------------------------------
    def propose(
        self,
        current: Any,
        propose_fn: Callable[[int], Any],
        *,
        current_fp: Optional[str] = None,
        exclude_fps: Optional[Iterable[str]] = None,
        max_retries: Optional[int] = None,
        domains: Any = None,
        max_fallback_candidates: Optional[int] = 256,
        max_fallback_examined: Optional[int] = 512,
    ) -> ProposalResult:
        """Draw a proposal that differs in effective spec from ``current``.

        Resamples up to the configured bound, then enumerates legal
        single-gene neighbours.  Returns status ``no_distinct_neighbor``
        instead of looping or refitting an identical specification.
        """

        if current_fp is None:
            current_fp = self.fingerprint(current)
        excluded = set()
        if current_fp:
            excluded.add(current_fp)
        if exclude_fps is not None:
            excluded.update(fp for fp in exclude_fps if fp)
        retries = self.max_retries if max_retries is None else max(0, int(max_retries))
        for attempt in range(retries + 1):
            if attempt > 0:
                self.diagnostics.retries += 1
            try:
                raw = propose_fn(attempt)
            except Exception:
                raw = None
            self.diagnostics.raw_proposals += 1
            if raw is None:
                self.diagnostics.no_op_proposals += 1
                continue
            repaired, fp, spec = self.prepare(raw)
            if fp is None or fp in excluded:
                self.diagnostics.no_op_proposals += 1
                continue
            self.diagnostics.effective_proposals += 1
            return ProposalResult(
                repaired, fp, spec, status="ok", attempts=attempt + 1
            )

        self.diagnostics.fallback_enumerations += 1
        for repaired, fp, spec in self.iter_legal_neighbours(
            current,
            current_fp=current_fp,
            exclude_fps=exclude_fps,
            max_candidates=max_fallback_candidates,
            max_examined=max_fallback_examined,
            domains=domains,
        ):
            self.diagnostics.raw_proposals += 1
            self.diagnostics.effective_proposals += 1
            return ProposalResult(
                repaired, fp, spec, status="ok",
                attempts=retries + 1, used_fallback=True,
            )

        self.diagnostics.raw_proposals += 1
        self.diagnostics.no_op_proposals += 1
        self.diagnostics.no_distinct_neighbor += 1
        self.diagnostics.status = "no_distinct_neighbor"
        return ProposalResult(
            None, None, None, status="no_distinct_neighbor",
            attempts=retries + 1, used_fallback=True,
        )

    # ------------------------------------------------------------------
    # fingerprint-cached objective evaluation
    # ------------------------------------------------------------------
    def evaluate_many(
        self,
        decisions: Sequence[Any],
        eval_batch_fn: Callable[[list[Any]], list[Any]],
        *,
        fingerprints: Optional[Sequence[Optional[str]]] = None,
        failed_fn: Optional[Callable[[Any], bool]] = None,
        repair: bool = True,
    ) -> list[Any]:
        items = list(decisions)
        if not items:
            return []
        if repair:
            items = [self.repair(d) for d in items]
        if fingerprints is None:
            fps = [self._decode(d)[0] for d in items]
        else:
            fps = list(fingerprints)
            if len(fps) < len(items):
                fps += [None] * (len(items) - len(fps))
            elif len(fps) > len(items):
                fps = fps[: len(items)]
        results: list[Any] = [None] * len(items)
        pending: dict[str, tuple[int, Any]] = {}
        order: list[str] = []
        index_to_key: list[Optional[str]] = [None] * len(items)

        for idx, (decision, fp) in enumerate(zip(items, fps)):
            if fp is not None and fp in self.cache_store:
                self.diagnostics.cache_hits += 1
                results[idx] = _copy_value(self.cache_store[fp])
                continue
            if fp is not None and fp in pending:
                self.diagnostics.cache_hits += 1
                index_to_key[idx] = fp
                continue
            if fp is None:
                key = f"__uncached_{idx}_{id(decision)}"
                pending[key] = (idx, decision)
                order.append(key)
                index_to_key[idx] = key
                continue
            pending[fp] = (idx, decision)
            order.append(fp)
            index_to_key[idx] = fp

        if order:
            eval_decisions = [pending[k][1] for k in order]
            self.diagnostics.unique_evaluations += len(order)
            evaluated = list(eval_batch_fn(eval_decisions))
            if len(evaluated) != len(order):
                raise ValueError(
                    "eval_batch_fn returned "
                    f"{len(evaluated)} result(s) for {len(order)} request(s)"
                )
            by_key: dict[str, Any] = {}
            for key, value in zip(order, evaluated):
                failed = bool(failed_fn(value)) if failed_fn is not None else False
                if failed:
                    self.diagnostics.failed_fits += 1
                elif not key.startswith("__uncached_"):
                    self.cache_store[key] = _copy_value(value)
                by_key[key] = value
            for idx in range(len(items)):
                key = index_to_key[idx]
                if key is not None and results[idx] is None:
                    results[idx] = _copy_value(by_key[key])
        return results

    def evaluate(
        self,
        decision: Any,
        eval_fn: Callable[[Any], Any],
        *,
        fingerprint: Any = _UNSET,
        failed_fn: Optional[Callable[[Any], bool]] = None,
        repair: bool = True,
    ) -> Any:
        prepared = self.repair(decision) if repair else np.asarray(decision).copy()
        fp = (
            self._decode(prepared)[0]
            if fingerprint is _UNSET
            else fingerprint
        )
        return self.evaluate_many(
            [prepared],
            lambda batch: [eval_fn(batch[0])],
            fingerprints=[fp],
            failed_fn=failed_fn,
            repair=False,
        )[0]
