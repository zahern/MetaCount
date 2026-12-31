"""Forecasts several inspections ahead for :class:`pavement_joint.PavementJointSearch`, and the number of clusters chosen by them.

Each cluster forecasts with its own error structure and functional form, by the rule of its one-step prediction with the forecast fed back:

* independent errors (``ols``) return to the regression line at once;
* ``ar1`` and ``ar2`` return to it gradually, from the last errors;
* ``random_walk`` continues from the last level with the drift and the changes of the variables;
* ``nur`` moves slowly from the last level to its long-run level.

A step is one inspection, not one year: the time between inspections enters through the time variable only.

The benchmark is "no change": every later level equals the last known one.  Pavement condition is persistent, so it is hard to beat, and a model with a
better BIC need not beat it.  :func:`compare_clusters` therefore reports it next to every number of clusters.

>>> choice = compare_clusters(df, dict(continuous=["age", "aadt"], categorical=["f_class"]), clusters=(1, 2, 3), hold_back=2)
>>> choice.table, choice.best, choice.beats_no_change
>>> forecast_future(choice.result, steps=5, gap=1, growth={"aadt": .02})
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .pavement_joint import PavementJointResult, PavementJointSearch, PavementPanel

__all__ = ["ClusterComparison", "compare_clusters", "forecast_future", "forecast_known", "future_rows"]


def _recursion(panel, f):
    """The one-step prediction of row t as ``const[t] + lag1 y[t-1] + lag2[t] y[t-2]``, on the scale of the cluster's functional form."""
    M, p, code = panel.designs[f.form_index], len(f.kept) + 1, f.code
    xb = M[:, f.kept + 1] @ f.b[1:p]
    before, second = np.r_[0., xb[:-1]], np.r_[0., 0., xb[:-2]][:len(xb)]
    lag2 = np.where(panel.pos >= 2, f.rho2, 0.) if code == 6 else np.zeros(panel.n)
    if code == 0:
        return f.b[0] + xb, 0., lag2
    if code == 2:
        return f.b[0] + xb - before, 1., lag2
    if code == 3:
        return f.b[0] + xb + (1 - f.rho1) * f.b[-1], f.rho1, lag2
    return f.b[0] * (1 - f.rho1 - lag2) + xb - f.rho1 * before - lag2 * second, f.rho1, lag2


def _paths(result, panel, labels, first, draws=0, rng=None):
    """Log response of every row: known before a segment's position ``first``, forecast from there on.  With draws, one column per simulated path."""
    o, y = result.options, np.repeat(panel.y[:, None], max(draws, 1), 1)
    step = panel.pos - first[panel.seg] + 1
    cap, lo, hi = int(o[5]), o[6], o[7]
    for k, f in enumerate(result.fits):
        rows = np.flatnonzero((labels == k)[panel.seg] & (step > 0))
        if not len(rows):
            continue
        const, lag1, lag2 = _recursion(panel, f)
        raw, capped = panel.forms[f.form_index] == "linear", cap == 1 or (cap == 2 and f.code != 0)
        order = rows[np.argsort(step[rows], kind="stable")]
        for t in np.split(order, np.flatnonzero(np.diff(step[order])) + 1):          # all segments, one inspection at a time
            one, two = y[t - 1], y[np.maximum(t - 2, 0)]
            if raw:
                one, two = np.exp(one), np.exp(two)
            m = const[t, None] + lag1 * one + lag2[t, None] * two
            if capped:                                      # the rule of the one-step prediction: no improvement without treatment
                m = np.log(np.maximum(m, 1e-6)) if raw else m
                m = np.maximum(np.minimum(np.minimum(m, y[t - 1]), hi), lo)
                m = np.exp(m) if raw else m
            if draws:
                m = m + rng.normal(0, f.sigma, m.shape)
            y[t] = np.log(np.maximum(m, 1e-6)) if raw else m
    return y


def _with_last_known(panel, first, keep):
    """The panel with every variable except ``keep`` held at its last known value over the forecast rows."""
    df, later = panel.frame.copy(), panel.pos >= first[panel.seg]
    origin = (panel.start + first - 1)[panel.seg]
    for c in panel.args["continuous"] + panel.args["categorical"]:
        if c not in keep:
            v = df[c].to_numpy()
            df[c] = np.where(later, v[origin], v)
    return PavementPanel(df, reference=panel)


def _labels(result, panel):
    at = {s: k for s, k in zip(result.panel.ids, result.labels)}
    unknown = [s for s in panel.ids if s not in at]
    if unknown:
        raise ValueError(f"{len(unknown)} segment(s) have no cluster, for example {unknown[0]!r}; pass labels")
    return np.array([at[s] for s in panel.ids])


def forecast_known(result: PavementJointResult, panel: PavementPanel, known, labels=None, covariates: str = "last", draws: int = 500, level: float = .9,
                   seed: int = 0) -> pd.DataFrame:
    """Forecast the later observations of a panel from its earlier ones.

    ``known``: number of leading observations of each segment that may be used (one number, or one per segment in the order of ``panel.ids``); at least 1.
    ``covariates``: ``"last"`` keeps every variable but time at its last known value, as in a real forecast; ``"observed"`` uses the recorded values.
    ``draws``: simulated paths for the range that holds a share ``level`` of outcomes, given the fitted model; the uncertainty of its coefficients, of
    the clusters and of future variables is not in it.  0 for no range.

    Returns one row per forecast observation: ``step`` (inspections ahead), ``observed``, ``forecast``, ``no_change`` and the range, as unlogged
    responses, with the cluster and its error structure.
    """
    if covariates not in ("last", "observed"):
        raise ValueError("covariates must be 'last' or 'observed'")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    first = np.broadcast_to(np.asarray(known, int), panel.S).copy()
    if (first < 1).any():
        raise ValueError("a forecast needs at least one known observation of each segment")
    labels = _labels(result, panel) if labels is None else np.asarray(labels)
    if labels.shape != (panel.S,) or not np.isin(labels, np.arange(len(result.fits))).all():
        raise ValueError(f"labels must give a cluster from 0 to {len(result.fits) - 1} for each of the {panel.S} segments")
    source = panel if covariates == "observed" else _with_last_known(panel, first, {panel.args["time_col"]})
    r = np.flatnonzero(panel.pos >= first[panel.seg])
    s, back = panel.seg[r], np.exp
    out = pd.DataFrame({panel.args["segment_col"]: panel.ids[s]})
    if panel.args["time_col"]:
        out[panel.args["time_col"]] = panel.frame[panel.args["time_col"]].to_numpy()[r]
    out["step"], out["cluster"] = panel.pos[r] - first[s] + 1, labels[s] + 1
    out["structure"] = np.array([f.structure for f in result.fits])[labels[s]]
    out["observed"] = back(panel.y[r])
    out["forecast"] = back(_paths(result, source, labels, first)[r, 0])
    out["no_change"] = back(panel.y[(panel.start + first - 1)[s]])
    if draws:
        y = _paths(result, source, labels, first, int(draws), np.random.default_rng(seed))[r]
        out["lower"], out["upper"] = back(np.quantile(y, [(1 - level) / 2, (1 + level) / 2], axis=1))
    return out


def future_rows(panel: PavementPanel, steps: int, gap: float = 1., growth: Optional[Mapping[str, float]] = None, segments=None) -> pd.DataFrame:
    """Rows for the next ``steps`` inspections of each segment, ``gap`` time units apart.

    Variables keep their last value; ``growth`` gives a rate per time unit for those that grow, such as ``{"aadt": .02}``.  Edit the rows to describe
    another future, and pass them to :func:`forecast_future`."""
    time, growth = panel.args["time_col"], dict(growth or {})
    if int(steps) != steps or steps < 1 or not gap > 0:
        raise ValueError("steps must be a positive whole number and gap positive")
    if time is None:
        raise ValueError("future rows need a time variable")
    unknown = set(growth) - set(panel.args["continuous"]) | {time} & set(growth)
    if unknown:
        raise ValueError(f"growth applies to continuous variables other than time; not to {sorted(unknown)}")
    if growth and not panel.args["log"]:
        raise ValueError("growth needs the untransformed data (log=True)")
    inside = np.ones(panel.S, bool) if segments is None else np.isin(panel.ids, np.asarray(list(segments)))
    last = panel.frame.iloc[(panel.start + panel.nobs - 1)[inside]]
    out = last.loc[last.index.repeat(int(steps))].reset_index(drop=True)
    ahead = np.tile(np.arange(1, int(steps) + 1), inside.sum()) * gap
    out[time] = out[time].to_numpy(float) + ahead
    for c, rate in growth.items():
        out[c] = out[c].to_numpy(float) * (1 + rate) ** ahead
    return out


def forecast_future(result: PavementJointResult, steps: int = 5, gap: float = 1., growth: Optional[Mapping[str, float]] = None, future: Optional[pd.DataFrame] = None,
                    draws: int = 500, level: float = .9, seed: int = 0) -> pd.DataFrame:
    """Forecast every segment beyond its last observation, without treatment.

    ``future``: rows from :func:`future_rows` with other assumptions about the variables; its response is ignored.  See :func:`forecast_known` for the
    columns; there is no ``observed``."""
    panel = result.panel
    future = future_rows(panel, steps, gap, growth) if future is None else future.copy()
    segment, time, psi = (panel.args[c] for c in ("segment_col", "time_col", "psi_col"))
    if time is None:
        raise ValueError("a forecast needs a time variable")
    last = pd.Series(panel.frame[time].to_numpy()[panel.start + panel.nobs - 1], index=panel.ids)
    if not future[segment].isin(panel.ids).all():
        raise ValueError("future rows name segments that the model has not seen")
    if (future[time].to_numpy() <= last[future[segment]].to_numpy()).any():
        raise ValueError("future rows must be later than the last observation of their segment")
    future[psi] = panel.frame[psi].iloc[0]                  # replaced by the forecast before it is used
    inside = np.isin(panel.ids, future[segment].unique())
    both = pd.concat([panel.frame[inside[panel.seg]], future[panel.frame.columns]], ignore_index=True)
    whole = PavementPanel(both, reference=panel)
    out = forecast_known(result, whole, panel.nobs[inside], result.labels[inside], "observed", draws, level, seed)
    return out.drop(columns="observed")


@dataclass
class ClusterComparison:
    """Forecasts of held-back inspections by number of clusters.

    ``table``: one row per number of clusters, and one for no change: training BIC, RMSE of the log response, MAE and R2 of the response, the share of
    outcomes inside the range, and ``skill``, the reduction of the squared log error relative to no change (negative: worse than no change).
    ``by_step`` and ``by_cluster`` split the errors by inspections ahead and by cluster with its error structure.
    ``best``: number of clusters with the smallest held-out error.  ``result``: that model, refitted on all the data unless ``refit=False``.
    """

    table: pd.DataFrame
    by_step: pd.DataFrame
    by_cluster: pd.DataFrame
    best: int
    beats_no_change: bool
    result: PavementJointResult
    trained: dict
    forecasts: dict


def _errors(d, column="forecast"):
    e, f = np.log(d.observed / d[column]), d.observed - d[column]
    spread = ((d.observed - d.observed.mean()) ** 2).sum()
    return dict(n=len(d), rmse_log=float(np.sqrt(np.mean(e ** 2))), mae=float(np.abs(f).mean()), r2=float(1 - (f ** 2).sum() / spread) if spread > 0 else np.nan)


def _scored(d):
    out, base = _errors(d), _errors(d, "no_change")["rmse_log"]
    out["skill"] = 1 - (out["rmse_log"] / base) ** 2 if base > 0 else np.nan
    if "lower" in d:
        out["inside_range"] = float(((d.observed >= d.lower) & (d.observed <= d.upper)).mean())
    return out


def compare_clusters(df: pd.DataFrame, panel: Mapping, clusters: Sequence[int] = (1, 2, 3), hold_back: int = 2, seeds: Sequence[int] = (0,), refit: bool = True,
                     covariates: str = "last", draws: int = 200, level: float = .9, **search) -> ClusterComparison:
    """Choose the number of clusters by forecasts of each segment's last ``hold_back`` inspections, which the searches do not see.

    ``panel``: arguments of :class:`PavementPanel`.  ``search``: other arguments of :class:`PavementJointSearch`.  The search itself minimises the BIC of
    the earlier inspections; with several ``seeds`` the run with the best BIC counts.  Segments with fewer than ``hold_back + 2`` observations are used
    for training only.  The held-back inspections choose the number of clusters, so the error of the chosen model is slightly optimistic.
    """
    clusters, seeds = list(dict.fromkeys(int(k) for k in clusters)), list(seeds)
    if not clusters or not seeds or int(hold_back) != hold_back or hold_back < 1:
        raise ValueError("clusters and seeds must not be empty and hold_back must be a positive whole number")
    args = dict(panel)
    segment, time = args.get("segment_col", "sample_id"), args.get("time_col", "age")
    if time is None:
        raise ValueError("holding back later inspections needs a time variable")
    df = df.sort_values([segment, time], kind="stable").reset_index(drop=True)
    size, place = df.groupby(segment)[segment].transform("size"), df.groupby(segment).cumcount()
    held = ((size >= hold_back + 2) & (place >= size - hold_back)).to_numpy()
    if not held.any():
        raise ValueError(f"no segment has the {hold_back + 2} observations needed to hold back {hold_back}")
    train = PavementPanel(df[~held], **args)
    test_ids = df.loc[held, segment].unique()
    whole = df[df[segment].isin(test_ids)]
    unseen = [c for c in args.get("categorical", ()) if not whole[c].isin(df.loc[~held, c].unique()).all()]
    if unseen and covariates == "observed":
        warnings.warn(f"held-back inspections have levels of {unseen} that the earlier ones lack; they count as the reference level", stacklevel=2)
    whole = PavementPanel(whole, reference=train)
    known, trained, forecasts, rows, steps, members = whole.nobs - int(hold_back), {}, {}, [], [], []
    for k in clusters:
        runs = [PavementJointSearch(train, n_clusters=k, seed=s, **search).run() for s in seeds]
        best = min(runs, key=lambda r: r.bic)
        d = forecast_known(best, whole, known, covariates=covariates, draws=draws, level=level)
        trained[k], forecasts[k] = best, d
        rows.append(dict(clusters=k, bic=best.bic, **_scored(d)))
        steps += [dict(clusters=k, step=s, **_scored(g)) for s, g in d.groupby("step")]
        members += [dict(clusters=k, cluster=c, structure=best.fits[c - 1].structure, form=best.fits[c - 1].form, **_scored(g)) for c, g in d.groupby("cluster")]
    table = pd.DataFrame(rows)
    best = int(table.clusters[table.rmse_log.idxmin()])
    beats = bool(table.skill.max() > 0)
    table = pd.concat([table, pd.DataFrame([dict(clusters="no change", **_errors(forecasts[best], "no_change"), skill=0.)])], ignore_index=True)
    if not beats:
        warnings.warn("no model forecasts the held-back inspections better than no change", stacklevel=2)
    result = trained[best]
    if refit:
        everything = PavementPanel(df, **args)
        result = min((PavementJointSearch(everything, n_clusters=best, seed=s, **search).run() for s in seeds), key=lambda r: r.bic)
    return ClusterComparison(table, pd.DataFrame(steps), pd.DataFrame(members), best, beats, result, trained, forecasts)
