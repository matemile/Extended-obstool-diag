#!/usr/bin/env python3
"""
Departure-based observation/background error diagnostics
(Desroziers et al. 2005 and Hollingsworth & Lonnberg 1986)
with per-cycle mean removal and bootstrap uncertainty bars.

Input: ODB ASCII dumps, one file per analysis time (cycle), named
<prefix>.mfb.<DATE> with the columns

  obstype@hdr codetype@hdr satellite_identifier@sat sensor@hdr
  vertco_reference_1@body lat@hdr lon@hdr an_depar@body
  /(tdiff(date,time,andate,antime),60) fg_depar@body obsvalue@body

For every cycle, observations are paired within the same group
(default: sensor, satellite, channel) and the pairs are put into horizontal
distance bins (default 0-20, 20-40, ... km). Sums are accumulated over the
whole period and the statistics are computed per bin as

  COV.HL.B = cOGG/N - sOG1*sOG2/N^2
  COV.DR.R = cOAG/N - sOA1*sOG2/N^2
  COV.DR.B = COV.HL.B - COV.DR.R
  sdOG1 = sqrt(sqOG1/N - (sOG1/N)^2), likewise sdOG2, sdOA1
  COR.HL.B = COV.HL.B/(sdOG1*sdOG2)
  COR.DR.R = COV.DR.R/(sdOA1*sdOG2)
  COR.DR.B = COV.DR.B/(sdOG1*sdOG2)

with OG = fg_depar (O-B), OA = an_depar (O-A), index 1 = first and
index 2 = second observation of a pair. Each pair is counted in both
orders (i,j) and (j,i), so the statistics are symmetric. Self-pairs are
excluded.

Per-cycle mean removal (--remove-cycle-mean, on by default):
  before pairing, the mean O-B and O-A of each group in each cycle is
  subtracted. This removes cycle-to-cycle varying biases (e.g. VarBC
  residuals, flow-dependent biases) that otherwise give non-decaying
  correlations. Groups with fewer than --min-cycle-obs observations in a
  cycle are skipped. Note: removing a mean estimated from n observations
  lowers covariances by roughly var/n, so keep --min-cycle-obs large
  enough (>= 20-30).

Uncertainty bars (--nboot, default 200):
  the cycles are resampled with replacement (circular block bootstrap with
  block length --block-len cycles, to account for correlation between
  consecutive cycles), the statistics are recomputed for each resample,
  and the --ci % percentile interval is written as <STAT>_lo/<STAT>_hi to
  the CSV and drawn as shaded bands (DR) and error bars (HL).

Example:
  python obsdiag_satem_unc.py --start 20261015 --end 20261124 \\
      --outdir out_unc --nproc 8 --nboot 500 --block-len 4
  python obsdiag_satem_unc.py --no-remove-cycle-mean --outdir out_nomean
  python obsdiag_satem_unc.py --outdir out_unc --plot-only
"""
import argparse
import logging
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R_EARTH = 6371.0  # km

COLUMNS = ["obstype", "codetype", "satid", "sensor", "channel", "lat", "lon",
           "an_depar", "tdiff", "fg_depar", "obsvalue"]
GROUPABLE = ["obstype", "codetype", "satid", "sensor", "channel"]
SUMS = ["NOBS", "sOG1", "sOG2", "sqOG1", "sqOG2", "sOA1", "sqOA1", "cOGG", "cOAG"]
STATS = ["COV.HL.B", "COV.DR.R", "COV.DR.B", "sdOG1", "sdOG2", "sdOA1",
         "COR.HL.B", "COR.DR.R", "COR.DR.B"]
CI_STATS = ["COV.HL.B", "COV.DR.R", "COV.DR.B", "COR.HL.B", "COR.DR.R", "COR.DR.B"]

DEFAULT_EXPS = {
    "default": "res1mwrad",
    "sigmao0.5": "res1mwrad05",
    "sigmao1.5": "res1mwrad15",
    "sigmao2.0": "res1mwrad20",
}

log = logging.getLogger("obsdiag")


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
def list_files(datadir, prefix, start, end):
    """Files <prefix>.mfb.<YYYYMMDD[HH..]> with start <= YYYYMMDD <= end."""
    pat = re.compile(re.escape(prefix) + r"\.mfb\.(\d{8,})$")
    files = []
    for name in sorted(os.listdir(datadir)):
        m = pat.match(name)
        if m and start <= m.group(1)[:8] <= end:
            files.append(os.path.join(datadir, name))
    return files


def read_file(path, max_tdiff=None, missing_abs=1.0e10):
    """Read one ODB ASCII file; header/non-numeric lines are dropped."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS,
                     comment="#", on_bad_lines="skip", dtype=str)
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    for c in ("lat", "lon", "an_depar", "fg_depar"):
        df = df[df[c].abs() < missing_abs]
    df = df[df["lat"].abs() <= 90.0]
    if max_tdiff is not None:
        df = df[df["tdiff"].abs() <= max_tdiff]
    df = df.copy()
    for c in GROUPABLE:
        df[c] = df[c].astype(np.int64)
    return df


def apply_filters(df, filters):
    for col, values in filters.items():
        if values:
            df = df[df[col].isin(values)]
    return df


# --------------------------------------------------------------------------
# Pairing and accumulation
# --------------------------------------------------------------------------
def accumulate_group(lat, lon, og, oa, edges):
    """Binned sums over all observation pairs of one group/cycle."""
    nb = len(edges) - 1
    acc = np.zeros((len(SUMS), nb))
    if len(lat) < 2:
        return acc
    la, lo = np.radians(lat), np.radians(lon)
    xyz = np.column_stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)))
    chord_max = 2.0 * np.sin(min(edges[-1] / (2.0 * R_EARTH), np.pi / 2))
    pairs = cKDTree(xyz).query_pairs(chord_max, output_type="ndarray")
    if len(pairs) == 0:
        return acc
    i, j = pairs[:, 0], pairs[:, 1]
    chord = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    dist = 2.0 * R_EARTH * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    b = np.searchsorted(edges, dist, side="right") - 1
    ok = (b >= 0) & (b < nb)
    i, j, b = i[ok], j[ok], b[ok]

    # both orderings of every pair
    I = np.concatenate((i, j))
    J = np.concatenate((j, i))
    B = np.concatenate((b, b))
    og1, og2, oa1 = og[I], og[J], oa[I]
    weights = {
        "NOBS": None,
        "sOG1": og1, "sOG2": og2,
        "sqOG1": og1 * og1, "sqOG2": og2 * og2,
        "sOA1": oa1, "sqOA1": oa1 * oa1,
        "cOGG": og1 * og2, "cOAG": oa1 * og2,
    }
    for k, name in enumerate(SUMS):
        acc[k] = np.bincount(B, weights=weights[name], minlength=nb)
    return acc


def process_file(path, edges, group_by, filters, max_tdiff,
                 remove_mean, min_cycle_obs):
    """Return {group_key: sums array} for one cycle (one file)."""
    try:
        df = apply_filters(read_file(path, max_tdiff), filters)
    except Exception as exc:  # keep going on broken files
        log.warning("Skipping %s: %s", path, exc)
        return {}
    out = {}
    groups = df.groupby(group_by, sort=False) if group_by else [((), df)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        og = g["fg_depar"].to_numpy(dtype=float)
        oa = g["an_depar"].to_numpy(dtype=float)
        if remove_mean:
            if len(og) < min_cycle_obs:
                continue
            og = og - og.mean()
            oa = oa - oa.mean()
        out[key] = accumulate_group(g["lat"].to_numpy(dtype=float),
                                    g["lon"].to_numpy(dtype=float), og, oa, edges)
    return out


def run_experiment(files, edges, group_by, filters, max_tdiff, nproc,
                   remove_mean, min_cycle_obs):
    """Return a list (one entry per cycle, in file order) of {key: sums}."""
    func = partial(process_file, edges=edges, group_by=group_by,
                   filters=filters, max_tdiff=max_tdiff,
                   remove_mean=remove_mean, min_cycle_obs=min_cycle_obs)
    results = []
    if nproc > 1:
        with ProcessPoolExecutor(nproc) as ex:
            for n, res in enumerate(ex.map(func, files, chunksize=1), 1):
                results.append(res)
                _progress(n, len(files))
    else:
        for n, res in enumerate(map(func, files), 1):
            results.append(res)
            _progress(n, len(files))
    return results


def _progress(n, nfiles):
    if n % 20 == 0 or n == nfiles:
        log.info("  %d/%d files", n, nfiles)


def stack_cycles(results, nbins, group_by, pooled):
    """{key: array(ncycles, len(SUMS), nbins)}, zeros where a cycle lacks a key."""
    keys = []
    for res in results:
        for k in res:
            if k not in keys:
                keys.append(k)
    ncyc = len(results)
    stacked = {k: np.zeros((ncyc, len(SUMS), nbins)) for k in keys}
    for c, res in enumerate(results):
        for k, acc in res.items():
            stacked[k][c] = acc
    if pooled and len(keys) > 1:
        stacked[("ALL",) * len(group_by)] = sum(stacked.values())
    return stacked


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def stats_from_sums(S):
    """S[..., k, bin] with k in SUMS order -> {stat: array[..., bin]}."""
    s = {name: S[..., k, :] for k, name in enumerate(SUMS)}
    with np.errstate(divide="ignore", invalid="ignore"):
        N = np.where(s["NOBS"] > 0, s["NOBS"], np.nan)
        out = {}
        out["COV.HL.B"] = s["cOGG"] / N - s["sOG1"] * s["sOG2"] / N ** 2
        out["COV.DR.R"] = s["cOAG"] / N - s["sOA1"] * s["sOG2"] / N ** 2
        out["COV.DR.B"] = out["COV.HL.B"] - out["COV.DR.R"]
        out["sdOG1"] = np.sqrt(np.clip(s["sqOG1"] / N - (s["sOG1"] / N) ** 2, 0, None))
        out["sdOG2"] = np.sqrt(np.clip(s["sqOG2"] / N - (s["sOG2"] / N) ** 2, 0, None))
        out["sdOA1"] = np.sqrt(np.clip(s["sqOA1"] / N - (s["sOA1"] / N) ** 2, 0, None))
        out["COR.HL.B"] = out["COV.HL.B"] / (out["sdOG1"] * out["sdOG2"])
        out["COR.DR.R"] = out["COV.DR.R"] / (out["sdOA1"] * out["sdOG2"])
        out["COR.DR.B"] = out["COV.DR.B"] / (out["sdOG1"] * out["sdOG2"])
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in out.items()}


def bootstrap_weights(ncyc, nboot, block_len, rng):
    """(nboot, ncyc) counts of how often each cycle is drawn
    (circular block bootstrap)."""
    block_len = max(1, min(block_len, ncyc))
    nblocks = int(np.ceil(ncyc / block_len))
    starts = rng.integers(0, ncyc, size=(nboot, nblocks))
    idx = (starts[:, :, None] + np.arange(block_len)) % ncyc
    idx = idx.reshape(nboot, -1)[:, :ncyc]
    W = np.zeros((nboot, ncyc))
    for b in range(nboot):
        W[b] = np.bincount(idx[b], minlength=ncyc)
    return W


def group_label(group_by, key):
    if not group_by:
        return "all"
    return "_".join(f"{c}{v}" for c, v in zip(group_by, key))


def totals_to_frame(exp, stacked, edges, group_by, W=None, ci=95.0):
    rows = []
    q = [(100.0 - ci) / 2.0, 100.0 - (100.0 - ci) / 2.0]
    for key, arr in stacked.items():
        S = arr.sum(axis=0)
        d = pd.DataFrame(S.T, columns=SUMS)
        d.insert(0, "bin_hi", edges[1:])
        d.insert(0, "bin_lo", edges[:-1])
        d.insert(0, "dist", 0.5 * (edges[:-1] + edges[1:]))
        d.insert(0, "group", group_label(group_by, key))
        for c, v in zip(group_by, key):
            d.insert(1, c, v)
        d.insert(0, "experiment", exp)
        d["NCYC"] = (arr[:, 0, :] > 0).sum(axis=0)
        for name, val in stats_from_sums(S).items():
            d[name] = val
        if W is not None:
            boot = stats_from_sums(np.einsum("bc,ckn->bkn", W, arr))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                for name in CI_STATS:
                    lo, hi = np.nanpercentile(boot[name], q, axis=0)
                    d[f"{name}_lo"] = lo
                    d[f"{name}_hi"] = hi
        rows.append(d)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def _band(ax, d, x, name, color):
    lo, hi = f"{name}_lo", f"{name}_hi"
    if lo in d and hi in d:
        ax.fill_between(x, d[lo], d[hi], color=color, alpha=0.18, lw=0)


def _bars(ax, d, x, name, color):
    lo, hi = f"{name}_lo", f"{name}_hi"
    if lo in d and hi in d:
        yerr = np.vstack(((d[name] - d[lo]).clip(lower=0),
                          (d[hi] - d[name]).clip(lower=0)))
        ax.errorbar(x, d[name], yerr=yerr, fmt="none", ecolor=color,
                    capsize=2, alpha=0.7, lw=0.8)


def plot_group(data, group, outfile, min_nobs, xmax=None, subtitle=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    (axR, axBcor), (axBcov, axN) = axes
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for k, (exp, d) in enumerate(data.groupby("experiment", sort=False)):
        d = d.sort_values("dist")
        d = d[d["NOBS"] >= max(min_nobs, 1)]
        if d.empty:
            continue
        c = colors[k % len(colors)]
        x = d["dist"]
        axR.plot(x, d["COR.DR.R"], "o-", color=c, label=exp)
        _band(axR, d, x, "COR.DR.R", c)
        axBcor.plot(x, d["COR.DR.B"], "o-", color=c, label=f"{exp} DR")
        _band(axBcor, d, x, "COR.DR.B", c)
        axBcor.plot(x, d["COR.HL.B"], "s--", color=c, mfc="none", label=f"{exp} HL")
        _bars(axBcor, d, x, "COR.HL.B", c)
        axBcov.plot(x, d["COV.DR.B"], "o-", color=c, label=f"{exp} DR")
        _band(axBcov, d, x, "COV.DR.B", c)
        axBcov.plot(x, d["COV.HL.B"], "s--", color=c, mfc="none", label=f"{exp} HL")
        _bars(axBcov, d, x, "COV.HL.B", c)
        axN.plot(x, d["NOBS"], "o-", color=c, label=exp)

    axR.set_title("R correlation (Desroziers)")
    axBcor.set_title("B correlation (DR solid+band, HL dashed+bars)")
    axBcov.set_title("B covariance (DR solid+band, HL dashed+bars)")
    axN.set_title("Number of pairs per bin")
    axR.set_ylabel("correlation")
    axBcor.set_ylabel("correlation")
    axBcov.set_ylabel("covariance")
    axN.set_ylabel("pairs")
    axN.set_yscale("log")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
        ax.axhline(0.0, color="k", lw=0.6)
        ax.legend(fontsize=7)
        if xmax:
            ax.set_xlim(0, xmax)
    for ax in axes[1]:
        ax.set_xlabel("separation distance [km]")
    fig.suptitle(f"{group}\n{subtitle}" if subtitle else group)
    fig.tight_layout()
    fig.savefig(outfile, dpi=120)
    plt.close(fig)


def make_plots(stats, outdir, min_nobs, xmax, subtitle=""):
    os.makedirs(outdir, exist_ok=True)
    for group, d in stats.groupby("group", sort=False):
        outfile = os.path.join(outdir, f"diag_{group}.png")
        plot_group(d, group, outfile, min_nobs, xmax, subtitle)
        log.info("Wrote %s", outfile)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def int_list(s):
    return [int(v) for v in s.split(",") if v.strip()] if s else []


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datadir", default="/ec/res4/scratch/sbz/thinning_sigmao/SATEM")
    p.add_argument("--exp", action="append", metavar="LABEL=PREFIX",
                   help="experiment label and file prefix (repeatable); "
                        "default: the 4 res1mwrad* experiments")
    p.add_argument("--start", default="20261015", help="first date YYYYMMDD")
    p.add_argument("--end", default="20261124", help="last date YYYYMMDD")
    p.add_argument("--bin-width", type=float, default=20.0, help="km")
    p.add_argument("--max-dist", type=float, default=400.0, help="km")
    p.add_argument("--group-by", default="sensor,satid,channel",
                   help=f"comma list from {GROUPABLE}; pairs are only formed "
                        "within a group. Empty string pools everything.")
    p.add_argument("--pooled", action="store_true",
                   help="also output the sum over all groups as group 'ALL'")
    p.add_argument("--obstype", type=int_list, default=[])
    p.add_argument("--codetype", type=int_list, default=[])
    p.add_argument("--satid", type=int_list, default=[])
    p.add_argument("--sensor", type=int_list, default=[])
    p.add_argument("--channel", type=int_list, default=[])
    p.add_argument("--max-tdiff", type=float, default=None,
                   help="keep only |tdiff| <= value (minutes)")
    p.add_argument("--remove-cycle-mean", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="subtract the per-cycle, per-group mean O-B and O-A "
                        "before pairing (default: on)")
    p.add_argument("--min-cycle-obs", type=int, default=20,
                   help="with mean removal: skip groups with fewer obs in a cycle")
    p.add_argument("--nboot", type=int, default=200,
                   help="bootstrap resamples for uncertainty bars (0 = off)")
    p.add_argument("--block-len", type=int, default=1,
                   help="bootstrap block length in cycles (e.g. cycles per day)")
    p.add_argument("--ci", type=float, default=95.0, help="confidence level in %%")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--min-nobs", type=int, default=100,
                   help="do not plot bins with fewer pairs")
    p.add_argument("--xmax", type=float, default=None, help="x-axis limit (km)")
    p.add_argument("--nproc", type=int, default=1)
    p.add_argument("--outdir", default="obsdiag_out")
    p.add_argument("--plot-only", action="store_true",
                   help="re-plot from <outdir>/stats_*.csv")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    exps = dict(DEFAULT_EXPS)
    if args.exp:
        exps = dict(e.split("=", 1) for e in args.exp)
    os.makedirs(args.outdir, exist_ok=True)

    subtitle = ("cycle mean removed" if args.remove_cycle_mean else "no cycle-mean removal")
    if args.nboot > 0:
        subtitle += f", {args.ci:g}% bootstrap CI (n={args.nboot}, block={args.block_len})"

    if args.plot_only:
        frames = []
        for label in exps:
            f = os.path.join(args.outdir, f"stats_{label}.csv")
            if os.path.exists(f):
                frames.append(pd.read_csv(f))
            else:
                log.warning("Missing %s", f)
        subtitle = ""
    else:
        group_by = [c.strip() for c in args.group_by.split(",") if c.strip()]
        bad = set(group_by) - set(GROUPABLE)
        if bad:
            raise SystemExit(f"Invalid --group-by columns: {sorted(bad)}")
        edges = np.arange(0.0, args.max_dist + 0.5 * args.bin_width, args.bin_width)
        filters = {c: getattr(args, c) for c in GROUPABLE}
        rng = np.random.default_rng(args.seed)
        frames = []
        for label, prefix in exps.items():
            files = list_files(args.datadir, prefix, args.start, args.end)
            log.info("Experiment %s (%s): %d files", label, prefix, len(files))
            if not files:
                continue
            results = run_experiment(files, edges, group_by, filters,
                                     args.max_tdiff, args.nproc,
                                     args.remove_cycle_mean, args.min_cycle_obs)
            stacked = stack_cycles(results, len(edges) - 1, group_by, args.pooled)
            W = (bootstrap_weights(len(files), args.nboot, args.block_len, rng)
                 if args.nboot > 0 else None)
            stats = totals_to_frame(label, stacked, edges, group_by, W, args.ci)
            out = os.path.join(args.outdir, f"stats_{label}.csv")
            stats.to_csv(out, index=False, float_format="%.6g")
            log.info("Wrote %s", out)
            frames.append(stats)

    frames = [f for f in frames if not f.empty]
    if not frames:
        raise SystemExit("No statistics to plot.")
    make_plots(pd.concat(frames, ignore_index=True), args.outdir,
               args.min_nobs, args.xmax, subtitle)


if __name__ == "__main__":
    main()
