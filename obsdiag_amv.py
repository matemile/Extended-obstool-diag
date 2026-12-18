#!/usr/bin/env python3
"""
Departure-based observation/background error diagnostics
(Desroziers et al. 2005 and Hollingsworth & Lonnberg 1986).

Input: ODB ASCII dumps, one file per analysis time, named <prefix>.mfb.<DATE>
with the columns

  obstype@hdr codetype@hdr satellite_identifier@sat sensor@hdr
  vertco_reference_1@body lat@hdr lon@hdr an_depar@body
  /(tdiff(date,time,andate,antime),60) fg_depar@body obsvalue@body varno@body

If the first line of a file is a header (column names, e.g. varno@body),
the columns are identified by name and may come in any order. Without a
header, the order above is assumed, i.e. varno is the 12th column.

varno: u and v components (varno 3 = u, 4 = v by default, see --varno) are
never paired with each other; statistics and figures are made separately
for each component.

AMV version: vertco_reference_1 is the AMV pressure (Pa or hPa, detected
automatically). Each observation is assigned to a pressure layer
(default 1000-900, 900-800, ..., 200-100 hPa; set with --layers), and
observations outside all layers are dropped.

For every analysis time, observations are paired within the same group
(default: varno and layer) and the pairs are put into horizontal distance
bins (default 0-20, 20-40, ... km). One figure is produced per group, i.e.
per wind component and layer by default. Sums are accumulated over the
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

Example:
  python obsdiag_amv.py --start 20261015 --end 20261124 --outdir out_amv --nproc 8
  python obsdiag_amv.py --layers 1000,850,700,500,400,300,250,200,100
  python obsdiag_amv.py --group-by satid,layer       # per satellite and layer
  python obsdiag_amv.py --outdir out_amv --plot-only
"""
import argparse
import logging
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R_EARTH = 6371.0  # km

COLUMNS = ["obstype", "codetype", "satid", "sensor", "pressure", "lat", "lon",
           "an_depar", "tdiff", "fg_depar", "obsvalue", "varno"]
INT_COLUMNS = ["obstype", "codetype", "satid", "sensor", "varno"]
GROUPABLE = INT_COLUMNS + ["layer"]
# may be absent from the file (set to -1); everything else is required
OPTIONAL_COLUMNS = {"obstype", "codetype", "satid", "sensor", "obsvalue"}
DEFAULT_LAYERS = "1000,900,800,700,600,500,400,300,200,100"  # hPa
VARNO_NAMES = {3: "u", 4: "v"}
# ODB header column base names -> internal names
HEADER_ALIASES = {"satellite_identifier": "satid", "vertco_reference_1": "pressure"}
SUMS = ["NOBS", "sOG1", "sOG2", "sqOG1", "sqOG2", "sOA1", "sqOA1", "cOGG", "cOAG"]
STATS = ["COV.HL.B", "COV.DR.R", "COV.DR.B", "sdOG1", "sdOG2", "sdOA1",
         "COR.HL.B", "COR.DR.R", "COR.DR.B"]

DEFAULT_EXPS = {
    "default": "resamv",
    "sigmao0.5": "resamv05",
    "sigmao1.5": "resamv15",
    "sigmao2.0": "resamv20",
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


def header_columns(path):
    """Column names from the file header, or None if there is no header."""
    with open(path) as fh:
        for line in fh:
            line = line.strip().lstrip("#").strip()
            if line:
                break
        else:
            return None
    tokens = line.split()
    if not any("@" in t or "tdiff" in t for t in tokens):
        return None
    names = []
    for k, tok in enumerate(tokens):
        tok = tok.strip("'\"")
        base = tok.split("@")[0].lower()
        if "tdiff" in tok:
            names.append("tdiff")
        else:
            names.append(HEADER_ALIASES.get(base, base) or f"col{k}")
    return names


def read_file(path, max_tdiff=None, missing_abs=1.0e10):
    """Read one ODB ASCII file; header/non-numeric lines are dropped."""
    names = header_columns(path) or COLUMNS
    missing = set(COLUMNS) - set(names) - OPTIONAL_COLUMNS
    if missing:
        raise ValueError(f"missing columns {sorted(missing)} (header: {names})")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=names,
                     comment="#", on_bad_lines="skip", dtype=str)
    df = df[[c for c in COLUMNS if c in df.columns]]
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=[c for c in df.columns if c != "obsvalue"])
    for c in OPTIONAL_COLUMNS - set(df.columns):
        df[c] = -1  # absent in this file
    for c in ("lat", "lon", "an_depar", "fg_depar"):
        df = df[df[c].abs() < missing_abs]
    df = df[df["lat"].abs() <= 90.0]
    if max_tdiff is not None:
        df = df[df["tdiff"].abs() <= max_tdiff]
    df = df.copy()
    for c in INT_COLUMNS:
        df[c] = df[c].astype(np.int64)
    return df


def layer_label(p_bottom, p_top):
    return f"{p_bottom:g}-{p_top:g}hPa"


def assign_layers(df, layers, units="auto"):
    """Add 'layer' column (e.g. '1000-900hPa'); drop obs outside all layers.

    layers: pressure edges in hPa, any order. A layer holds p_top < p <= p_bottom.
    """
    p = df["pressure"].to_numpy(dtype=float)
    if units == "Pa" or (units == "auto" and len(p) and np.nanmedian(p) > 2000.0):
        p = p / 100.0
    edges = np.sort(np.asarray(layers, dtype=float))  # ascending
    idx = np.searchsorted(edges, p, side="left")      # edges[idx-1] < p <= edges[idx]
    ok = (idx > 0) & (idx < len(edges))
    labels = np.array([layer_label(edges[k], edges[k - 1]) for k in range(1, len(edges))])
    df = df[ok].copy()
    df["pressure_hPa"] = p[ok]
    df["layer"] = labels[idx[ok] - 1]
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
    """Binned sums over all observation pairs of one group/analysis time."""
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


def process_file(path, edges, group_by, filters, max_tdiff, layers, p_units):
    """Return {group_key: sums array} for one analysis time (one file)."""
    try:
        df = apply_filters(read_file(path, max_tdiff), filters)
        df = assign_layers(df, layers, p_units)
    except Exception as exc:  # keep going on broken files
        log.warning("Skipping %s: %s", path, exc)
        return {}
    out = {}
    groups = df.groupby(group_by, sort=False) if group_by else [((), df)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        out[key] = accumulate_group(g["lat"].values, g["lon"].values,
                                    g["fg_depar"].values, g["an_depar"].values, edges)
    return out


def run_experiment(files, edges, group_by, filters, max_tdiff, nproc,
                   layers, p_units):
    total = {}
    func = partial(process_file, edges=edges, group_by=group_by,
                   filters=filters, max_tdiff=max_tdiff,
                   layers=layers, p_units=p_units)
    if nproc > 1:
        with ProcessPoolExecutor(nproc) as ex:
            results = ex.map(func, files, chunksize=1)
            _merge(total, results, len(files))
    else:
        _merge(total, map(func, files), len(files))
    return total


def _merge(total, results, nfiles):
    for n, res in enumerate(results, 1):
        for key, acc in res.items():
            if key in total:
                total[key] += acc
            else:
                total[key] = acc.copy()
        if n % 20 == 0 or n == nfiles:
            log.info("  %d/%d files", n, nfiles)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def compute_stats(df):
    N = df["NOBS"].where(df["NOBS"] > 0)
    df["COV.HL.B"] = df["cOGG"] / N - df["sOG1"] * df["sOG2"] / N ** 2
    df["COV.DR.R"] = df["cOAG"] / N - df["sOA1"] * df["sOG2"] / N ** 2
    df["COV.DR.B"] = df["COV.HL.B"] - df["COV.DR.R"]
    df["sdOG1"] = np.sqrt((df["sqOG1"] / N - (df["sOG1"] / N) ** 2).clip(lower=0))
    df["sdOG2"] = np.sqrt((df["sqOG2"] / N - (df["sOG2"] / N) ** 2).clip(lower=0))
    df["sdOA1"] = np.sqrt((df["sqOA1"] / N - (df["sOA1"] / N) ** 2).clip(lower=0))
    df["COR.HL.B"] = df["COV.HL.B"] / (df["sdOG1"] * df["sdOG2"])
    df["COR.DR.R"] = df["COV.DR.R"] / (df["sdOA1"] * df["sdOG2"])
    df["COR.DR.B"] = df["COV.DR.B"] / (df["sdOG1"] * df["sdOG2"])
    return df.replace([np.inf, -np.inf], np.nan)


def group_label(group_by, key):
    if not group_by:
        return "all"
    parts = []
    for c, v in zip(group_by, key):
        if c == "layer":
            parts.append(str(v))
        elif c == "varno":
            parts.append(VARNO_NAMES.get(v, f"varno{v}"))
        else:
            parts.append(f"{c}{v}")
    return "_".join(parts)


def totals_to_frame(exp, total, edges, group_by, pooled):
    if pooled and len(total) > 1:
        # pool over all groups, but separately for each wind component
        iv = group_by.index("varno") if "varno" in group_by else None
        pooled_tot = {}
        for key, acc in total.items():
            pkey = tuple(key[iv] if k == iv else "ALL" for k in range(len(group_by)))
            pooled_tot[pkey] = pooled_tot.get(pkey, 0) + acc
        total = {**total, **pooled_tot}
    rows = []
    for key, acc in total.items():
        d = pd.DataFrame(acc.T, columns=SUMS)
        d.insert(0, "bin_hi", edges[1:])
        d.insert(0, "bin_lo", edges[:-1])
        d.insert(0, "dist", 0.5 * (edges[:-1] + edges[1:]))
        d.insert(0, "group", group_label(group_by, key))
        for c, v in zip(group_by, key):
            d.insert(1, c, v)
        d.insert(0, "experiment", exp)
        rows.append(d)
    if not rows:
        return pd.DataFrame()
    return compute_stats(pd.concat(rows, ignore_index=True))


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def plot_group(data, group, outfile, min_nobs, xmax=None):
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
        axBcor.plot(x, d["COR.DR.B"], "o-", color=c, label=f"{exp} DR")
        axBcor.plot(x, d["COR.HL.B"], "s--", color=c, mfc="none", label=f"{exp} HL")
        axBcov.plot(x, d["COV.DR.B"], "o-", color=c, label=f"{exp} DR")
        axBcov.plot(x, d["COV.HL.B"], "s--", color=c, mfc="none", label=f"{exp} HL")
        axN.plot(x, d["NOBS"], "o-", color=c, label=exp)

    axR.set_title("R correlation (Desroziers)")
    axBcor.set_title("B correlation (DR solid, HL dashed)")
    axBcov.set_title("B covariance (DR solid, HL dashed)")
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
    fig.suptitle(group)
    fig.tight_layout()
    fig.savefig(outfile, dpi=120)
    plt.close(fig)


def _layer_sort_key(group):
    """Sort figures from the lowest (highest pressure) layer upwards."""
    m = re.search(r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)hPa", str(group))
    return (re.sub(r"\d+(?:\.\d+)?-\d+(?:\.\d+)?hPa", "", str(group)),
            -float(m.group(1)) if m else 0.0)


def make_plots(stats, outdir, min_nobs, xmax):
    os.makedirs(outdir, exist_ok=True)
    groups = sorted(stats["group"].unique(), key=_layer_sort_key)
    for group in groups:
        d = stats[stats["group"] == group]
        title = f"AMV {group}"
        outfile = os.path.join(outdir, f"diag_amv_{group}.png")
        plot_group(d, title, outfile, min_nobs, xmax)
        log.info("Wrote %s", outfile)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def int_list(s):
    return [int(v) for v in s.split(",") if v.strip()] if s else []


def float_list(s):
    return [float(v) for v in s.split(",") if v.strip()] if s else []


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datadir", default="/ec/res4/scratch/sbz/thinning_sigmao/AMV")
    p.add_argument("--exp", action="append", metavar="LABEL=PREFIX",
                   help="experiment label and file prefix (repeatable); "
                        "default: the 4 resamv* experiments")
    p.add_argument("--start", default="20261015", help="first date YYYYMMDD")
    p.add_argument("--end", default="20261124", help="last date YYYYMMDD")
    p.add_argument("--bin-width", type=float, default=20.0, help="km")
    p.add_argument("--max-dist", type=float, default=400.0, help="km")
    p.add_argument("--group-by", default="varno,layer",
                   help=f"comma list from {GROUPABLE}; pairs are only formed "
                        "within a group and one figure is made per group. "
                        "varno is always added so u and v are never mixed.")
    p.add_argument("--layers", type=float_list, default=float_list(DEFAULT_LAYERS),
                   help="pressure layer edges in hPa, comma separated "
                        f"(default {DEFAULT_LAYERS})")
    p.add_argument("--pressure-units", choices=["auto", "Pa", "hPa"], default="auto",
                   help="units of vertco_reference_1 (auto: Pa if median > 2000)")
    p.add_argument("--pooled", action="store_true",
                   help="also output the sum over all groups as group 'ALL'")
    p.add_argument("--obstype", type=int_list, default=[])
    p.add_argument("--codetype", type=int_list, default=[])
    p.add_argument("--satid", type=int_list, default=[])
    p.add_argument("--sensor", type=int_list, default=[])
    p.add_argument("--varno", type=int_list, default=sorted(VARNO_NAMES),
                   help="varno values to use (default 3,4 = u,v)")
    p.add_argument("--max-tdiff", type=float, default=None,
                   help="keep only |tdiff| <= value (minutes)")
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

    if args.plot_only:
        frames = []
        for label in exps:
            f = os.path.join(args.outdir, f"stats_{label}.csv")
            if os.path.exists(f):
                frames.append(pd.read_csv(f))
            else:
                log.warning("Missing %s", f)
    else:
        group_by = [c.strip() for c in args.group_by.split(",") if c.strip()]
        bad = set(group_by) - set(GROUPABLE)
        if bad:
            raise SystemExit(f"Invalid --group-by columns: {sorted(bad)}")
        if "varno" not in group_by:
            group_by.insert(0, "varno")
        if len(args.layers) < 2:
            raise SystemExit("--layers needs at least two pressure edges")
        edges = np.arange(0.0, args.max_dist + 0.5 * args.bin_width, args.bin_width)
        filters = {c: getattr(args, c) for c in INT_COLUMNS}
        frames = []
        for label, prefix in exps.items():
            files = list_files(args.datadir, prefix, args.start, args.end)
            log.info("Experiment %s (%s): %d files", label, prefix, len(files))
            if not files:
                continue
            total = run_experiment(files, edges, group_by, filters,
                                   args.max_tdiff, args.nproc,
                                   args.layers, args.pressure_units)
            stats = totals_to_frame(label, total, edges, group_by, args.pooled)
            out = os.path.join(args.outdir, f"stats_{label}.csv")
            stats.to_csv(out, index=False, float_format="%.6g")
            log.info("Wrote %s", out)
            frames.append(stats)

    frames = [f for f in frames if not f.empty]
    if not frames:
        raise SystemExit("No statistics to plot.")
    make_plots(pd.concat(frames, ignore_index=True), args.outdir,
               args.min_nobs, args.xmax)


if __name__ == "__main__":
    main()
