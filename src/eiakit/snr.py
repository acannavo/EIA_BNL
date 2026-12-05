"""
Signal-to-noise of the peaks a run's calibration uses, computed the way the peaks stage of
new runs does (peaks.fit_run): S/N = |A| / local_noise(tof, y, TOF, max(sigma, TOF wf/6)),
where y is the shot-averaged SEM trace of the voltage and A the Gaussian amplitude.

Nothing is refitted or changed: the rows are the ones the calibration reads
(calibration.prepare_rows: untitled28 Output/p<U>.txt, or processed/<run>/10_peaks/output
for new runs, with the voltages saved in the Peaks tab replacing theirs). Each row keeps its
TOF and Yield (= A); only sigma, not stored in the Output files, is found by a fit with the
position and the height locked (peaks.fit_peak_locked). Shots left out in the Peaks tab
(dropped_shots of fits/<run>/peaks/p<U>.json) are left out of the average too.

Outputs (studies/<study>/snr/, never in processed/ or fits/, which the pipeline reads):
  <run>_fits.csv      one row per peak line, the fits.csv columns of the peaks stage
  snr_summary.csv     per (run, mass label, z): voltages, how many reach min_snr, max /
                      median S/N, and whether the study [exclude] removes that z
  snr_summary.png     max S/N per charge state and run, excluded z marked
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _dropped(fits_root, run, U) -> set:
    from .peaks_edit import _ustr, peaks_dir
    if fits_root is None:
        return set()
    p = peaks_dir(fits_root, run) / f"p{_ustr(U)}.json"
    if not p.is_file():
        return set()
    try:
        return set(json.loads(p.read_text(encoding="utf-8")).get("dropped_shots", []))
    except (OSError, json.JSONDecodeError):
        return set()


def snr_run(db, run, data_root, fits_root=None, min_snr: float | None = None,
            log=None) -> pd.DataFrame:
    """One row per peak line the calibration uses, with sigma, B, noise, snr, weak."""
    from .acquisition import read_trace, scan_folder
    from .calibration import prepare_rows
    from .peaks import average_repeats, fit_peak_locked, local_noise

    prep = prepare_rows(db, run, data_root)
    if "error" in prep:
        raise RuntimeError(f"{run.key}: {prep['error']}")
    rows = prep["rows"]
    settings = db.pipeline["peaks"]
    wf = float(settings.get("window_frac", 0.02))
    mu_b = float(db.pipeline.get("peak_selection", {}).get(
        "mu_bound_s", settings.get("mu_bound_s", 150e-9)))
    min_snr = float(db.pipeline.get("peak_selection", {}).get("min_snr", 3.0)) \
        if min_snr is None else float(min_snr)
    fmt = run.acquisition.sem
    files: dict[float, dict[int, Path]] = {}
    for p, U, rep in scan_folder(run.folder(data_root) / fmt.folder, fmt).matched:
        if U is not None:
            files.setdefault(float(U), {})[rep] = p
    out, missing = [], []
    for U, g in rows.groupby("U", sort=True):
        reps = files.get(float(U))
        if not reps:
            missing.append(float(U))
            continue
        drop = _dropped(fits_root, run, U)
        keep = [r for r in sorted(reps) if r not in drop] or sorted(reps)
        tof, y = average_repeats([read_trace(reps[r], fmt) for r in keep])
        for r in g.itertuples():
            mu, A = float(r.TOF), float(r.Yield)
            rec = {"U": float(U), "m": int(r.m), "z": int(r.z), "TOF": mu, "Yield": A,
                   "source": r.file, "shots": len(keep), "shots_dropped": len(reps) - len(keep)}
            if not (np.isfinite(mu) and np.isfinite(A) and mu > 0):
                out.append({**rec, "success": False})
                continue
            f = fit_peak_locked(tof, y, mu, 0.0, wf, min(mu_b, mu * wf),
                                int(settings.get("min_points", 4)), mu=mu, A=A)
            sig = float(f["sigma"]) if f["success"] else np.nan
            width = max(sig, mu * wf / 6) if np.isfinite(sig) else mu * wf / 6
            nz = local_noise(tof, y, mu, width)
            snr = abs(A) / nz if np.isfinite(nz) and nz > 0 else np.nan
            out.append({**rec, "sigma": sig, "B": f.get("B", np.nan),
                        "success": bool(f["success"]), "noise": nz, "snr": snr,
                        "weak": bool(np.isfinite(snr) and snr < min_snr)})
    if missing and log:
        log(f"  {run.key}: no raw SEM shots for {len(missing)} of "
            f"{rows.U.nunique()} voltages ({', '.join(f'{u:g}' for u in missing[:6])}"
            f"{' ...' if len(missing) > 6 else ''} V) - skipped")
    cols = ["U", "m", "z", "TOF", "Yield", "source", "shots", "shots_dropped", "sigma", "B",
            "success", "noise", "snr", "weak"]
    df = pd.DataFrame(out, columns=cols)
    df.insert(0, "run", run.key)
    return df


def summarize(df: pd.DataFrame, run, exclude: dict, min_snr: float) -> pd.DataFrame:
    """Per (mass label, z) of one run: S/N over the voltages and the [exclude] status."""
    ex = exclude.get(run.key, {})
    tgt = set(run.mass_labels)
    rows = []
    df = df[df.snr.notna() | df.success.fillna(False).astype(bool)] if len(df) else df
    for (m, z), g in df.groupby(["m", "z"]):
        s = g.snr.dropna()
        comps = sorted(c for c, zs in ex.items() if z in zs)
        rows.append({"run": run.key, "element": run.target,
                     "energy_mJ": run.laser.energy_mJ, "m": int(m), "z": int(z),
                     "target": int(m) in tgt, "voltages": len(g),
                     "n_snr_ok": int((s >= min_snr).sum()),
                     "max_snr": float(s.max()) if len(s) else np.nan,
                     "median_snr": float(s.median()) if len(s) else np.nan,
                     "excluded": ",".join(comps)})
    t = pd.DataFrame(rows)
    if t.empty:
        return t.assign(target=pd.Series(dtype=bool), flag=pd.Series(dtype=str))
    tg = t.target & (t.excluded != "all")
    t["flag"] = ""
    t.loc[tg & (t.n_snr_ok == 0), "flag"] = "kept but no voltage reaches min S/N"
    t.loc[t.target & (t.excluded == "all") & (t.n_snr_ok >= 2), "flag"] = \
        "excluded but >= 2 voltages reach min S/N"
    return t


def snr_study(db, study_name, data_root, studies_root, fits_root=None, runs=None,
              skip_new: bool = True, log=print) -> dict:
    """S/N files of the study runs (default: the runs whose peaks were not made by the
    peaks stage; those already have snr in processed/<run>/10_peaks/fits.csv)."""
    st = db.study(study_name)
    min_snr = float(db.pipeline.get("peak_selection", {}).get("min_snr", 3.0))
    out = Path(studies_root) / study_name / "snr"
    out.mkdir(parents=True, exist_ok=True)
    keys = runs or [k for k in st.all_runs() if not (skip_new and db.run(k).is_new)]
    summ, files = [], []
    for key in keys:
        run = db.run(key)
        df = snr_run(db, run, data_root, fits_root, min_snr, log)
        if df.empty:
            log(f"  {key}: no peak line with raw SEM shots - no file written")
            continue
        p = out / f"{key}_fits.csv"
        df.to_csv(p, index=False)
        files.append(p)
        s = summarize(df, run, st.exclude, min_snr)
        summ.append(s)
        t = s[s.target]
        log(f"  {key} ({run.target}, {run.laser.energy_mJ:g} mJ): {len(df)} lines, "
            f"{int(df.weak.sum())} below S/N {min_snr:g}; charge states with a voltage "
            f">= {min_snr:g}: {sorted(t[t.n_snr_ok > 0].z.tolist())}")
        for r in t[t.flag != ""].itertuples():
            log(f"     z = {r.z}: {r.flag} (max S/N {r.max_snr:.1f}, "
                f"{r.n_snr_ok}/{r.voltages} voltages)")
    tab = pd.concat(summ, ignore_index=True) if summ else pd.DataFrame()
    tab.to_csv(out / "snr_summary.csv", index=False)
    files.append(out / "snr_summary.csv")
    if not tab.empty and tab.target.any():
        files.append(_figure(tab[tab.target], min_snr, out / "snr_summary.png"))
    (out / "README.txt").write_text(__doc__.strip() + f"\n\nmin_snr = {min_snr:g} "
                                    "([peak_selection] of pipeline.toml)\n", encoding="utf-8")
    return {"out": out, "files": files, "summary": tab}


def _figure(tab: pd.DataFrame, min_snr: float, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = list(dict.fromkeys(tab.run))
    fig, axes = plt.subplots(len(runs), 1, figsize=(7, 1.9 * len(runs)), sharex=True,
                             squeeze=False)
    for ax, key in zip(axes[:, 0], runs, strict=True):
        t = tab[tab.run == key].sort_values("z")
        ex = t.excluded == "all"
        ax.bar(t.z[~ex], t.max_snr[~ex], color="C0", label="kept")
        ax.bar(t.z[ex], t.max_snr[ex], color="0.7", hatch="//", label="excluded (all)")
        ax.axhline(min_snr, color="C3", lw=1, ls="--", label=f"S/N = {min_snr:g}")
        ax.set_yscale("log")
        r = t.iloc[0]
        ax.set_title(f"{key}: {r.element}, {r.energy_mJ:g} mJ", fontsize=9, loc="left")
        ax.set_ylabel("max S/N")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    axes[-1, 0].set_xlabel("charge state z")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
