"""
Signal-to-noise of the peaks a run's calibration uses, against the fluctuation of the
peak-free parts of the same spectrum.

For every voltage: the shot-averaged SEM trace (shots dropped in the Peaks tab left out).
Peak-free points = the trace minus +/- guard_frac x TOF around every line that can be
there (each species of [peaks.new_runs] up to its z_max, plus every (m, z) of the run's
peak rows), centred with the measured offset of the voltage (median TOF / predicted TOF of
its peak rows). They are split into regions:

  pre    t < -t_trigger_guard            (pre-trigger)
  early  t_trigger_guard .. first line   (after the laser: light / electrons may be seen)
  gaps   between the line windows
  tail   after the last line window

FIRST CHECK: gaps + tail are the reference (median m_ref, clipped std s_ref). pre and early
are accepted only if they look like the reference: clipped std <= region_max_ratio x
s_ref and |median - m_ref| <= region_max_ratio x s_ref (and >= min_points points). Rejected
regions are left out of the noise sample; the reasons are in <run>_regions.csv and the
figure snr_regions.png.

Noise of a peak (accepted free points; sigma-clipped standard deviation, robust to the
coarse digitisation of the scope, where the MAD can be 0):
  noise_points    point-to-point spread of the free points within +/- local_frac x TOF of
                  the peak (the whole voltage's free points if fewer than min_points)
  noise_smoothed  the same after a moving average over the peak width (the fit amplitude
                  averages over ~that many points: the statistically fair comparison)
  snr_points   = |A| / noise_points      MAIN CRITERION (weak: < min_snr)
  snr_smoothed = |A| / noise_smoothed
  snr_local    = the previous definition (peaks.local_noise, as fit_run of new runs)
  baseline_offset = (B of the peak - median of gaps + tail) / noise_points
Before pooling, each region's own median is removed (pooled_std): the regions sit at
slightly different baselines, which are not noise.

Nothing is refitted or changed: the rows are the ones the calibration reads
(calibration.prepare_rows); each keeps its TOF and Yield (= A); only sigma and B, which
the Output files do not store, come from a fit with the position and the height locked.

PER CBS COMPONENT (the check of the CBS exclusion list): for every component of the run's
CBS fit, the measured EIA point at its maximum (the PEAK sample the fit records; else the
point nearest the picked t_peak) gives the voltage where the maximum was measured; the S/N
of the component is the S/N of that charge state at that voltage (|A| / noise_points of
that spectrum's peak-free regions). Also: how many of the component's points (inside its
fit window) reach min_snr.

Outputs (studies/<study>/snr/, never in processed/ or fits/, which the pipeline reads):
  <run>_components.csv  one row per CBS component: z, component, peak time, voltage,
                        S/N there, points in the window reaching min_snr, [exclude]
  snr_components.csv    the same for every run, with the flag
  snr_components.png    S/N at the peak of every component, excluded ones marked
  <run>_fits.csv      one row per peak line and voltage
  <run>_regions.csv   per voltage: the free regions, their points / median / spread, used
  snr_summary.csv     per (run, mass label, z): voltages, how many reach min_snr, max /
                      median S/N, and whether the study [exclude] removes that z
  snr_summary.png     max snr_points per charge state and run, excluded z marked
  snr_regions.png     spread of each free region vs voltage, per run (the first check)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

GUARD_FRAC = 0.03          # half width of a line window (x TOF); the fit window is 0.02
LOCAL_FRAC = 0.15          # free points within +/- this x TOF make the local noise
MIN_POINTS = 50
T_TRIGGER_GUARD = 0.2e-6   # +/- around t = 0 never used
REGION_MAX_RATIO = 2.0


def clipped_stats(v, n_sig: float = 3.0, iters: int = 5) -> tuple[float, float, int]:
    """(median, standard deviation, points kept) after iterative n_sig clipping."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return float("nan"), float("nan"), int(v.size)
    for _ in range(iters):
        med, sd = float(np.median(v)), float(np.std(v))
        keep = np.abs(v - med) <= n_sig * sd if sd > 0 else np.ones(v.size, bool)
        if keep.all():
            break
        v = v[keep]
    return float(np.median(v)), float(np.std(v)), int(v.size)


def pooled_std(y, code, mask) -> float:
    """Clipped spread of the points of mask, each region's own median removed first (the
    regions sit at slightly different baselines; pooling them as they are would add the
    baseline steps to the noise)."""
    res = []
    for c in np.unique(code[mask]):
        v = y[mask & (code == c)]
        if v.size:
            res.append(v - np.median(v))
    return clipped_stats(np.concatenate(res))[1] if res else float("nan")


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


def possible_lines(db, rows: pd.DataFrame) -> list[tuple[float, int, int]]:
    """(m_amu, label, z) of every line that can be in a spectrum: [peaks.new_runs]
    labels / z_max (never above Z) and every (m, z) of the peak rows."""
    masses = db.label_masses()
    nr = db.pipeline["peaks"].get("new_runs", {})
    zmax = {int(k): int(v) for k, v in nr.get("z_max", {}).items()}
    Z = {lab: sp.Z for sp in db.species.values() for lab in sp.data_labels if sp.Z}
    for lab, z in rows.groupby("m").z.max().items():
        zmax[int(lab)] = max(zmax.get(int(lab), 0), int(z))
    out = []
    for lab, zm in zmax.items():
        top = min(zm, max(Z.get(lab, zm), int(rows[rows.m == lab].z.max())
                          if (rows.m == lab).any() else 0))
        out += [(masses.get(lab, float(lab)), lab, z) for z in range(1, top + 1)]
    return out


def free_regions(tof, U, rows_U, lines, run, prof, guard=GUARD_FRAC):
    """Region code of every sample (0 line window / trigger, 1 pre, 2 early, 3 gaps,
    4 tail) and the TOF offset factor k used to place the predicted lines."""
    from .peaks import predicted_tof
    L = run.eia.L_m
    ks = [r.TOF / predicted_tof(m, int(r.z), U, L, run.eia, prof)
          for r, m in rows_U if np.isfinite(r.TOF) and r.TOF > 0]
    k = float(np.median(ks)) if ks else 1.0
    t0s = [predicted_tof(m, z, U, L, run.eia, prof) * k for m, _, z in lines]
    t0s = np.array(t0s + [r.TOF for r, _ in rows_U], float)
    t0s = t0s[np.isfinite(t0s) & (t0s > 0)]
    inwin = np.zeros(tof.size, bool)
    for t0 in t0s:
        inwin |= (tof >= t0 * (1 - guard)) & (tof <= t0 * (1 + guard))
    first = t0s.min() * (1 - guard) if t0s.size else np.inf
    last = t0s.max() * (1 + guard) if t0s.size else -np.inf
    code = np.zeros(tof.size, np.int8)
    code[tof < -T_TRIGGER_GUARD] = 1
    code[(tof > T_TRIGGER_GUARD) & (tof < first)] = 2
    code[(tof >= first) & (tof <= last) & ~inwin] = 3
    code[tof > last] = 4
    return code, k


def check_regions(y, code) -> tuple[dict, np.ndarray]:
    """Stats of each region, the accept decision of pre / early, and the mask of the
    accepted free points."""
    names = {1: "pre", 2: "early", 3: "gaps", 4: "tail"}
    st = {}
    for c, n in names.items():
        med, sd, _ = clipped_stats(y[code == c])
        st[n] = {"n": int((code == c).sum()), "median": med, "std": sd}
    m_ref, s_ref, n_ref = clipped_stats(y[(code == 3) | (code == 4)])
    if n_ref < MIN_POINTS:                                   # no gaps / tail: all regions
        m_ref, s_ref, n_ref = clipped_stats(y[code > 0])
    st["ref"] = {"n": n_ref, "median": m_ref, "std": s_ref}
    use = (code == 3) | (code == 4)
    for c, n in ((1, "pre"), (2, "early")):
        r = st[n]
        if r["n"] < MIN_POINTS:
            r["used"], r["why"] = False, "absent" if r["n"] == 0 else "too few points"
        elif not np.isfinite(s_ref) or s_ref <= 0:
            r["used"], r["why"] = True, "ok (no reference)"
        elif r["std"] > REGION_MAX_RATIO * s_ref:
            r["used"], r["why"] = False, f"spread {r['std'] / s_ref:.1f}x the reference"
        elif abs(r["median"] - m_ref) > REGION_MAX_RATIO * s_ref:
            r["used"], r["why"] = False, (f"baseline offset {(r['median'] - m_ref) / s_ref:+.1f}"
                                          " x the reference spread")
        else:
            r["used"], r["why"] = True, "ok"
        if r["used"]:
            use |= code == c
    if use.sum() < MIN_POINTS:                       # nothing passes: every free point
        use = code > 0
    return st, use


def snr_run(db, run, data_root, fits_root=None, min_snr: float | None = None,
            log=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per peak line, one row per voltage with the free-region check)."""
    from .acquisition import read_trace, scan_folder
    from .calibration import prepare_rows
    from .peaks import average_repeats, fit_peak_locked, local_noise

    prep = prepare_rows(db, run, data_root)
    if "error" in prep:
        raise RuntimeError(prep["error"])
    rows = prep["rows"]
    settings = db.pipeline["peaks"]
    wf = float(settings.get("window_frac", 0.02))
    mu_b = float(db.pipeline.get("peak_selection", {}).get(
        "mu_bound_s", settings.get("mu_bound_s", 150e-9)))
    min_snr = float(db.pipeline.get("peak_selection", {}).get("min_snr", 3.0)) \
        if min_snr is None else float(min_snr)
    prof = db.profile(db.profile_for(run, "peaks"))
    masses = db.label_masses()
    lines = possible_lines(db, rows)
    fmt = run.acquisition.sem
    files: dict[float, dict[int, Path]] = {}
    for p, U, rep in scan_folder(run.folder(data_root) / fmt.folder, fmt).matched:
        if U is not None:
            files.setdefault(float(U), {})[rep] = p
    out, reg, missing = [], [], []
    for U, g in rows.groupby("U", sort=True):
        reps = files.get(float(U))
        if not reps:
            missing.append(float(U))
            continue
        drop = _dropped(fits_root, run, U)
        keep = [r for r in sorted(reps) if r not in drop] or sorted(reps)
        tof, y = average_repeats([read_trace(reps[r], fmt) for r in keep])
        rows_U = [(r, masses.get(int(r.m), float(r.m))) for r in g.itertuples()]
        code, k = free_regions(tof, float(U), rows_U, lines, run, prof)
        st, use = check_regions(y, code)
        m_all = st["ref"]["median"]
        s_all = pooled_std(y, code, use)
        rr = {"U": float(U), "k": k, "shots": len(keep), "free_points": int(use.sum()),
              "baseline_V": m_all, "sigma_V": s_all}
        for n in ("pre", "early", "gaps", "tail", "ref"):
            rr.update({f"{n}_n": st[n]["n"], f"{n}_median_V": st[n]["median"],
                       f"{n}_std_V": st[n]["std"]})
        for n in ("pre", "early"):
            rr.update({f"{n}_used": st[n]["used"], f"{n}_check": st[n]["why"]})
        reg.append(rr)
        dt = float(np.median(np.diff(tof)))
        for r, _ in rows_U:
            mu, A = float(r.TOF), float(r.Yield)
            rec = {"U": float(U), "m": int(r.m), "z": int(r.z), "TOF": mu, "Yield": A,
                   "source": r.file, "shots": len(keep),
                   "shots_dropped": len(reps) - len(keep)}
            if not (np.isfinite(mu) and np.isfinite(A) and mu > 0):
                out.append({**rec, "success": False, "weak": True})
                continue
            f = fit_peak_locked(tof, y, mu, 0.0, wf, min(mu_b, mu * wf),
                                int(settings.get("min_points", 4)), mu=mu, A=A)
            sig = float(f["sigma"]) if f["success"] else np.nan
            width = max(sig, mu * wf / 6) if np.isfinite(sig) else mu * wf / 6
            near = use & (np.abs(tof - mu) <= LOCAL_FRAC * mu)
            pool, where = (near, "local") if near.sum() >= MIN_POINTS else (use, "voltage")
            s_pts = pooled_std(y, code, pool)
            n_box = max(int(round(width / dt)), 1) if dt > 0 else 1
            ys = np.convolve(y, np.ones(n_box) / n_box, mode="same")
            # a smoothed point counts only if its whole box is peak-free
            pool_s = np.convolve(pool.astype(float), np.ones(n_box), mode="same") \
                >= n_box - 0.5
            s_sm = pooled_std(ys, code, pool_s if pool_s.sum() >= MIN_POINTS else pool)
            nz = local_noise(tof, y, mu, width)
            B = float(f.get("B", np.nan))
            rec.update({
                "sigma": sig, "B": B, "success": bool(f["success"]),
                "noise_points": s_pts, "noise_smoothed": s_sm, "noise_from": where,
                "snr_points": abs(A) / s_pts if s_pts > 0 else np.nan,
                "snr_smoothed": abs(A) / s_sm if s_sm > 0 else np.nan,
                "snr_local": abs(A) / nz if np.isfinite(nz) and nz > 0 else np.nan,
                "baseline_offset": (B - m_all) / s_pts if s_pts > 0 else np.nan})
            rec["weak"] = bool(not np.isfinite(rec["snr_points"])
                               or rec["snr_points"] < min_snr)
            out.append(rec)
    if missing and log:
        log(f"  {run.key}: no raw SEM shots for {len(missing)} of "
            f"{rows.U.nunique()} voltages ({', '.join(f'{u:g}' for u in missing[:6])}"
            f"{' ...' if len(missing) > 6 else ''} V) - skipped")
    cols = ["U", "m", "z", "TOF", "Yield", "source", "shots", "shots_dropped", "sigma", "B",
            "success", "noise_points", "noise_smoothed", "noise_from", "snr_points",
            "snr_smoothed", "snr_local", "baseline_offset", "weak"]
    df = pd.DataFrame(out, columns=cols)
    df.insert(0, "run", run.key)
    rg = pd.DataFrame(reg)
    rg.insert(0, "run", run.key)
    return df, rg


def snr_components(db, run, data_root, fits_root, df: pd.DataFrame, exclude: dict,
                   min_snr: float) -> pd.DataFrame:
    """S/N of every CBS component at the voltage where its maximum was measured."""
    from .calibration import prepare_rows
    from .cbs_store import load_fit
    fit = load_fit(db, run, data_root, fits_root)
    prep = prepare_rows(db, run, data_root)
    allrows = prep.get("rows") if "error" not in prep else None
    cols = ["run", "element", "energy_mJ", "z", "cbs", "component", "t_peak_us",
            "t_source", "U", "dt_us", "Yield", "noise_points", "snr_points",
            "snr_smoothed", "win_points", "win_snr_ok", "excluded", "flag"]
    if fit is None or df.empty:
        return pd.DataFrame(columns=cols)
    names = run.cbs_names
    ex = exclude.get(run.key, {})
    tgt = df[df.m.isin([int(m) for m in run.mass_labels]) & df.snr_points.notna()]
    out = []
    for c in sorted(fit.components, key=lambda c: (c.z, c.cbs)):
        comp = names.get(c.cbs, f"cbs{c.cbs}")
        t_pk = (c.triplet or {}).get("PEAK", {}).get("t", np.nan)
        src = "PEAK sample"
        if not np.isfinite(t_pk):
            t_pk, src = c.picks.get("t_peak", np.nan), "picked t_peak"
        rec = {"run": run.key, "element": run.target, "energy_mJ": run.laser.energy_mJ,
               "z": int(c.z), "cbs": int(c.cbs), "component": comp, "t_peak_us": t_pk,
               "t_source": src}
        tol = 5e-3 * abs(t_pk) if np.isfinite(t_pk) else 0.0
        # voltage of the measured point at the peak: from all the peak rows (also the
        # voltages without raw shots here)
        if np.isfinite(t_pk) and allrows is not None:
            a = allrows[(allrows.z == c.z) & allrows.m.isin([int(m) for m in run.mass_labels])]
            if len(a):
                j = (a.TOF * 1e6 - t_pk).abs().idxmin()
                if abs(a.TOF[j] * 1e6 - t_pk) <= tol:
                    rec.update(U=float(a.U[j]), dt_us=float(a.TOF[j] * 1e6 - t_pk))
        sub = tgt[tgt.z == c.z]
        if np.isfinite(rec.get("U", np.nan)) and len(sub):
            # the point of that voltage (the target label with the larger peak)
            hit = sub[np.isclose(sub.U, rec["U"]) & ((sub.TOF * 1e6 - t_pk).abs() <= tol)]
            if len(hit):
                r = hit.loc[hit.Yield.abs().idxmax()]
                rec.update(Yield=float(r.Yield), noise_points=float(r.noise_points),
                           snr_points=float(r.snr_points),
                           snr_smoothed=float(r.snr_smoothed))
        if len(sub):
            sub = sub.loc[sub.Yield.abs().groupby(sub.U).idxmax()]
            wl, wr = c.window.get("win_left", np.nan), c.window.get("win_right", np.nan)
            if np.isfinite(wl) and np.isfinite(wr):
                w = sub[(sub.TOF * 1e6 >= wl) & (sub.TOF * 1e6 <= wr)]
                rec.update(win_points=len(w), win_snr_ok=int((w.snr_points >= min_snr).sum()))
        excl = "all" if c.z in ex.get("all", []) else (comp if c.z in ex.get(comp, [])
                                                         else "")
        snr = rec.get("snr_points", np.nan)
        flag = ""
        if np.isfinite(snr):
            if excl and snr >= min_snr:
                flag = "excluded but its peak reaches min S/N"
            elif not excl and snr < min_snr:
                flag = "kept but its peak is below min S/N"
        elif not np.isfinite(rec.get("U", np.nan)):
            flag = "no measured point at the peak"
        else:
            flag = f"no raw SEM shots at U = {rec['U']:g} V"
        out.append({**rec, "excluded": excl, "flag": flag})
    return pd.DataFrame(out, columns=cols)


def summarize(df: pd.DataFrame, run, exclude: dict, min_snr: float) -> pd.DataFrame:
    """Per (mass label, z) of one run: snr_points over the voltages and [exclude]."""
    ex = exclude.get(run.key, {})
    tgt = set(run.mass_labels)
    df = df[df.snr_points.notna()] if len(df) else df
    rows = []
    for (m, z), g in df.groupby(["m", "z"]):
        s = g.snr_points
        comps = sorted(c for c, zs in ex.items() if z in zs)
        rows.append({"run": run.key, "element": run.target,
                     "energy_mJ": run.laser.energy_mJ, "m": int(m), "z": int(z),
                     "target": int(m) in tgt, "voltages": len(g),
                     "n_snr_ok": int((s >= min_snr).sum()),
                     "max_snr": float(s.max()), "median_snr": float(s.median()),
                     "max_snr_smoothed": float(g.snr_smoothed.max()),
                     "max_snr_local": float(g.snr_local.max()),
                     "excluded": ",".join(comps)})
    t = pd.DataFrame(rows)
    if t.empty:
        return t.assign(target=pd.Series(dtype=bool), flag=pd.Series(dtype=str))
    t["flag"] = ""
    t.loc[t.target & (t.excluded != "all") & (t.n_snr_ok == 0), "flag"] = \
        "kept but no voltage reaches min S/N"
    t.loc[t.target & (t.excluded == "all") & (t.n_snr_ok >= 2), "flag"] = \
        "excluded but >= 2 voltages reach min S/N"
    return t


def snr_study(db, study_name, data_root, studies_root, fits_root=None, runs=None,
              log=print) -> dict:
    """S/N files of every run of the study (one definition for all conditions)."""
    st = db.study(study_name)
    min_snr = float(db.pipeline.get("peak_selection", {}).get("min_snr", 3.0))
    out = Path(studies_root) / study_name / "snr"
    out.mkdir(parents=True, exist_ok=True)
    keys = runs or st.all_runs()
    summ, regs, comps, files = [], [], [], []
    for key in keys:
        run = db.run(key)
        try:
            df, rg = snr_run(db, run, data_root, fits_root, min_snr, log)
        except RuntimeError as exc:
            log(f"  {key}: {exc} - skipped")
            continue
        if df.empty:
            log(f"  {key}: no peak line with raw SEM shots - no file written")
            continue
        df.to_csv(out / f"{key}_fits.csv", index=False)
        rg.to_csv(out / f"{key}_regions.csv", index=False)
        files += [out / f"{key}_fits.csv", out / f"{key}_regions.csv"]
        regs.append(rg)
        _log_regions(log, key, run, rg)
        s = summarize(df, run, st.exclude, min_snr)
        summ.append(s)
        t = s[s.target]
        log(f"     peaks: {len(df)} lines, {int(df.weak.sum())} below S/N {min_snr:g}; "
            f"charge states with a voltage >= {min_snr:g}: "
            f"{sorted(t[t.n_snr_ok > 0].z.tolist())}")
        try:
            cp = snr_components(db, run, data_root, fits_root, df, st.exclude, min_snr)
        except Exception as exc:                     # noqa: BLE001 - report and go on
            log(f"     CBS components: not evaluated ({exc})")
            cp = pd.DataFrame()
        if cp.empty:
            log("     CBS components: no CBS fit found")
            continue
        cp.to_csv(out / f"{key}_components.csv", index=False)
        files.append(out / f"{key}_components.csv")
        comps.append(cp)
        for r in cp.itertuples():
            mark = f"  <- {r.flag}" if r.flag else ""
            excl = f" [excluded: {r.excluded}]" if r.excluded else ""
            sn = f"S/N {r.snr_points:7.1f}" if np.isfinite(r.snr_points) else "S/N     -  "
            log(f"     z = {r.z:2d} {r.component:<10s} peak {r.t_peak_us:8.2f} us at "
                f"U = {r.U:g} V: {sn}{excl}{mark}")
    if comps:
        ct = pd.concat(comps, ignore_index=True)
        ct.to_csv(out / "snr_components.csv", index=False)
        files += [out / "snr_components.csv",
                  _components_figure(ct, min_snr, out / "snr_components.png")]
    tab = pd.concat(summ, ignore_index=True) if summ else pd.DataFrame()
    tab.to_csv(out / "snr_summary.csv", index=False)
    files.append(out / "snr_summary.csv")
    if not tab.empty and tab.target.any():
        files.append(_figure(tab[tab.target], min_snr, out / "snr_summary.png"))
    if regs:
        files.append(_regions_figure(pd.concat(regs, ignore_index=True),
                                     out / "snr_regions.png"))
    (out / "README.txt").write_text(__doc__.strip() + f"\n\nmin_snr = {min_snr:g} "
                                    "([peak_selection] of pipeline.toml)\n", encoding="utf-8")
    return {"out": out, "files": files, "summary": tab}


def _log_regions(log, key, run, rg):
    log(f"  {key} ({run.target}, {run.laser.energy_mJ:g} mJ): {len(rg)} voltages, "
        f"noise {rg.sigma_V.median():.2e} V (median over voltages)")
    for n, label in (("pre", "pre-trigger"), ("early", "start (0 .. first ion)")):
        bad = rg[~rg[f"{n}_used"].astype(bool)]
        if bad.empty:
            log(f"     {label}: peak-free and used at every voltage")
            continue
        why = bad[f"{n}_check"].str.replace(r"[-+]?\d+(\.\d+)?", "#", regex=True) \
            .value_counts()
        log(f"     {label}: NOT used at {len(bad)}/{len(rg)} voltages ("
            + "; ".join(f"{w}: {c}" for w, c in why.items()) + ")"
            + f", e.g. U = {', '.join(f'{u:g}' for u in bad.U[:5])} V")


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


def _components_figure(ct: pd.DataFrame, min_snr: float, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = list(dict.fromkeys(ct.run))
    fig, axes = plt.subplots(len(runs), 1, figsize=(7, 1.9 * len(runs)), sharex=True,
                             squeeze=False)
    comps = list(dict.fromkeys(ct.component))
    for ax, key in zip(axes[:, 0], runs, strict=True):
        t = ct[ct.run == key]
        for i, comp in enumerate(comps):
            g = t[t.component == comp]
            x = g.z + (i - (len(comps) - 1) / 2) * 0.25
            ex = g.excluded != ""
            ax.plot(x[~ex], g.snr_points[~ex], "o", color=f"C{i}", ms=5, label=comp)
            ax.plot(x[ex], g.snr_points[ex], "x", color=f"C{i}", ms=6,
                    label=f"{comp} (excluded)")
        ax.axhline(min_snr, color="C3", lw=1, ls="--")
        ax.set_yscale("log")
        r = t.iloc[0]
        ax.set_title(f"{key}: {r.element}, {r.energy_mJ:g} mJ", fontsize=9, loc="left")
        ax.set_ylabel("S/N at peak")
        ax.legend(fontsize=6, ncol=4, loc="lower left")
    axes[-1, 0].set_xlabel("charge state z")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _regions_figure(rg: pd.DataFrame, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = list(dict.fromkeys(rg.run))
    fig, axes = plt.subplots(len(runs), 1, figsize=(7, 1.9 * len(runs)), squeeze=False)
    for ax, key in zip(axes[:, 0], runs, strict=True):
        t = rg[rg.run == key].sort_values("U")
        for n, c in (("gaps", "C0"), ("tail", "C2"), ("pre", "C1"), ("early", "C3")):
            v = t[f"{n}_std_V"]
            if n in ("pre", "early"):
                ok = t[f"{n}_used"].astype(bool)
                ax.plot(t.U[ok], v[ok], "o", ms=3, color=c, label=f"{n} (used)")
                ax.plot(t.U[~ok], v[~ok], "x", ms=5, color=c, label=f"{n} (rejected)")
            else:
                ax.plot(t.U, v, ".-", lw=1, color=c, label=n)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(key, fontsize=9, loc="left")
        ax.set_ylabel("spread [V]")
    axes[0, 0].legend(fontsize=6, ncol=3, loc="upper left")
    axes[-1, 0].set_xlabel("deflector voltage U [V]")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
