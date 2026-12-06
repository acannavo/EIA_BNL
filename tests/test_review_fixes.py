"""Fixes from the external code review (power-law errors, z* errors, union area, NaN-safe
calibration, mass fallback, half maximum, AICc, comparable R^2)."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_power_law_error_is_block_bootstrap_and_grid_independent():
    from eiakit.analysis import fit_power_law
    rng = np.random.default_rng(1)
    out = {}
    for npts in (300, 3000, 30000):
        E = np.logspace(1, 3, npts)
        # smooth, strongly correlated deviation from a power law (like an interpolated grid)
        wig = 0.05 * np.sin(3 * np.log(E)) + 0.02 * rng.standard_normal(10).repeat(
            int(np.ceil(npts / 10)))[:npts]
        z = 2.0 * E ** 0.4 * np.exp(wig)
        out[npts] = fit_power_law(E, z, np.ones(npts, bool))
    for f in out.values():
        assert f["b"] == pytest.approx(0.4, abs=0.05)
        assert f["sig_b"] > 2 * f["sig_b_ols"]          # OLS too small (worse on finer grids)
        assert f["sig_n"] == pytest.approx(f["sig_b"] / f["b"] ** 2)
    # the OLS error shrinks with the grid size, the bootstrap one does not
    assert out[30000]["sig_b_ols"] < out[300]["sig_b_ols"] / 5
    assert out[30000]["sig_b"] > 20 * out[30000]["sig_b_ols"]
    assert out[30000]["sig_b"] == pytest.approx(out[300]["sig_b"], rel=0.5)


def test_block_bootstrap_matches_scatter_for_independent_points():
    from eiakit.analysis import block_bootstrap_slope
    rng = np.random.default_rng(3)
    x = np.linspace(0, 1, 600)
    y = 2 * x + rng.normal(0, 0.1, x.size)
    ols = np.sqrt(np.polyfit(x, y, 1, cov=True)[1][0, 0])
    assert block_bootstrap_slope(x, y, blocks=60, n_boot=800) == pytest.approx(ols, rel=0.35)


def test_union_area_does_not_bridge_separate_windows():
    from eiakit.cbs import _trapz_segments
    t = np.arange(11.0)
    y = np.ones(11)
    m = (t <= 1) | (t >= 9)
    assert _trapz_segments(y, t, m) == pytest.approx(2.0)
    assert _trapz_segments(y, t, np.ones(11, bool)) == pytest.approx(10.0)
    assert _trapz_segments(y, t, t == 5) == 0.0


def test_half_maximum_with_peak_at_the_first_crossing():
    from eiakit.physics import half_maximum_edges
    for y in ([0, 1, 0], [0, .2, 1, .2, 0]):
        x = np.arange(len(y), dtype=float)
        lo, hi = half_maximum_edges(x, np.array(y, float))
        assert np.isfinite(lo) and np.isfinite(hi)
        assert lo < np.argmax(y) < hi


def test_zstar_bootstrap_includes_the_u1_uncertainty():
    from eiakit.collapse import bootstrap_zstar, fit_through_origin
    rng = np.random.default_rng(0)
    z = np.arange(1, 9, dtype=float)
    u1 = 100.0
    u2 = u1 * z / 10 * (1 + rng.normal(0, 0.01, z.size))     # z* = 10, tiny slow scatter
    fast_tight = rng.normal(u1, 0.1, 6)
    fast_wide = rng.normal(u1, 15.0, 6)
    ols = fit_through_origin(z, u2 / fast_wide.mean())["se_zstar"]
    se_tight = bootstrap_zstar(z, u2, fast_tight)
    se_wide = bootstrap_zstar(z, u2, fast_wide)
    assert se_wide > 3 * se_tight            # the fast-point spread now enters
    assert se_wide > 3 * ols                 # which the residual-only error ignores


def test_weighted_joint_birge_inflation():
    from eiakit.collapse import weighted_joint
    ok = weighted_joint([10.0, 10.1, 9.9], [0.1, 0.1, 0.1])
    assert ok["se"] == pytest.approx(ok["se_stat"])          # consistent: no inflation
    bad = weighted_joint([6.0, 10.0, 14.0], [0.1, 0.1, 0.1])
    assert bad["chi2_red"] > 100
    assert bad["se"] == pytest.approx(bad["se_stat"] * np.sqrt(bad["chi2_red"]))
    assert bad["se"] > 1.0


def test_calibration_rejects_non_finite_or_non_positive_factors():
    from eiakit.calibration import _check_positive, _pretrigger_mean
    _check_positive("x", 1.0)
    for v in (0.0, -1.0, np.nan, np.inf, None):
        with pytest.raises(ValueError, match="must be finite"):
            _check_positive("x", v)
    t = np.linspace(-1, 1, 21)
    assert _pretrigger_mean([(t, np.where(t < 0, 2.0, 5.0))]) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="before t = 0"):
        _pretrigger_mean([(np.linspace(0, 1, 5), np.ones(5))])


def test_label_masses_fall_back_to_species_and_overlaps_accept_unknown_labels():
    import pandas as pd

    from eiakit.db import load_database
    from eiakit.legacy import resolve_overlaps
    db = load_database(ROOT / "db")
    m = db.label_masses()
    assert m[93] == pytest.approx(db.species["Nb"].mass_amu)       # not in gui_masses
    assert m[92] == pytest.approx(float(db.pipeline["peaks"]["gui_masses"]["92"]))
    rows = pd.DataFrame({"file": ["a", "a", "a"], "m": [93, 93, 77], "z": [1, 2, 3],
                         "TOF": [10.0, 7.07, 5.0], "U": [1.0, 1.0, 1.0]})
    resolve_overlaps(rows, {}, [93], 0.002)          # no KeyError for labels 93 / 77


def test_aicc_and_best_model():
    from eiakit.slow_energy import aicc, best_model, fit_models
    assert aicc(4, 1.0, 3) == np.inf                 # n - k - 1 = 0: undefined
    assert aicc(10, 1.0, 2) > 10 * np.log(0.1) + 4   # correction is positive
    z = np.arange(1, 8, dtype=float)
    E = 3 * (z + 1) ** 2.5
    fits = fit_models(z, E)
    assert all("AICc" in f for f in fits if f.get("status") == "ok")
    assert best_model(fits) == "poirier"


def test_collapse_energy_fits_r2_on_the_same_scale():
    from eiakit.collapse import energy_fits
    z = np.arange(1, 9, dtype=float)
    m, e = 1.5e-25, 1.602e-19
    E_keV = 0.2 * z ** 1.8
    u2 = np.sqrt(2 * E_keV * 1e3 * e / m) / 1e3
    f = energy_fits(z, u2, m, e)
    assert f["n_pow"] == pytest.approx(1.8, rel=1e-6)
    assert f["R2_pow"] == pytest.approx(1.0)          # in E space, like R2_lin / R2_quad
    assert f["R2_lin"] < f["R2_pow"]
    assert f["AICc_pow"] < f["AICc_lin"]
    for k in ("R2_pow_log", "AICc_quad"):
        assert k in f


def test_fit_file_id_tracks_the_store(tmp_path, monkeypatch):
    from eiakit import cbs_store
    from eiakit.db import load_database
    from eiakit.study import fit_file_id
    db = load_database(ROOT / "db")
    run = db.runs()[0]
    monkeypatch.setattr(cbs_store, "default_fits_root", lambda: tmp_path)
    monkeypatch.setattr(cbs_store, "legacy_fit_path", lambda run, data_root: None)
    assert fit_file_id(db, run, tmp_path) == "none"
    p = cbs_store.store_path(tmp_path, run)
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    a = fit_file_id(db, run, tmp_path)
    p.write_text('{"x": 1}')
    assert a.startswith("cbs_fit.json:") and fit_file_id(db, run, tmp_path) != a


def test_snr_free_regions_check_and_summary():
    """The start of the trace (0 .. first ion) with a pick-up offset is rejected, the
    pre-trigger kept; the noise is the spread of the accepted peak-free points; the
    summary compares with [exclude]."""
    import pandas as pd

    from eiakit.snr import check_regions, clipped_stats, pooled_std, summarize
    rng = np.random.default_rng(2)
    n = 6000
    y = rng.normal(0, 1e-3, n)
    code = np.repeat(np.array([1, 2, 3, 0, 3, 4], np.int8), n // 6)
    y[code == 2] += 0.03                        # light / electrons after the laser
    y[code == 1] += 2e-4                        # a slightly different baseline: not noise
    st, use = check_regions(y, code)
    assert st["pre"]["used"] and not st["early"]["used"]
    assert "offset" in st["early"]["why"]
    assert not use[code == 2].any() and use[code == 1].all()
    assert pooled_std(y, code, use) == pytest.approx(1e-3, rel=0.1)
    q = np.round(rng.normal(0, 1e-3, 5000) / 4e-4) * 4e-4      # coarse scope steps
    assert clipped_stats(q)[1] > 5e-4                          # the MAD would be ~0

    class R:
        key, target, mass_labels = "r", "Al", [27]

        class laser:
            energy_mJ = 3.3
    df = pd.DataFrame({"U": [1.0, 2.0, 1.0, 2.0], "m": [27] * 4, "z": [1, 1, 9, 9],
                       "snr_points": [50.0, 40.0, 1.0, 0.5],
                       "snr_smoothed": [80.0, 60.0, 3.0, 2.0],
                       "snr_local": [70.0, 50.0, 2.0, 1.0]})
    s = summarize(df, R, {"r": {"all": [1]}}, 3.0).set_index("z")
    assert s.loc[1, "excluded"] == "all" and "excluded but" in s.loc[1, "flag"]
    assert s.loc[9, "n_snr_ok"] == 0 and "kept but" in s.loc[9, "flag"]


def test_snr_per_cbs_component_uses_the_voltage_of_its_peak(monkeypatch):
    """Each component takes the S/N of the measured point at its maximum (the PEAK sample
    of the fit), at that point's voltage; exclusions are compared per component."""
    import pandas as pd

    from eiakit import calibration, cbs_store
    from eiakit.legacy import CBSComponent
    from eiakit.snr import snr_components

    class R:
        key, target, mass_labels = "r", "Nb", [92]
        cbs_names = {1: "fast", 2: "slow"}

        class laser:
            energy_mJ = 780.0
    comps = [CBSComponent(z=1, cbs=1, triplet={"PEAK": {"t": 40.0}},
                          window={"win_left": 35.0, "win_right": 45.0}),
             CBSComponent(z=1, cbs=2, triplet={"PEAK": {"t": 200.0}},
                          window={"win_left": 150.0, "win_right": 260.0})]

    class F:
        components = comps
    monkeypatch.setattr(cbs_store, "load_fit", lambda *a: F)
    rows = pd.DataFrame({"m": [92] * 4, "z": [1] * 4, "U": [10.0, 20.0, 200.0, 300.0],
                         "TOF": [200e-6, 180e-6, 40e-6, 38e-6]})
    monkeypatch.setattr(calibration, "prepare_rows", lambda *a: {"rows": rows})
    df = rows.assign(Yield=[-0.01, -0.02, -0.5, -0.1],
                     noise_points=[0.005, 0.005, 0.001, 0.001],
                     snr_points=[2.0, 4.0, 500.0, 100.0], snr_smoothed=1.0)
    c = snr_components(None, R, None, None, df, {"r": {"fast": [1]}}, 3.0).set_index(
        "component")
    assert c.loc["fast", "U"] == 200.0 and c.loc["fast", "snr_points"] == 500.0
    assert c.loc["fast", "excluded"] == "fast" and "excluded but" in c.loc["fast", "flag"]
    assert c.loc["slow", "U"] == 10.0 and c.loc["slow", "snr_points"] == 2.0
    assert "kept but" in c.loc["slow", "flag"]
    assert c.loc["slow", "win_points"] == 2 and c.loc["slow", "win_snr_ok"] == 1
