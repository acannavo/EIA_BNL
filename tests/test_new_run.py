"""A new dataset (raw files only, no legacy results) through the whole pipeline:
add-run, run (audit, peaks fit, calibration, cbs, report), cbs-seed, run, study."""
import json
import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("EIA_DATA_ROOT", "/nonexistent"))
SRC = ROOT / "20250611"
pytestmark = pytest.mark.skipif(not (SRC / "2_SEM").is_dir(), reason="needs 20250611 raw files")


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    run = data / "20251120"
    (run / "2_SEM").mkdir(parents=True)
    for p in (SRC / "2_SEM").glob("*.csv"):
        shutil.copy(p, run / "2_SEM")
    shutil.copytree(SRC / "1_FC_Start", run / "1_FC_Start")
    db = tmp_path / "db"
    shutil.copytree(Path(__file__).parents[1] / "db", db)
    for k, v in {"EIA_DB_ROOT": db, "EIA_DATA_ROOT": data, "EIA_PROCESSED_ROOT":
                 tmp_path / "processed", "EIA_STUDIES_ROOT": tmp_path / "studies",
                 "EIA_FITS_ROOT": tmp_path / "fits"}.items():
        monkeypatch.setenv(k, str(v))
    return tmp_path


def test_new_dataset_end_to_end(env, capsys):
    from eiakit.cli import main
    from eiakit.db import load_database
    assert main(["add-run", "20251120", "--target", "Nb", "--energy", "370",
                 "--like", "20250611"]) == 0
    run = load_database().run("20251120")
    assert run.is_new and run.cbs_names[1] == "fast"
    assert main(["run", "20251120"]) == 0
    out = capsys.readouterr().out
    assert "peaks: ok" in out and "calibration: ok" in out and "no CBS fit yet" in out
    assert "report: ok" in out
    p = env / "processed" / "20251120"
    assert len(list((p / "10_peaks" / "output").glob("p*.txt"))) == 2
    assert (p / "40_report" / "report.html").is_file()
    assert main(["cbs-seed", "20251120"]) == 0
    assert (env / "fits" / "20251120" / "cbs_fit.json").is_file()
    assert main(["run", "20251120"]) == 0
    out = capsys.readouterr().out
    assert "fit store" in out
    html = (p / "40_report" / "report.html").read_text(encoding="utf-8")
    assert "Peak velocity per charge state" in html     # CBS fitter components: fitted peak
    (env / "db" / "studies" / "NEW.toml").write_text(
        'name = "NEW"\nruns = ["20251120"]\nrows = ["Nb"]\ncolumn_energy_mJ = [370.0]\n'
        '[zbar]\ne_max_eV = { Nb = 3.1e4 }\nlower_from_z = 2\n', encoding="utf-8")
    assert main(["study", "NEW", "--html-only"]) == 0
    assert (env / "studies" / "NEW" / "powerlaw").is_dir()


def test_peak_fit_matches_untitled28_on_strong_lines(env):
    """The automatic window centring reproduces the hand-adjusted untitled28 fits."""
    import pandas as pd

    from eiakit.cli import main
    from eiakit.db import load_database
    from eiakit.legacy import read_output_folder
    from eiakit.peaks import fit_run
    main(["add-run", "20251120", "--target", "Nb", "--energy", "780", "--like", "20250611"])
    db = load_database()
    r = fit_run(db, db.run("20251120"), env / "data", env / "fit")
    assert r["voltages"] == 2
    f = pd.read_csv(env / "fit" / "fits.csv")
    leg = read_output_folder(SRC / "2_SEM" / "Output_detail")
    m = f[f.success].merge(leg, on=["U", "m", "z"], suffixes=("", "_leg"))
    strong = m[m.YieldAveFit_leg.abs() > 0.01]
    assert len(strong) >= 6
    assert (abs(strong.TOF / strong.TOF_leg - 1) < 1e-3).all()
    assert (abs(strong.Yield / strong.YieldAveFit_leg - 1) < 0.03).all()


def test_peak_picker_on_a_new_run_reproduces_the_pipeline(env):
    from eiakit.cli import main
    from eiakit.db import load_database
    from eiakit.peaks_edit import PeakSession
    main(["add-run", "20251120", "--target", "Nb", "--energy", "780", "--like", "20250611"])
    assert main(["run", "20251120", "--stage", "peaks"]) == 0
    db = load_database()
    s = PeakSession.load(db, db.run("20251120"), env / "data", 35.0,
                         processed=env / "processed")
    # every line is tried (> 20), the stage keeps those above the noise cut, the same
    # ones the session keeps
    kept = s.fits[s.fits.success & ~s.fits.excluded]
    assert len(s.fits) > 20 and s.k != 1.0 and len(kept) == len(s.legacy) >= 6
    m = kept.merge(s.legacy, on=["m", "z"], suffixes=("", "_ref"))
    assert len(m) == len(kept) and (abs(m.TOF / m.TOF_ref - 1) < 1e-12).all()


def test_line_choice_noise_cut_and_run_defaults(env, tmp_path):
    import numpy as np

    from eiakit.cli import main
    from eiakit.db import load_database
    from eiakit.peaks import fit_run, new_run_lines
    from eiakit.peaks_edit import PeakSession
    main(["add-run", "20251120", "--target", "Nb", "--energy", "780", "--like", "20250611"])
    db = load_database()
    run = db.run("20251120")
    assert max(z for _, lab, z in new_run_lines(db, run) if lab == 12) == 6   # C: Z = 6
    s = PeakSession.load(db, run, env / "data", 35.0)
    s.set_selection({92: 12, 12: 99})                  # capped at Z
    assert s.selection() == {92: 12, 12: 6}
    f = s.fits[s.fits.success]
    half = f.t0 * 0.02
    assert ((f.TOF - f.t0).abs() <= half * (1 + 1e-9)).all()   # never out of the window
    s.mu_bound = 20e-9
    s.refit()
    f = s.fits[s.fits.success]
    assert ((f.TOF - f.t0).abs() <= 20e-9 * (1 + 1e-6)).all()
    weak = s.fits.weak & s.fits.excluded
    assert weak.any() and not s.fits[s.fits.m == 12].snr.gt(3).any()   # no carbon here
    i = int(np.flatnonzero(weak)[0])
    s.exclude(i, False)                                # kept by hand
    assert not s.fits.excluded.iloc[i]
    fits = tmp_path / "fits"
    s.save_defaults(fits)
    s2 = PeakSession.load(db, run, env / "data", 30.0)
    assert not s2.restore(fits) and s2.selection() == {92: 12, 12: 6} and s2.mu_bound == 20e-9
    r = fit_run(db, run, env / "data", tmp_path / "out",
                defaults=json.loads((fits / run.key / "peaks" / "defaults.json").read_text()))
    assert r["lines_from"] == "Peaks-tab defaults" and r["lines_total"] == 2 * 18


def test_calibration_with_an_empty_voltage(env):
    """A voltage whose lines are all below the noise cut leaves a header-only peak file;
    the calibration must still run (was: HDF5 TypeError on object columns)."""
    from eiakit.cli import main
    main(["add-run", "20251120", "--target", "Nb", "--energy", "780", "--like", "20250611"])
    assert main(["run", "20251120", "--stage", "peaks"]) == 0
    out = env / "processed" / "20251120" / "10_peaks" / "output"
    files = sorted(out.glob("p*.txt"))
    files[0].write_text("m,z,TOF,Yield\n")
    assert main(["run", "20251120", "--stage", "calibration", "--force"]) == 0
    h5 = env / "processed" / "20251120" / "20_calibration" / "spectra.h5"
    assert h5.is_file() and not h5.with_name("spectra.h5.part").exists()


def test_cbs_points_carry_their_voltage_and_stale_warning(env):
    import numpy as np

    from eiakit.cbs_edit import CBSSession, point_voltages
    from eiakit.cli import main
    from eiakit.db import load_database
    from eiakit.peaks_edit import PeakSession
    main(["add-run", "20251120", "--target", "Nb", "--energy", "780", "--like", "20250611"])
    assert main(["run", "20251120"]) == 0
    db = load_database()
    run = db.run("20251120")
    s = CBSSession.load(db, run, env / "data", env / "processed")
    assert all(np.isfinite(u).all() for u in s.exp_U.values()) and not s.peaks_newer
    old = point_voltages(db, run, env / "data", s.exp)       # matching by TOF agrees
    assert all(np.array_equal(old[z], s.exp_U[z]) for z in s.exp_U)
    ps = PeakSession.load(db, run, env / "data", 35.0, processed=env / "processed")
    ps.set_center(0, ps.fits.t0.iloc[0] * 1.001)
    ps.save(env / "fits")                                     # after the calibration
    s2 = CBSSession.load(db, run, env / "data", env / "processed")
    assert s2.peaks_newer == [35.0]
    assert all(np.isfinite(u).all() for u in s2.exp_U.values())   # still from the h5
    # CSV export of the study's distributions: flight length and 'yield x z' stated
    import pandas as pd

    from eiakit.export import export_run
    from eiakit.store import load_calibration_h5
    ck = load_calibration_h5(env / "processed" / "20251120" / "20_calibration" / "spectra.h5")
    f1, f2, f3 = export_run(db, run, ck, env / "export")
    fc = pd.read_csv(f3, comment="#")
    assert "L_FC = " in f3.read_text(encoding="utf-8")
    L_FC = float(ck["L_FC"])
    assert np.allclose(fc["FC_A_per_cm2_1m (x L_FC^3)"], fc["FC_A_per_cm2 (at L_FC)"] * L_FC ** 3)
    assert np.allclose(fc.t_1m_us_per_m, fc.t_us_at_L_FC / L_FC)
    late = fc.t_us_at_L_FC >= 1.0                       # after the laser pickup (fc_peak_t_min)
    pk_fc = fc["FC_A_per_cm2_1m (x L_FC^3)"][late].max()
    pk_eia = fc["EIA_sum_over_z signal_1m (yield x z)"].max()
    assert abs(pk_fc / pk_eia - 1) < 0.05                # the 'peak' calibration
    txt = f1.read_text(encoding="utf-8")
    assert "L_EIA = " in txt and "yield x z" in txt and "scaled to a 1 m flight path" in txt
    pts = pd.read_csv(f2, comment="#")
    assert len(pts) and pts.U_V.notna().all() and (pts["per_ion_1m (yield)"] > 0).all()
    k = (92, 5)
    sel = pts[(pts.m_label == 92) & (pts.z == 5)]
    assert np.allclose(sel["signal_1m (yield x z)"] / 5, sel["per_ion_1m (yield)"])
    assert np.allclose(sorted(sel.t_us_at_L_EIA), np.sort(ck["corrected_exp_tof"][k]) * 1e6)
