"""Experiment core: maps on a shared grid, group means, the corrected permutation test, region tests, tables.
Uses the synthetic experiment made by /tmp scripts (6 copies of ret4; 'light' has fewer dorsal cells)."""
import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = "/home/user/testdata/exp/experiment.json"
pytestmark = pytest.mark.skipif(not os.path.exists(EXP), reason="synthetic experiment not present")


def test_experiment_maps_and_tests():
    from rcmap.core import experiment as EX
    e = EX.Experiment.load(EXP)
    res = EX.analyse(e, "Opn4_chick_concentrated", grid=80)
    assert len(res.maps) == 6 and not res.skipped          # the renamed count in ret4 is matched
    dark, _ = res.mean("dark")
    light, _ = res.mean("light")
    X, Y = np.meshgrid(res.xs, res.xs, indexing="ij")
    dors = (Y > 0.5) & np.isfinite(dark) & np.isfinite(light)
    assert np.nanmean(light[dors]) < 0.75 * np.nanmean(dark[dors])     # fewer dorsal cells in 'light'
    t = EX.group_test(res, "light", "dark", n_perm=1000)
    assert t["n_perm"] == 20 and t["exact"] and abs(t["p_min"] - 0.1) < 1e-9
    rows = EX.summary_rows(e, "Opn4_chick_concentrated")
    tests = {x["column"]: x for x in EX.scalar_tests(rows)}
    assert tests["dorsal_density_per_mm2"]["p (t)"] < 0.01
    assert tests["ventral_density_per_mm2"]["p (t)"] > 0.05


def test_experiment_file_roundtrip(tmp_path):
    from rcmap.core import experiment as EX
    e = EX.Experiment(str(tmp_path / "e.json"))
    d = tmp_path / "a" / "r_retina"
    d.mkdir(parents=True)
    (d / "retina.json").write_text("{}")
    assert e.add(str(d), "g1") and not e.add(str(d), "g1")
    e.save()
    e2 = EX.Experiment.load(str(tmp_path / "e.json"))
    assert e2.retinas[0]["folder"] == os.path.join("a", "r_retina") and e2.abs_folder(e2.retinas[0]) == str(d)
    assert EX.find_retina_folders(str(tmp_path)) == [str(d)]
    assert EX.match_count("TH+ c-Fos-", ["th+ c-fos-", "TH"]) == "th+ c-fos-"


def test_flip_nt_row():
    from rcmap.core import experiment as EX
    row = {"nasal_cells": 3, "temporal_cells": 5, "nasal_density_per_mm2": 1.0, "temporal_density_per_mm2": 2.0}
    EX.flip_nt(row)
    assert row["nasal_cells"] == 5 and row["temporal_cells"] == 3
    assert row["nasal_density_per_mm2"] == 2.0 and row["nasal_temporal_flipped"] == "yes"
