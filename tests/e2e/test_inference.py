"""
End-to-end test for the inference pipeline (deeprank_ab/main.py).

Runs the pipeline against example/test.pdb and checks the prediction CSV's
columns and exact regression value. Meant to run inside the Docker image
(see Dockerfile) where all heavy dependencies (ANARCI, ESM, torch, pdb2sql,
voronota, freesasa...) are installed.
"""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_PDB = REPO_ROOT / "example" / "test.pdb"


@pytest.mark.e2e
def test_inference_smoke(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "deeprank_ab.main", str(TEST_PDB)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    # pipeline ran to completion without error
    assert result.returncode == 0, result.stdout + result.stderr

    # workspace dir for the run was created (name encodes detected chain mapping)
    workdirs = list(tmp_path.glob("test-deeprank_ab_pred_*"))
    assert workdirs, (
        f"no workspace created.\nstdout={result.stdout}\nstderr={result.stderr}"
    )

    # final predictions CSV was written into that workspace
    csvs = list(workdirs[0].glob("*_predictions.csv"))
    assert csvs, f"no prediction CSV found in {workdirs[0]}"

    # CSV has the columns downstream consumers rely on
    df = pd.read_csv(csvs[0])
    for col in ("pdb_id", "predicted_dockq", "HL_contact_flag", "vdw_clash_flag"):
        assert col in df.columns
    # and at least one scored model
    assert len(df) >= 1

    row = df.iloc[0]
    # pdb_id matches the input stem (test.pdb -> "test")
    assert row["pdb_id"] == "test"
    # regression check: known-good prediction for this fixture is ~0.797;
    # allow some drift (nondeterministic dedup/ordering, lib version differences)
    assert row["predicted_dockq"] == pytest.approx(0.797, abs=0.05)
    # quality flags are one of the documented enum values
    assert row["HL_contact_flag"] in ("ok", "low_HL_contacts", "not_applicable")
    assert row["vdw_clash_flag"] in ("ok", "potential_clash")


@pytest.mark.e2e
def test_run_predictions_scores_a_list_of_models(tmp_path, monkeypatch):
    # as haddock3 calls it: several model files, an output directory
    from deeprank_ab.main import run_predictions

    second = tmp_path / "test2.pdb"
    second.write_text(TEST_PDB.read_text())
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    # the ESM-2 weights go to the current directory unless set (#46);
    # keep them where they are when set (e.g. /cache in the Docker image)
    for var, name in (
        ("WEIGHT_PATH", "esm2_t33_650M_UR50D.pt"),
        ("REG_WEIGHT_PATH", "esm2_t33_650M_UR50D-contact-regression.pt"),
    ):
        if var not in os.environ:
            monkeypatch.setenv(var, str(tmp_path / name))

    csv = run_predictions([TEST_PDB, second], num_cores=2, output_dir=tmp_path / "out")

    assert csv.parent == tmp_path / "out"
    df = pd.read_csv(csv)
    assert sorted(df["pdb_id"]) == ["test", "test2"]
    assert df["predicted_dockq"].tolist() == pytest.approx([0.797, 0.797], abs=0.05)
    # nothing is written to the current directory
    assert list(cwd.iterdir()) == []
