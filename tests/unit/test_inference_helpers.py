"""Unit tests for pure/near-pure helpers in deeprank_ab/main.py."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from Bio.PDB import PDBParser
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.Structure import Structure

from deeprank_ab.main import (
    EXPECTED_CHECKSUMS,
    anarci_domains,
    _free_chain_id,
    _norm_chain,
    _read_fasta_sequences,
    available_cores,
    ca_coords,
    clamp_cores,
    convert_modified_residues,
    correct_json,
    detect_chains_anarci,
    fetch_weights,
    flag_low_contacts,
    get_chain_sequence,
    hdf5_to_csv,
    main,
    parse_output,
    remove_non_amino_acids,
    run_predictions,
    split_hl_chain,
    split_input_pdb,
    three_to_one,
)


# ---------------------------------------------------------------------------
# _norm_chain
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw", ["-", "none", "None", "null", "NULL", "na", "", "  ", None]
)
def test_norm_chain_missing_values(raw):
    assert _norm_chain(raw) is None


@pytest.mark.parametrize("raw,expected", [("H", "H"), (" H ", "H"), ("L", "L")])
def test_norm_chain_passthrough(raw, expected):
    assert _norm_chain(raw) == expected


# ---------------------------------------------------------------------------
# _free_chain_id
# ---------------------------------------------------------------------------


def test_free_chain_id_skips_occupied_and_b():
    occupied = {"A", "B", "C"}
    assert _free_chain_id(occupied) == "D"


def test_free_chain_id_never_returns_b():
    occupied = set()
    assert _free_chain_id(occupied) == "A"
    occupied.add("A")
    assert _free_chain_id(occupied) == "C"


def test_free_chain_id_raises_when_exhausted():
    occupied = set("ACDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
    with pytest.raises(RuntimeError):
        _free_chain_id(occupied)


# ---------------------------------------------------------------------------
# clamp_cores
# ---------------------------------------------------------------------------


def test_clamp_cores_respects_available_cores(monkeypatch):
    monkeypatch.setattr("deeprank_ab.main.available_cores", lambda: 4)
    assert clamp_cores(requested=100, task_count=100) == 4


def test_clamp_cores_respects_task_count(monkeypatch):
    monkeypatch.setattr("deeprank_ab.main.available_cores", lambda: 100)
    assert clamp_cores(requested=100, task_count=3) == 3


def test_clamp_cores_never_below_one(monkeypatch):
    monkeypatch.setattr("deeprank_ab.main.available_cores", lambda: 8)
    assert clamp_cores(requested=0, task_count=0) == 1


def test_num_cores_below_one_is_rejected(monkeypatch):
    monkeypatch.setattr(
        "sys.argv", ["deeprank-ab-predict", "model.pdb", "--num_cores", "0"]
    )
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize("files", [["m1.pdb"], ["m1.pdb", "m2.pdb"]])
def test_command_line_scores_all_input_files(monkeypatch, files):
    calls = []
    monkeypatch.setattr(
        "deeprank_ab.main.run_predictions",
        lambda files, **kw: calls.append((files, kw)),
    )
    monkeypatch.setattr(
        "sys.argv", ["deeprank-ab-predict", *files, "--heavy_chain_id", "H"]
    )
    main()
    assert calls[0][0] == files
    assert calls[0][1]["heavy_chain_id"] == "H"


def test_run_predictions_rejects_input_files_with_the_same_name():
    with pytest.raises(ValueError, match="unique names"):
        run_predictions(["a/model.pdb", "b/model.pdb"])


def test_run_predictions_rejects_an_empty_list():
    with pytest.raises(ValueError, match="No input"):
        run_predictions([])


def test_run_predictions_rejects_a_non_empty_output_dir(tmp_path):
    (tmp_path / "earlier_run.csv").write_text("")
    with pytest.raises(ValueError, match="not empty"):
        run_predictions(["model.pdb"], output_dir=tmp_path)


def test_fetch_weights_defaults_to_the_torch_hub_cache(tmp_path, monkeypatch):
    # without WEIGHT_PATH/REG_WEIGHT_PATH (pip install), not the current directory (#46)
    for var in ("WEIGHT_PATH", "REG_WEIGHT_PATH"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("torch.hub.get_dir", lambda: str(tmp_path))
    downloaded = []
    monkeypatch.setattr(
        "deeprank_ab.main.download_weights", lambda url, dest: downloaded.append(dest)
    )
    checksums = iter(EXPECTED_CHECKSUMS)
    monkeypatch.setattr(
        "deeprank_ab.main.calculate_checksum", lambda path: next(checksums)
    )

    assert fetch_weights() == str(tmp_path / "checkpoints" / "esm2_t33_650M_UR50D.pt")
    assert [Path(d).parent for d in downloaded] == [tmp_path / "checkpoints"] * 2


def test_available_cores_uses_cores_given_to_the_job(monkeypatch):
    # e.g. taskset -c 0,1 on a 96-core node
    monkeypatch.setattr(
        "deeprank_ab.main.os.sched_getaffinity", lambda pid: {0, 1}, raising=False
    )
    monkeypatch.setattr("deeprank_ab.main.os.cpu_count", lambda: 96)
    assert available_cores() == 2


# ---------------------------------------------------------------------------
# three_to_one / get_chain_sequence
# ---------------------------------------------------------------------------


def test_three_to_one_known_residues():
    mapping = three_to_one()
    assert mapping["ALA"] == "A"
    assert mapping["GLY"] == "G"
    assert mapping["TRP"] == "W"


def _build_structure(chain_id, resnames):
    structure = Structure("s")
    model = Model(0)
    structure.add(model)
    chain = Chain(chain_id)
    model.add(chain)
    for i, resname in enumerate(resnames, start=1):
        residue = Residue((" ", i, " "), resname, "")
        chain.add(residue)
    return structure


def test_get_chain_sequence_maps_known_residues():
    structure = _build_structure("H", ["ALA", "GLY", "TRP"])
    assert get_chain_sequence(structure, "H") == "AGW"


def test_get_chain_sequence_unknown_residue_is_x():
    structure = _build_structure("H", ["ALA", "XYZ"])
    assert get_chain_sequence(structure, "H") == "AX"


def test_get_chain_sequence_missing_chain_returns_empty():
    structure = _build_structure("H", ["ALA"])
    assert get_chain_sequence(structure, "L") == ""


def test_get_chain_sequence_none_chain_id_returns_empty():
    structure = _build_structure("H", ["ALA"])
    assert get_chain_sequence(structure, None) == ""


# ---------------------------------------------------------------------------
# remove_non_amino_acids
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "remark, names",
    [
        (  # HADDOCK
            "REMARK     MODEL {n} FROM cluster_{n}_model_1.pdb",
            ["cluster_1_model_1", "cluster_2_model_1"],
        ),
        (  # CAPRI
            "REMARK  4      MODEL     {n} FROM T1/cluster_{n}_model_1.pdb",
            ["cluster_1_model_1", "cluster_2_model_1"],
        ),
        ("", ["ensemble_model_1", "ensemble_model_2"]),  # no REMARK: file stem
    ],
)
def test_split_input_pdb_names_models_from_remarks(tmp_path, remark, names):
    lines = []
    for n in (1, 2):
        lines += [
            remark.format(n=n),
            f"MODEL {n:8d}",
            "ATOM      1  CA  ALA A   1",
            "ENDMDL",
        ]
    pdb_file = tmp_path / "ensemble.pdb"
    pdb_file.write_text("\n".join(lines) + "\n")
    models = split_input_pdb(pdb_file, tmp_path / "models")
    assert [m.stem for m in models] == names


def test_convert_modified_residues_to_their_parent(tmp_path):
    atoms = {
        "MSE": ("N", "CA", "C", "O", "CB", "CG", "SE", "CE"),
        "HYP": ("N", "CA", "C", "O", "CB", "CG", "CD", "OD1"),
        "SEP": ("N", "CA", "C", "O", "CB", "OG", "P"),
    }
    lines = ["REMARK     MODEL 1 FROM m1.pdb\n"]
    for resid, (resname, names) in enumerate(atoms.items(), start=1):
        for name in names:
            element = "SE" if name == "SE" else name[0]
            lines.append(
                f"HETATM{len(lines):5d} {name:<4} {resname} A{resid:4d}    "
                f"{0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00          {element:>2}\n"
            )
    pdb_file = tmp_path / "m1.pdb"
    pdb_file.write_text("".join(lines))

    convert_modified_residues(pdb_file)

    text = pdb_file.read_text()
    assert text.startswith("REMARK     MODEL 1 FROM m1.pdb")
    residues = list(PDBParser(QUIET=True).get_structure("m", pdb_file).get_residues())
    assert [(r.id[0], r.get_resname()) for r in residues] == [
        (" ", "MET"),
        (" ", "PRO"),
        ("H_SEP", "SEP"),
    ]
    assert "SD" in residues[0] and "SE" not in residues[0]
    assert "OD1" not in residues[1]


def test_remove_non_amino_acids_keeps_amino_acids_and_remarks(tmp_path):
    pdb = tmp_path / "model.pdb"
    atom = "{:6s}{:5d}  CA  {} A{:4d}       0.000   0.000   0.000  1.00  0.00           C\n"
    pdb.write_text(
        "REMARK  4      MODEL     1 FROM run/model_1.pdb\n"
        + atom.format("ATOM", 1, "ALA", 1)
        + atom.format("HETATM", 2, "MSE", 2)  # modified amino acid: kept
        + atom.format("HETATM", 3, "HOH", 3)
        + atom.format("HETATM", 4, " ZN", 4)
    )
    remove_non_amino_acids(pdb)
    lines = pdb.read_text().splitlines()
    assert lines[0].startswith("REMARK  4      MODEL     1")
    assert [l[17:20] for l in lines if l.startswith(("ATOM", "HETATM"))] == [
        "ALA",
        "MSE",
    ]


# ---------------------------------------------------------------------------
# _read_fasta_sequences
# ---------------------------------------------------------------------------


def test_read_fasta_sequences_parses_multi_record(tmp_path):
    fasta = tmp_path / "test.fasta"
    fasta.write_text(">model.A\nAAAG\nGG\n>model.B\nCCCC\n")
    seqs = _read_fasta_sequences(fasta)
    assert seqs == {"model.A": "AAAGGG", "model.B": "CCCC"}


def test_read_fasta_sequences_empty_file(tmp_path):
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("")
    assert _read_fasta_sequences(fasta) == {}


# ---------------------------------------------------------------------------
# correct_json
# ---------------------------------------------------------------------------


def test_correct_json_strips_pdb_suffix(tmp_path):
    annotations_dir = tmp_path / "annotations"
    annotations_dir.mkdir()
    region_json = annotations_dir / "annotations_cdrs.json"
    region_json.write_text(
        json.dumps({"model_001.pdb": {"cdr": [1, 2]}, "model_002.pdb": {}})
    )

    result_path = correct_json(tmp_path)

    assert result_path == region_json
    data = json.loads(region_json.read_text())
    assert set(data.keys()) == {"model_001", "model_002"}


def test_correct_json_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        correct_json(tmp_path)


# ---------------------------------------------------------------------------
# hdf5_to_csv
# ---------------------------------------------------------------------------


def test_hdf5_to_csv_converts_predictions(tmp_path):
    hdf5_path = tmp_path / "predictions.hdf5"
    with h5py.File(hdf5_path, "w") as f:
        grp = f.create_group("epoch_0000/pred")
        grp.create_dataset("mol", data=[b"model_001", b"model_002"])
        grp.create_dataset("outputs", data=[0.5, 0.8])

    out_csv = hdf5_to_csv(str(hdf5_path))

    assert out_csv == str(hdf5_path.with_suffix(".csv"))
    df = pd.read_csv(out_csv)
    assert list(df["mol"]) == ["model_001", "model_002"]
    assert list(df["dockq"]) == pytest.approx([0.5, 0.8])


# ---------------------------------------------------------------------------
# parse_output
# ---------------------------------------------------------------------------


def test_parse_output_reports_model_without_prediction_as_na(tmp_path):
    for name in ("model_ok", "model_apart"):
        (tmp_path / f"{name}.pdb").touch()
    csv_path = tmp_path / "pred.csv"
    csv_path.write_text("mol,dockq\nmodel_ok,0.8\n")
    parse_output(
        str(csv_path),
        tmp_path,
        vdw_clash_results={"model_ok": False},
        model_ids=["model_apart", "model_ok"],
    )
    assert csv_path.read_text().splitlines()[1:] == [
        "model_ok,0.8,not_applicable,ok",
        "model_apart,NA,not_applicable,not_checked",
    ]


def test_parse_output_checks_hl_contacts_on_the_model_itself(tmp_path):
    # model_1-2.pdb and model_10.pdb also match a "model_1*" prefix (#47);
    # "model_1-2" sorts before "model_1", so a prefix match picks it first
    close = [("CA", "H", i, 0.0, 0.0, 0.0) for i in range(1, 20)]
    close += [("CA", "L", i, 0.5, 0.0, 0.0) for i in range(1, 20)]
    apart = [("CA", "H", i, 0.0, 0.0, 0.0) for i in range(1, 20)]
    apart += [("CA", "L", i, 0.0, 100.0, 0.0) for i in range(1, 20)]
    _write_pdb(tmp_path / "model_1.pdb", close)
    _write_pdb(tmp_path / "model_1-2.pdb", apart)
    _write_pdb(tmp_path / "model_10.pdb", apart)
    csv_path = tmp_path / "pred.csv"
    csv_path.write_text("mol,dockq\nmodel_1,0.8\nmodel_1-2,0.3\nmodel_10,0.2\n")
    parse_output(str(csv_path), tmp_path, heavy_chain_id="H", light_chain_id="L")
    flags = pd.read_csv(csv_path).set_index("pdb_id")["HL_contact_flag"]
    assert flags.to_dict() == {
        "model_1": "ok",
        "model_1-2": "low_HL_contacts",
        "model_10": "low_HL_contacts",
    }


# ---------------------------------------------------------------------------
# ca_coords
# ---------------------------------------------------------------------------

_PDB_LINE = "ATOM  {serial:>5} {name:<4} ALA {chain}{resid:>4}    {x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00           C\n"


def _write_pdb(path, atoms):
    with open(path, "w") as f:
        for serial, (name, chain, resid, x, y, z) in enumerate(atoms, start=1):
            f.write(
                _PDB_LINE.format(
                    serial=serial, name=name, chain=chain, resid=resid, x=x, y=y, z=z
                )
            )


def test_ca_coords_filters_by_chain_and_atom_name(tmp_path):
    pdb_file = tmp_path / "t.pdb"
    _write_pdb(
        pdb_file,
        [
            ("CA", "H", 1, 1.0, 2.0, 3.0),
            ("CB", "H", 1, 9.0, 9.0, 9.0),  # wrong atom name, skipped
            ("CA", "L", 1, 5.0, 5.0, 5.0),  # wrong chain, skipped
            ("CA", "H", 2, 4.0, 5.0, 6.0),
        ],
    )
    coords = ca_coords(pdb_file, "H")
    assert coords.shape == (2, 3)
    np.testing.assert_allclose(coords, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_ca_coords_respects_max_resid(tmp_path):
    pdb_file = tmp_path / "t.pdb"
    _write_pdb(pdb_file, [("CA", "H", i, float(i), 0.0, 0.0) for i in range(5)])
    coords = ca_coords(pdb_file, "H", max_resid=1)
    assert coords.shape[0] == 2  # residue_index 0 and 1 pass, break when > 1


def test_ca_coords_no_matches_returns_empty_array(tmp_path):
    pdb_file = tmp_path / "t.pdb"
    _write_pdb(pdb_file, [("CA", "H", 1, 1.0, 2.0, 3.0)])
    coords = ca_coords(pdb_file, "Z")
    assert coords.shape == (0, 3)


# ---------------------------------------------------------------------------
# flag_low_contacts
# ---------------------------------------------------------------------------


def test_flag_low_contacts_false_when_missing_chain(tmp_path):
    pdb_file = tmp_path / "t.pdb"
    _write_pdb(pdb_file, [("CA", "H", 1, 0.0, 0.0, 0.0)])
    assert flag_low_contacts(pdb_file, "H", "L") is False


def test_flag_low_contacts_true_when_far_apart(tmp_path):
    pdb_file = tmp_path / "t.pdb"
    # H and L residues placed far apart (>8A) -> zero contacts -> flagged
    atoms = [("CA", "H", i, float(i), 0.0, 0.0) for i in range(1, 4)]
    atoms += [("CA", "L", i, float(i), 100.0, 0.0) for i in range(1, 4)]
    _write_pdb(pdb_file, atoms)
    assert flag_low_contacts(pdb_file, "H", "L", threshold=1) is True


def test_flag_low_contacts_false_when_many_contacts(tmp_path):
    pdb_file = tmp_path / "t.pdb"
    # H and L residues co-located (<8A) -> plenty of contacts -> not flagged
    atoms = [("CA", "H", i, 0.0, 0.0, 0.0) for i in range(1, 20)]
    atoms += [("CA", "L", i, 0.5, 0.0, 0.0) for i in range(1, 20)]
    _write_pdb(pdb_file, atoms)
    assert flag_low_contacts(pdb_file, "H", "L", threshold=15) is False


# ---------------------------------------------------------------------------
# heavy and light chains merged into one chain (haddock3), #50
# ---------------------------------------------------------------------------


def test_detect_chains_returns_a_merged_hl_chain_as_heavy_and_light(
    tmp_path, monkeypatch
):
    pdb_file = tmp_path / "t.pdb"
    _write_pdb(
        pdb_file, [("CA", c, i, float(i), 0.0, 0.0) for c in "AB" for i in range(1, 13)]
    )
    domains = iter([[("H", 0), ("K", 6)], []])  # chain A, then chain B
    monkeypatch.setattr("deeprank_ab.main.anarci_domains", lambda seq: next(domains))
    assert detect_chains_anarci(pdb_file) == ("A", "A", ["B"])


def test_split_hl_chain_splits_each_model_at_its_light_domain(tmp_path, monkeypatch):
    # m2 lacks a heavy-chain residue, so its light domain starts one residue earlier
    models = {tmp_path / "m1.pdb": 6, tmp_path / "m2.pdb": 5}
    for m, n in models.items():
        _write_pdb(
            m,
            [("CA", "A", i, float(i), 0.0, 0.0) for i in range(1, n + 1)]
            + [("CA", "B", 1, 0.0, 9.0, 0.0)],
        )
    monkeypatch.setattr(
        "deeprank_ab.main.anarci_domains", lambda seq: [("H", 0), ("K", len(seq) - 2)]
    )

    assert split_hl_chain(list(models), "A") == ("A", "C")
    for m, n in models.items():
        chains = {c.id: len(c) for c in PDBParser(QUIET=True).get_structure("m", m)[0]}
        assert chains == {"A": n - 2, "B": 1, "C": 2}


def test_anarci_domains_runs_anarci_once_per_sequence(monkeypatch):
    calls = []
    numbered = [[([], 0, 9), ([], 10, 19)]]
    details = [[{"chain_type": "H"}, {"chain_type": "K"}]]
    monkeypatch.setattr(
        "deeprank_ab.main.anarci",
        lambda seqs, **kw: calls.append(seqs) or (numbered, details, None),
    )
    anarci_domains.cache_clear()
    seq = "EVQLVESGG" * 3  # not a real chain: ANARCI is stubbed
    assert anarci_domains(seq) == anarci_domains(seq) == [("H", 0), ("K", 10)]
    assert len(calls) == 1
    anarci_domains.cache_clear()
