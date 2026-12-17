## v1.3.3

- Cap `torch` below 2.16: torch 2.16 removed `torch.jit.script`, which `torch-geometric` still calls at import, so
  importing the package failed with `AttributeError: module 'torch.jit' has no attribute 'script'`. The cap will be
  lifted once a `torch-geometric` release supports torch 2.16 (haddock3 #1847).

## v1.3.2

- Graph generation is done in batches so at most `batch_size` (default 500) model graph pickles sit on disk at
  once; peak disk no longer grows with the number of models, which exhausted the filesystem on large ensembles
  (`No space left on device`). Predicted DockQ values are unchanged (Issue #71).

## v1.3.1

- Modified amino acids whose chemistry is conserved (MSE, SEC, HSD/HSE/HSP/HID/HIE/HIP, CYX, MLY/M3L/MLZ, HYP) are converted to their parent residue,
  so they are no longer "X" for ESM-2 and missing from the graph; other non-standard residues (e.g. SEP) are kept and reported with a warning (Issue #67).
- Models without a REMARK name are named after their file (`<file>_model_<n>`) instead of `unknown_model_<n>`,
  so several files with MODEL records can be scored together (Issue #65).
- Models of HADDOCK ensembles (`REMARK     MODEL <n> FROM <name>.pdb`) keep their names instead of `unknown_model_<n>` (Issue #63).

## v1.3.0

- `deeprank-ab-predict` accepts several PDB files of the same complex and scores them in one run (the chains are detected on the first model); one file
  works as before (Issue #60).

## v1.2.0

- Documentation: Added the logo and the Zenodo DOI to the README (Issues #52, #40).
- Models whose heavy and light chains are merged into one chain (as in HADDOCK) are split into heavy and light
  before scoring (Issue #50).
- HL_contact_flag is computed on the model itself; models whose names start with another model's name (e.g. model_1 and model_10) can no longer get each other's flag (Issue #47).
- Outside Docker, the ESM-2 weights are downloaded once to the torch hub cache
  (~/.cache/torch/hub/checkpoints) instead of into the current directory (Issue #46).
- New run_predictions() function to score a list of PDB files from Python (e.g. haddock3); the command line is unchanged (Issue #31).
- The code is installed as one `deeprank_ab` package instead of the top-level `src` and `scripts` packages;
  the `deeprank-ab-predict` command is unchanged; code that imported from scripts.inference or src.* must now
  import from deeprank_ab (e.g. deeprank_ab.main) (Issue #30).

## v1.1.0

- New `--num_cores` option; the prediction step no longer starts 96 worker processes but uses the available cores, at most `--num_cores` (Issue #29).
- Supports Python 3.10 to 3.14 and current dependency versions (e.g. numpy 2, torch ≥ 2.6) instead of exact pins on Python 3.10; predicted DockQ values are unchanged (Issue #27).
- Waters, ions and ligands are removed from the input models: they ended up as `X` in the ESM-2 and annotation sequences, and a chain made only of them was taken as an antigen
  chain and merged into the antigen. Modified amino acids are kept (Issue #23).
- A model without antibody-antigen interface is reported in the output CSV with `predicted_dockq` `NA` and `vdw_clash_flag` `not_checked`, instead of being left out (Issue #22).
- Docker: `/cache` is writable in the images, so the README command (`--user` with a named volume) no longer fails with `PermissionError` on the first run. Remove a volume created
  by such a failed run once with `docker volume rm deeprank-ab-weights` (Issue #21).
- Added `CITATION.cff`, the AI declaration (`aidecl.yaml`), `CLAUDE.md`, and issue and pull-request templates (Issue #19).

