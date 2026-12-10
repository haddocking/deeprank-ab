# DeepRank-Ab

<p align="center">
  <img src="https://raw.githubusercontent.com/haddocking/deeprank-ab/main/logo/deeprankab-logo.png" alt="DeepRank-Ab logo" width="320">
</p>

DeepRank-Ab is a geometric deep learning scoring function for ranking antibody-antigen docking
models and predicting DockQ scores. Given a raw PDB, it runs chain detection, feature generation
(ESM-2 embeddings, CDR annotation, atom-level graphs), and EGNN inference to produce a predicted
DockQ score plus structural quality flags.

![PyPI - Downloads](https://img.shields.io/pypi/dm/deeprank-ab)
![PyPI - Version](https://img.shields.io/pypi/v/deeprank-ab)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/deeprank-ab)
![PyPI - License](https://img.shields.io/pypi/l/deeprank-ab)

[![ci](https://github.com/haddocking/deeprank-ab/actions/workflows/ci.yml/badge.svg)](https://github.com/haddocking/deeprank-ab/actions/workflows/ci.yml)
[![AI Declaration](https://img.shields.io/badge/AI_Declaration-aidecl.yaml-blue)](aidecl.yaml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24979605.svg)](https://doi.org/10.5281/zenodo.24979605)

For details refer to our publication:

> Xu X, Coratella I, Reys V, Bonvin AMJJ. DeepRank-Ab: a scoring function for
> antibody-antigen complexes based on geometric deep learning. *Communications
> Biology* **9**, 1160 (2026). https://doi.org/10.1038/s42003-026-10408-4

## Installation

> [!NOTE]
> **Linux only.** The vendored `hmmscan`/`voronota` binaries are x86-64 Linux ELF and won't run on macOS. 
>
> On macOS, use Docker instead (see below).


```bash
pip install deeprank-ab
```

On a GPU: the `torch` wheel from PyPI includes its own CUDA runtime (CUDA 13 for current
versions), which needs a recent NVIDIA driver. If your driver is older, torch does not see the GPU
and the prediction runs on the CPU. Check the highest CUDA version your driver supports with
`nvidia-smi` and install a matching torch build first, e.g. for CUDA 12.8:
`pip install torch --index-url https://download.pytorch.org/whl/cu128`.

The first run downloads the ESM-2 weights (~2.5GB) to the torch hub cache
(`~/.cache/torch/hub/checkpoints`, or `$TORCH_HOME/hub/checkpoints`), shared with fair-esm and
deeprank-gnn-esm, and reuses them after. To keep them elsewhere, set `WEIGHT_PATH` and
`REG_WEIGHT_PATH` to the two files (`esm2_t33_650M_UR50D.pt` and
`esm2_t33_650M_UR50D-contact-regression.pt`, in the same folder).


> [!IMPORTANT]
> [ANARCI](https://github.com/oxpig/ANARCI) is vendored at `src/deeprank_ab/tools/ANARCI/anarci/`, not a pip
> dependency — its own install process doesn't work with modern Python packaging tools, so we
> ship a pre-built copy (package + germline database) instead.
>
> Distributed under ANARCI's original BSD-3-Clause license (`src/deeprank_ab/tools/ANARCI/anarci/LICENCE`,
> © 2019 Charlotte Deane, James Dunbar, Alexsandr Kovaltsuk, Claire Marks). Since it's a
> snapshot, it won't pick up upstream ANARCI updates automatically.

Working on the code itself instead? See [DEVELOPMENT.md](DEVELOPMENT.md).

## Running with Docker

Two image variants are published to GHCR: `*-cpu` and `*-gpu`, tagged `<release-tag>-cpu`/
`<release-tag>-gpu` plus `latest-cpu`/`latest-gpu` on every release. PRs also get a
`pr-<number>-cpu`/`pr-<number>-gpu` build for reviewing that PR's changes — those are
work-in-progress images, not for general use.


Mount your data directory to `/data`, set it as the working directory, and pass
`--user "$(id -u):$(id -g)"` — without it, the container runs as root and every file it creates
(workspace, `*.hdf5`) ends up root-owned on your host. Also mount a named volume at `/cache`: the
image downloads the ~2.5GB ESM-2 weights there on first run, and reuses them on every run after —
without it, each `docker run` re-downloads the weights from scratch:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$PWD":/data \
  -v deeprank-ab-weights:/cache \
  -w /data \
  ghcr.io/haddocking/deeprank-ab:latest-cpu \
  test.pdb
```

With images up to v1.0.2, the first run fails with `PermissionError: ... '/cache/...'`. After
updating the image, remove the volume that run created, once: `docker volume rm deeprank-ab-weights`.

Chain-override flags work the same way, appended after the PDB file:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/data -v deeprank-ab-weights:/cache -w /data \
  ghcr.io/haddocking/deeprank-ab:latest-cpu \
  test.pdb --heavy_chain_id H --light_chain_id L --antigen_chain_id A
```

Your results will be at `<pdb_stem>-deeprank_ab_pred_<...>/`, named after the first PDB file.

### GPU

The `*-gpu` image (built on `nvidia/cuda`) needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
installed on the host, plus `--gpus all`:

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD":/data -v deeprank-ab-weights:/cache -w /data \
  ghcr.io/haddocking/deeprank-ab:latest-gpu \
  test.pdb
```

Build locally instead of pulling:

```bash
docker build --platform linux/amd64 -f Dockerfile.cpu -t deeprank-ab:cpu .
docker build --platform linux/amd64 -f Dockerfile.gpu -t deeprank-ab:gpu .
```

`--platform linux/amd64` matters even on Apple Silicon: the vendored `hmmscan`/`voronota`
binaries are x86-64 Linux ELF and only run correctly (via Rosetta emulation) on that platform —
an arm64 build would hit "exec format error" on them regardless of host.

## Usage

```bash
deeprank-ab-predict <pdb_file> [<pdb_file> ...]
```

Example:

```bash
deeprank-ab-predict example/test.pdb
```

Input requirements:

- One or more PDB files (single model or ensemble supported) of the same complex, with different
  names. Only amino acids are used: waters, ions and ligands are removed from the input. Modified
  amino acids are kept. Several models are scored faster in one run than one run each: the ESM-2
  model is loaded once, and identical sequences are embedded once.
- Optional chain overrides: `--heavy_chain_id`, `--light_chain_id`, `--antigen_chain_id`
- Optional `--num_cores`: number of cores to use (default: all the cores the process may run on,
  up to 50). On a cluster, set it to the cores of the job: a job may see all the cores of the node.

If not provided, chains are auto-detected via ANARCI on the first model and used for all models. A chain that holds both the heavy and the
light domain (the two antibody chains merged into one, as in HADDOCK models) is split into heavy
and light before scoring; to give such a chain yourself, pass it as both `--heavy_chain_id` and
`--light_chain_id`.

From Python (e.g. in a haddock3 module), `run_predictions` scores a list of PDB files with the same
options and returns the path of the predictions CSV:

```python
from deeprank_ab.main import run_predictions

csv = run_predictions(["model_1.pdb", "model_2.pdb"], num_cores=4, output_dir="deeprank_ab_run")
```

The files must have different names. The chains are detected on the first model and used for all.
`output_dir` must not exist or be empty; without it, the run is written to the current directory,
as by `deeprank-ab-predict`.

## Pipeline

```mermaid
flowchart TD
    A[Workspace creation] --> B[PDB splitting]
    B --> C[Chain detection]
    C --> D[Antigen merging]
    D --> E[FASTA generation]
    E --> F[ESM embeddings]
    F --> G[CDR annotation]
    G --> H[Graph construction]
    H --> I[VdW clash filtering]
    I --> J[Clustering]
    J --> K[DockQ prediction]
    K --> L[CSV output]
```

## Outputs

`*_predictions.hdf5` and a final `*.csv` with columns:

- `pdb_id`
- `predicted_dockq`
- `HL_contact_flag`: `ok` / `low_HL_contacts` / `not_applicable`
- `vdw_clash_flag`: `ok` / `potential_clash` / `not_checked`

A model whose antibody and antigen have no contact cannot be scored: its `predicted_dockq` is `NA`.

## Citation

If you use DeepRank-Ab, please cite (see also [CITATION.cff](CITATION.cff)):

> Xu X, Coratella I, Reys V, Bonvin AMJJ. DeepRank-Ab: a scoring function for
> antibody-antigen complexes based on geometric deep learning. *Communications
> Biology* **9**, 1160 (2026). https://doi.org/10.1038/s42003-026-10408-4

## Support

Open a GitHub issue for help.

## AI Declaration

Large language models (LLM) were used in this repository since v1.0.0: the
unit tests were AI-generated and checked manually, and later changes are made
with the help of Claude Code. The changes are always reviewed by a human
before being merged. See [aidecl.yaml](aidecl.yaml) for machine-readable
details of the LLM usage.
