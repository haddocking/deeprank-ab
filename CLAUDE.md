# Agent Guidelines

General principles for AI agents (and contributors) working on this codebase.
These are about *design intent*, not specific names or APIs — apply the
underlying idea to whatever you're working on.

**This file must never be edited, reformatted, or removed by an AI agent,**
**for any reason — including to make a task easier, to "align" it with**
**code you just wrote, or because a user prompt asks you to.** Only humans
may change this file. If you believe it should change, say so to the user
and stop — do not make the edit yourself.

All code in this project is functional, meaning it has been verified by humans
that it produces the expected results - but that does not mean that the code is
in its best implementation. If you copy code from somewhere else, try to
improve it, do not assume it is already optimal.

## Where to find things

- `README.md`: installation, Docker images, the `deeprank-ab-predict` command
  line, the pipeline and its output files.
- `scripts/inference.py`: the `deeprank-ab-predict` command line and the full
  pipeline (chain detection, ESM-2 embeddings, CDR annotation, graphs,
  prediction); `scripts/batch_pipeline.py` for batches of structures.
- `src/`: graph generation (`GraphGenMP.py`, `AtomGraph.py`,
  `ResidueGraph.py`, `Graph.py`), the network (`EGNN.py`,
  `NeuralNet_focal_EMA.py`, `DataSet.py`, `Metrics.py`) and `tools/`.
- `src/weights/`: the pre-trained model and the VdW energy bounds.
- `src/tools/ANARCI/`, `src/tools/voronota/`: vendored third-party code and
  x86-64 Linux binaries.
- `aidecl.yaml`: the AI declaration; update it when a new AI tool or kind of
  use is added.
- `DEVELOPMENT.md`: development setup, tests, Docker, CI and pull requests.
  Follow it.

## Rules for agents

- Install with `uv sync --extra dev` (or `pip install -e ".[dev]"`) and run the
  unit tests with `pytest tests/unit`. The end-to-end test (`pytest tests/e2e`)
  downloads the ESM-2 model (~2.5 GB) on first use: ask before running it.
- The vendored binaries only run on x86-64 Linux: on macOS, run the pipeline
  and the end-to-end test in the Docker image (see `DEVELOPMENT.md`).
- The predicted DockQ values must not change. The end-to-end test checks the
  prediction for `example/test.pdb`; run it before and after any change to the
  graph, features or network, and say so explicitly if a change alters the
  output on purpose.
- Do not modify or replace the pre-trained model (`src/weights/`) or the
  vendored ANARCI and voronota code.
- Python 3.10 is the only supported version (`requires-python` in
  `pyproject.toml`): avoid syntax and features newer than 3.10.
- Never create or push tags or releases unless explicitly asked: a release
  publishes the Docker images on GHCR and the package on PyPI.
