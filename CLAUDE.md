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
- `src/deeprank_ab/main.py`: the `deeprank-ab-predict` command line and the full
  pipeline (chain detection, ESM-2 embeddings, CDR annotation, graphs,
  prediction); `scripts/batch_pipeline.py` for batches of structures.
- `src/deeprank_ab/`: graph generation (`GraphGenMP.py`, `AtomGraph.py`,
  `ResidueGraph.py`, `Graph.py`), the network (`EGNN.py`,
  `NeuralNet_focal_EMA.py`, `DataSet.py`, `Metrics.py`) and `tools/`.
- `src/deeprank_ab/data/`: the pre-trained model and the VdW energy bounds.
- `src/deeprank_ab/tools/ANARCI/`, `src/deeprank_ab/tools/voronota/`: vendored
  third-party code and x86-64 Linux binaries.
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
- Do not modify or replace the pre-trained model (`src/deeprank_ab/data/`) or the
  vendored ANARCI and voronota code.
- Python 3.10 to 3.14 are supported
- Never create or push tags or releases unless explicitly asked: a release
  publishes the Docker images on GHCR and the package on PyPI.
- Format the Python files you change with `uvx ruff format <files>` before
  committing: CI (`format` job) checks every changed `*.py` file. Do not
  reformat files you do not change; when a change touches a file that is not
  formatted yet, put the reformatting in its own commit.

## graphify

In case this project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, 
  search or source-file read for a codebase question, and put this rule in every subagent prompt 
  that explores code. Read raw files only for lines the graph or an earlier read already located. 
  Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` 
  for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request 
  is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.

