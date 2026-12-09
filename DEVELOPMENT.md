# Development

## Setup

```bash
git clone https://github.com/haddocking/deeprank-ab
cd deeprank-ab
uv sync --extra dev   # or: pip install -e ".[dev]"
```

This installs the project in editable mode plus `pytest`. 

## Tests

```bash
uv run pytest tests/ -v   # or: pytest tests/ -v
```

Tests are split into two folders:

- `tests/unit/` — fast, deterministic tests for individual functions (no GPU, network, or
  external binaries required).
- `tests/e2e/test_inference.py` — an end-to-end test (`e2e` marker) that runs the full pipeline
  against `example/test.pdb` and checks the predicted DockQ value against a known-good regression
  target, not just that the pipeline doesn't crash.

Run only the fast unit tests with `uv run pytest tests/unit -v` or `uv run pytest tests/ -v -m "not e2e"`.

## Docker

Build and test either variant locally before pushing:

```bash
docker build --platform linux/amd64 -f Dockerfile.cpu -t deeprank-ab:cpu .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/example":/data -v deeprank-ab-weights:/cache -w /data deeprank-ab:cpu test.pdb
```

`--platform linux/amd64` matters even on Apple Silicon — the vendored `hmmscan`/`voronota`
binaries are x86-64 Linux ELF; an arm64 build would hit "exec format error" on them regardless of
host. `Dockerfile.gpu` additionally needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
and `--gpus all` to actually exercise the GPU path — CI can only build-check it (no GPU runners).

## CI

- `ci.yml` — runs the unit tests on Python 3.10 and 3.14, and with the minimum dependency versions
  of `pyproject.toml` (Python 3.10); the end-to-end test runs on 3.14 and with the minimum versions.
  It also builds the package and checks the installed wheel (data files, executable binaries,
  `deeprank-ab-predict --help`) outside the source tree, and build-checks both Dockerfiles (no push).
- `docker-publish.yml` — builds and pushes both image variants to GHCR: `pr-<number>-{cpu,gpu}`
  on pull requests (work-in-progress images, not for general use), `<tag>-{cpu,gpu}` +
  `latest-{cpu,gpu}` on release.
- `publish.yml` — builds and publishes the package to PyPI on release, via OIDC trusted
  publishing (no stored token). Requires the trusted publisher to be registered on PyPI first
  (repo + workflow filename + environment name) before the first release.

The `format` job of `ci.yml` checks that the Python files a pull request changes are formatted
with `ruff format` (as in haddock3; the vendored ANARCI is not checked). Before pushing, run
`uvx ruff format <changed files>`. Most files are not formatted yet, so the first change to a file
reformats all of it: keep that in its own commit.

A pull request that changes only `*.md` files skips the tests and the Docker builds and pushes;
the `ci-passed` check of `ci.yml` then still reports success.

## Pull requests

Work on a branch and open a pull request into `main`; fill in the pull-request
template. Run the unit tests locally before pushing, and the end-to-end test
after any change to the graph, features or network: the predicted DockQ values
must not change, or the pull request must explain why.

If AI tools played a meaningful role, say so in the pull request (the template
has a section for it), and update `aidecl.yaml`, the project's AI declaration,
when a new tool or kind of use is added.
