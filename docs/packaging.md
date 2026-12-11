# Packaging and release checks

## v0.2.0 release notes

- Added reproducible locked runtime, test, notebook-kernel, and optional CPU
  AAD dependency environments.
- Made installed distribution metadata the CLI version source.
- Added clean wheel and sdist install checks and a small pricing example to
  the package workflow.

`pyproject.toml` is the single version source. The CLI reads the installed
distribution metadata, so `ingot --version` reports the version from the
wheel or sdist that was installed. Python 3.11 and 3.12 are supported. The
runtime requires NumPy 1.24+ and QuantLib-Python 1.44+.

The public PyPI distribution named `ingot` is unrelated to this project.
Install a local checkout or an explicit artifact path; do not run bare
`pip install ingot` or `uv add ingot`.

## Locked environments

`uv.lock` resolves runtime, test, notebook-kernel, and optional CPU AAD
dependencies against the explicit PyPI and official PyTorch CPU indexes in
`pyproject.toml`. Use `uv sync --locked` for runtime, add `--extra test` for
the test suite, `--extra notebook` for a notebook kernel, and `--extra aad`
for CPU PyTorch AAD. Combine extras as needed, for example:

```sh
uv sync --locked --extra test --extra notebook
uv sync --locked --extra test --extra aad
```

Do not run an unlocked sync in CI. `uv lock --check` verifies metadata matches
the committed lock without updating it.

## Release gate

The Package smoke workflow runs a bounded artifact check on relevant pull
requests and the complete matrix on manual dispatch and weekly schedule. It
builds wheel and sdist artifacts from one checked-out commit for Python 3.11
and 3.12, installs each artifact in a clean environment outside the checkout,
checks that installed metadata and `ingot --version` agree, and runs the
small pricing example. The default install must not import or install Torch.

Before a release, run the full test and notebook checks with the locked
environments, then run Package smoke. For a release candidate, record the
source commit, artifact filenames and SHA-256 hashes. A maintainer may create
the matching version tag and publish only after reviewing that receipt; this
workflow does not tag or publish artifacts.

Build local distributions with:

```sh
uv build --no-sources --out-dir dist
shasum -a 256 dist/*
```

The package is independent of the pinned native ORE oracle. Never use oracle
outputs as package inputs or overwrite canonical oracle records during these
checks.
