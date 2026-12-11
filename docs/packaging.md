# Packaging and release checks

INGOT uses PEP 621 metadata in `pyproject.toml`; the package version is the
SemVer-compatible release version there. Python 3.11 or newer is required.
The runtime requires NumPy 1.24 or newer and QuantLib-Python 1.44 or newer.
The 1.44 floor is needed by the cap/floor helper API used in the supported
source construction; older versions cannot express the same effective date
and first-caplet exclusion. See the installation note in the README.

The public PyPI distribution named `ingot` is unrelated to this project. Use
the local checkout, an explicit local wheel path such as
`python -m pip install ./dist/ingot-0.1.0-py3-none-any.whl`, or an explicitly
configured private package source. Do not use bare `uv add ingot` or
`pip install ingot`. This guide builds local artifacts; it does not publish
them.

Build both distributable formats with uv from the repository root:

```sh
uv build --no-sources --out-dir dist
```

Install either built artifact into a clean environment outside the checkout
before a release. Run `ingot --version` and `python -c 'import ingot'` from
outside the source tree so Python cannot import the checkout accidentally.
The ordinary install remains Torch-free. Install the optional `aad` extra
only when using the PyTorch AAD APIs. On CPU-only systems, use the CPU wheel
index for Torch before installing `.[aad]`; the standard runtime has no Torch
dependency. The opt-in/scheduled **Package smoke** workflow builds and tests
both the wheel and sdist on Python 3.11 and 3.12, checks the public CLI version,
checks the declared QuantLib floor, and confirms Torch is not imported by the
default package.

The normal CI test suite currently uses Python 3.12 and installs `.[test]`.
The CPU AAD job explicitly installs the CPU Torch 2.7.1 wheel and keeps Torch
out of the default test jobs. Benchmark scripts use the same base runtime and
test extras as other repository scripts; no separate benchmark dependency
set is currently declared. A fully reproducible dependency lock is pending:
the local offline uv cache did not contain resolvable metadata for optional
Torch and the full test extras, and registry access is disabled in this
environment. Do not treat an incomplete or fabricated lock as release
evidence; regenerate and commit `uv.lock` in an environment with the
configured package indexes available, then switch the workflow to
`uv sync --locked`.
