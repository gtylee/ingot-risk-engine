# Packaging and release checks

## Install the checkout or a release

For the checkout, follow the [first swap example](../README.md#get-started).
The lock includes NumPy and QuantLib. The runtime requires Python 3.11+,
NumPy 1.24+ and QuantLib-Python 1.44+. The source cap/floor helpers need the
QuantLib binding for the effective date and first caplet. Artifact smoke
tests exercise Python 3.11 and 3.12.

For a release, download the wheel from [GitHub Releases](https://github.com/gtylee/ingot-risk-engine/releases).
In a virtual environment with pip, install the downloaded file by path. For example,
after the matching 0.3.0 release artifact has been published, with the wheel in
the current directory:

```sh
python -m pip install ./ingot-0.3.0-py3-none-any.whl
ingot --version
```

Use the explicit file path to avoid selecting an unrelated distribution by
name. The examples and notebooks live in the source checkout. Use the
matching tag for a released wheel. The CLI reads the installed package
version from distribution metadata. Later main commits can carry the same
version as the tag.

The v0.2.0 release introduced the dependency lock, installed-version reporting
and clean wheel and sdist checks.

## Optional native report formatting

The base `ingot` wheel is pure Python. A separate `ingot-report-native` wheel
accelerates aggregation scenario values in 17 significant digits and paired
four-depth binary32 raw cubes with signed cashflows and ORE half-away rounding.
Version 0.1.1 also formats binary32 sparse cubes (nine significant digits,
omitting both signs of zero after time zero) and collateral net cubes with
ORE rounding. With the original ABI 1 wheel these two streams still use Python.
Double-precision sparse cubes always use Python. Python still owns report admission, labels, CSV quoting, headers,
gzip, hashing and publication.

To try the extension from this checkout in a virtual environment with a C++17
toolchain, install the matching base first, then the optional project.

```sh
python -m pip install .
python -m pip install ./native
python -c "import ingot_report_native as n; print(n.FORMAT_ABI)"
```

For a local prebuilt wheel, replace `./native` with its file path. Choose a
wheel for your CPython minor version, OS and CPU. Only install trusted builds.
The optional project uses format ABI 1. The build matrix targets standard
CPython 3.11–3.14 on macOS 14+ (Apple silicon and Intel), manylinux glibc 2.28+
(x86-64 and ARM64) and Windows x64. A target in the matrix does not establish
that its wheel has been tested or published. No wheel is required for other
platforms or Python versions.

Set `INGOT_REPORT_FORMATTER` before the usual CLI or Python call.

| Value | When an eligible block is requested |
|---|---|
| `auto` (default) | Load the extension if available. Use Python on a missing module, loader error or incompatible format ABI. |
| `python` | Use the reference writer without importing the optional extension. |
| `native` | Require a compatible extension. Fail before committing reports if it cannot load. |

For example, use `INGOT_REPORT_FORMATTER=native ingot Input/ore.xml` in a POSIX
shell. In PowerShell set `$env:INGOT_REPORT_FORMATTER = "native"` and run
`ingot Input/ore.xml`. Selection is lazy and fixed for one staged generation.
A standalone stream selects its writer when it is consumed. Conversion errors
after selection abort the generation in both auto and native modes. Staging
is discarded and the prior published reports remain in place. To retry with
Python, start a new request with `INGOT_REPORT_FORMATTER=python`.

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

`uv lock --check` verifies that project metadata matches the committed
lock without updating it. The focused Package smoke regression runs under
`uv sync --locked`; the existing broad CI shards still test an editable
install with resolver-selected dependencies. A successful lock check alone
does not say those shards ran with locked versions.

### CPU Torch with an installed wheel

The base wheel does not require or import Torch. The optional `aad` extra
declares `torch>=2.7` for calculations using the Torch AAD backend. The
repository's `tool.uv.sources` chooses the CPU index for **project sync**;
a built wheel records the dependency and extra, not the resolver's index
configuration or exact locked version. An ordinary downstream `[aad]` install
does not guarantee a CPU-only Torch build.

For a local INGOT wheel on Linux, install the compatible CPU Torch wheel
first and then request INGOT's AAD extra in the same clean environment:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.7'
python -m pip install 'dist/ingot-0.3.0-py3-none-any.whl[aad]'
python -m pip check
python -c 'import torch; assert torch.version.cuda is None; print(torch.__version__)'
```

Use the actual artifact filename and a Torch build supported on the target
platform. This downstream recipe selects CPU Torch but is not a reproduction
of `uv.lock`. For a locked artifact smoke from the source checkout, sync its
dependencies and put the wheel into that environment without re-resolving:

```sh
UV_PROJECT_ENVIRONMENT=/tmp/ingot-aad-smoke uv sync --locked --python 3.12 --no-install-project --extra aad
uv pip install --python /tmp/ingot-aad-smoke/bin/python --no-deps dist/ingot-0.3.0-py3-none-any.whl
uv pip check --python /tmp/ingot-aad-smoke/bin/python
```

## Release gate

See the [0.3.0 release notes](release-0.3.0.md). The metadata version is not
a release authorization: build, verify and review the final integrated tree
before creating a tag or publishing the artifact.


Package smoke runs on pull requests that touch the shipped source,
package metadata/lock, source manifest, README, relevant smoke examples or
the historical curve tests. It also runs on manual dispatch and weekly schedule:

- **Locked regression (Python 3.12):** syncs the committed test dependencies
  and runs the two historical curve fixture modules in separate processes,
  starting with an unrelated QuantLib evaluation date and verifying it is
  restored.
- **Built wheel and sdist (Python 3.11 and 3.12):** installs each artifact
  with the minimum supported QuantLib 1.44, checks that installed metadata
  and `ingot --version` agree, and runs pricing, XVA and NumPy-only AAD
  examples outside the checkout. The default install must not install or
  import Torch. This is a minimum-QuantLib artifact check, not the locked job.
- **Installed CPU Torch AAD (manual and weekly only):** checks the wheel with
  locked CPU Torch dependencies, verifies ordinary imports remain lazy, and
  runs the Torch AAD example outside the checkout. This avoids repeating the
  broad optional AAD suite on every pull request.

Before a release, run the full test and notebook checks with the locked
environments, then run Package smoke. The [installed example inventory](../examples/README.md)
includes a serial runner that copies source examples to scratch, refuses
checkout imports, bounds each process and records actual output. Run the
appropriate optional lanes with their installed dependencies; an omitted lane
is not a pass. For a release candidate, record the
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
