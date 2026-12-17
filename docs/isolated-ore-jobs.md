# Run operator-staged ORE jobs in isolation

Use the optional Linux runner for files received from outside your trust boundary.
The ordinary `ingot` CLI and Python API retain trusted-local semantics. The
isolated runner does not install tools, change host policy, extract uploads,
enable third-party uploads, or fall back to an unsandboxed run.

## Operator prerequisites

- A dedicated, least-privilege Linux worker with a supported bubblewrap build,
  enabled user namespaces, and util-linux `prlimit`. A failed namespace setup
  is a job failure. Do not weaken host or organisation policy to make it run.
- A minimal, trusted runtime root built and pinned by the deployment operator.
  It contains the installed Ingot wheel and dependencies in system Python
  (`/usr/bin/python3`), plus real directories `/job`, `/dev`, `/proc` and
  `/tmp`. It must not contain tenant data, credentials, host sockets or other
  unrelated software. Do **not** point it at an existing host filesystem or
  accept this location from a job submitter.
- Stage regular files into a fresh operator-owned directory, preserving their
  relative layout. Untrusted clients must have no ability to change staging
  files or mount filesystems while the job is running. Do not pass them access
  to the worker account or to the trusted runtime. The runner rejects links,
  special files, oversized staged trees and empty/invalid entrypoint choices.
- Use a private, operator-owned publication parent on a dedicated filesystem
  with per-job disk quotas and platform-level cgroup controls for aggregate
  memory, CPU and process counts. The built-in limits are per process or file,
  not substitutes for the aggregate deployment controls.

For example, stage the published Example 51 as
`Examples/Legacy/Example_51/Input/ore.xml`, stage its public shared `Examples/Input`
alongside that case, and create an empty `Examples/Legacy/Example_51/Output`
under the same staged job. Keep the case XML's configured output inside that
empty directory. Pass the matching paths:

```sh
python -m ingot.isolated_job \
  --runtime-root /opt/ingot-runtime \
  --job-root /srv/ingot/staged/run-001 \
  --entrypoint Examples/Legacy/Example_51/Input/ore.xml \
  --output-relative Examples/Legacy/Example_51/Output \
  --publish-to /srv/ingot/reports/run-001
```

The runtime and full input tree mount read-only. The worker gets a private
network namespace, minimal devices, empty inherited environment, bounded
temporary space, and a single writable result mount. Existing relative shared
input layouts continue to work inside the same staged job. Defaults are 120
seconds wall time, 90 seconds CPU, 2 GiB address space and 64 MiB per output file.
A failed or timed-out worker leaves no published directory; only a successful,
nonempty result tree is moved into the new destination. The trusted caller
must not supply publication or runtime paths from the upload.

## Acceptance before production

The portable test suite verifies wrapper configuration, refusal and publication
behavior. Before enabling uploads, exercise the installed wheel on the actual
Linux deployment with namespaces and quotas enabled. Compare a known public
ORE job, including its shared inputs, against a trusted run; exercise a
worker refusal and a timeout; and confirm audit logging, resource accounting
and no published partial result. Passing the portable unit tests alone is not
production authorisation.
