# Run operator-staged ORE jobs in isolation

Use the optional Linux runner for files received from outside your trust boundary.
The ordinary `ingot` CLI and Python API retain trusted-local semantics. The
isolated runner does not install tools, change host policy, extract uploads,
enable third-party uploads, or fall back to an unsandboxed run.

## Operator prerequisites

- A dedicated Linux worker with Docker configured for its trusted non-root
  operator. The daemon socket is not mounted into any job. Keep normal host
  security policies in place. This does not install or start Docker on Macs.
- A minimal, trusted local image built by the deployment operator. Use its
  immutable `sha256:…` image ID. It must contain the installed Ingot wheel and
  dependencies in `/usr/bin/python3`, and must not contain tenant data,
  credentials, host sockets, volumes or unrelated software. The runner
  never pulls images or allows the submitter to choose the runtime. Images with
  declared anonymous volumes are refused.
- Stage regular files into a fresh operator-owned directory, preserving their
  relative layout. Untrusted clients must have no ability to change staging
  files or mount filesystems while the job is running. Do not pass them access
  to the worker account or to the trusted runtime. The runner rejects links,
  special files, shared-writable or non-operator-owned entries, oversized
  staged trees and empty/invalid entrypoint choices. The input tree is copied
  into a private bounded snapshot using descriptor-relative opens; the
  original tree is never mounted. Recursive bind mounts are disabled. The
  named operator and privileged host remain trusted; do not permit uploaders
  to modify this staging tree or mount filesystems into it. All ancestors of
  the staging and publication directories must be stable operator-controlled
  paths; a same-device bind mount may not be detected by stat checks, so the
  operator must exclude all such mounts from the incoming staging tree.
- Use a private, operator-owned publication parent on a dedicated filesystem
  with per-job disk quotas and platform-level cgroup controls for aggregate
  memory, CPU and process counts. Docker configures memory, CPU rate and
  process ceilings; the per-file RLIMIT and post-run tree check cannot prevent
  aggregate output-disk exhaustion during execution. A deployment quota must
  cover the snapshot, outputs and quarantined workspaces (bytes and inodes).

For example, stage the published Example 51 as
`Examples/Legacy/Example_51/Input/ore.xml`, stage its public shared `Examples/Input`
alongside that case, and create an empty `Examples/Legacy/Example_51/Output`
under the same staged job. Keep the case XML's configured output inside that
empty directory. Pass the matching paths:

```sh
python -m ingot.isolated_job \
  --runtime-image sha256:<trusted-locally-loaded-image-id> \
  --job-root /srv/ingot/staged/run-001 \
  --entrypoint Examples/Legacy/Example_51/Input/ore.xml \
  --launch-relative Examples/Legacy/Example_51 \
  --output-relative Examples/Legacy/Example_51/Output \
  --publish-to /srv/ingot/reports/run-001
```

`--launch-relative` defaults to `.` (the staged job root). Supply the actual
ORE working directory for a nested case; Setup input/output paths are
relative to that directory, never guessed from the entrypoint. The staged
Setup outputPath must resolve exactly to the selected output mount; inputPath
must stay inside the snapshot. Absolute or escaped Setup directory paths are
refused. The bounded entrypoint XML must be UTF-8 and contain no DTD or
entity declarations before its Setup metadata is parsed on the host. Relative shared file references remain governed by the ordinary
source adapter and the container mount boundary.

The runtime and full input tree are read-only. The worker has no network,
no added capabilities, disabled inherited healthcheck, a fixed environment from the trusted image, bounded
temporary space, and a single writable result mount. Existing relative shared
input layouts continue to work inside the same staged job. Defaults are 120
seconds wall time, 90 seconds CPU, 2 GiB address space and 64 MiB per output file.
A failed or timed-out worker leaves no published directory. The runner uses
separate `create` and `start --attach` commands and reserves a fixed unique
label. Once a container ID is known, success requires an exited/zero status
and verified absence of the container by both ID and label after removal.
Only then is a nonempty result tree moved using Linux atomic no-overwrite
publication (unsupported filesystems are refused). Control queries have
separate bounded timeouts; the wall budget applies to create plus attached
execution, not input snapshot or cleanup.

If creation or cleanup is uncertain, the runner leaves a private
`.ingot-job-*` directory containing the snapshot, partial results and a
`quarantine.json` receipt (label, known container ID, reason). It never
publishes such results, even if the daemon currently shows no matching
container after an interrupted create. A receipt is written before launch
so abrupt operator process termination also leaves evidence. The deployment
must reconcile orphan/quarantined labels, verify no in-flight Docker request
or container remains, and only then reclaim the files. A scheduler/janitor
and crash-durable audit logging are not implemented by this wrapper. Do not
retry or discard a quarantined workspace automatically. If host filesystem
cleanup fails after publication, the successful publication is not reversed
or reported as a failed calculation; stderr records the cleanup warning and
a private receipt is retained where possible. The trusted caller
must not supply publication or runtime paths from the upload.

## Acceptance before production

The portable test suite verifies command configuration, snapshot/refusal,
lifecycle uncertainty and simulated publication collision. The Linux CI
acceptance **is designed** to exercise the installed wheel in a real Docker
runtime: a shared-layout public EUR swap against a trusted run, a CI-only
trusted probe of effective identity/capabilities/no-new-privileges/network
route/read-only mounts/host-canary absence, observed timeout cleanup, invalid
source refusal and actual no-overwrite publication. It must be run successfully
before treating the Linux wrapper as accepted.

Before enabling uploads on a real deployment, also verify aggregate output
byte/inode quotas with deliberate exhaustion, actual CPU/memory/pids controls,
concurrent job isolation, daemon interruption and late create reconciliation,
host crash/orphan cleanup, image/runtime provenance, audit logging, mount
policy and atomic publication on the target filesystem. Test these with
operator-owned synthetic fixtures, not customer data. The wrapper does not
install a quota or certify the daemon/kernel; passing portable tests or CI
alone is not production authorisation.
