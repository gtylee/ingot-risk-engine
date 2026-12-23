# Scenario/Sobol propagation receipt

- Worktree: `/tmp/ingot-scenario-sobol-propagation`
- Branch/ref: `codex/scenario-sobol-propagation` at `9bc35be4`
- Base: local commit `b017a03c`
- Change: added entrypoint-loader regressions proving omitted `Scenario` and omitted Sobol options resolve to `Simple` / `Steps` / `JoeKuoD7`, with identical generated Sobol draws to their explicit-default form. Added a live-loader refusal assertion for `Ordering=Factors` because this lane has no native vector evidence for that stream.
- Integration verification: the frozen-fixture focused suite passed on the Mac; native vectors for non-default Sobol modes were not tested.
- Shared checkout and remotes were not changed. No parser fix was needed: inspection found the defaults already propagate through the exposure model loader into the stream.
