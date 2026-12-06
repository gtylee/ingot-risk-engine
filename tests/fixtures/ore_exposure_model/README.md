# Pinned ORE Exposure model input

These four raw files are copied without edits from Open Source Risk Engine
commit `bf423b2bfe863914618ff8062a28c58038a0d0ab`:

- `Exposure/Input/ore_measure_lgm_fixed.xml`
- `Exposure/Input/simulation_lgm_fixed.xml`
- `Input/todaysmarket.xml`
- `Input/calendaradjustment.xml`

The entrypoint is the original `Examples/Exposure/Input/ore_measure_lgm_fixed.xml`.
SHA-256 digests:

| File | SHA-256 |
| --- | --- |
| `Exposure/Input/ore_measure_lgm_fixed.xml` | `b3967a71255dcf63cfe3875e53540b23f81409e5a0439882c43a57b628fc61ca` |
| `Exposure/Input/simulation_lgm_fixed.xml` | `8d446a239f7c814048dad608c4550bf10d42ac3da6772a0bd4a42865a96919e7` |
| `Input/todaysmarket.xml` | `efab25ee9fa6883c75b2d8ada72bbdb38deb294834e6639570777acb6ddd6433` |
| `Input/calendaradjustment.xml` | `8d5c294b08b95f3c0e43fbcd887b34bcb27da31006f6e4d79a7e27d21913ea5c` |

They are test inputs only. Production code never reads this fixture by its
repository path.
