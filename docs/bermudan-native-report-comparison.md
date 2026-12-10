# Bermudan exercise report comparison

Fresh deterministic source reports were compared on the Mac Studio on 2026-12-10.
The raw ORE source tree was the local Engine checkout at
`bf423b2bfe863914618ff8062a28c58038a0d0ab`; the executable reported ORE
1.8.15.0 and had SHA-256
`4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`.

For `BermudanSwaptionCash`, the five source exercise dates
`2026-02-25`, `2027-02-25`, `2028-02-25`, `2029-02-25`, and `2030-02-25`
were replaced in a scratch portfolio by an equivalent TARGET, unadjusted,
forward annual `ExerciseSchedule`. The same option used `PaymentData/Rules`
with zero-day lag, TARGET, unadjusted convention and `RelativeTo=Expiry`.
ORE's `OptionData::ExerciseBuilder` applies that rule to each candidate
exercise date. No source file in either checkout was modified.

Native ORE and INGOT's original exercise CLI entry point both ran from the same
raw source variant. The native simulation used 8 paths. The deterministic
reports matched as follows:

| Report | Comparison |
| --- | --- |
| `npv.csv` | Byte identical; 13 trades |
| `flows.csv` | 794 identical trade/leg/cashflow keys; all non-PV fields identical; maximum absolute `PresentValue` difference `2.11e-9` (acceptance `1e-7`) |

The modified portfolio SHA-256 was
`d2c17838ea77f1fdd1a5e25746ce4439b9b882f5c4254cb1ceaee15a5c0e42ad`.
The native and INGOT NPV SHA-256 was
`3df0d9ca720cd83034f1409be1697c5e3d9f99b4b827e0e6d22f178a8889cbf4`.
The check was raw-input-only and used no fitting adjustments.

The observation/XVA analytics remained partial because this source-only audit
does not add missing instrument or report coverage. Only the NPV and cashflow
reports above are claimed as parity evidence.
