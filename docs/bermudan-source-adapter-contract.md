# Bermudan exercise source adapter contract

`ingot.adapters.product_inputs.ore_exercise.resolve_ore_exercise_terms` is the
immutable OptionData boundary for this source slice. It resolves contractual
exercise dates, notices, option payment dates, exercise fee terms and fee dates
into `ExerciseLifecycleTerms` in `ingot.lifecycle.exercise`. Calendar objects
are supplied by the caller; the adapter does not select currencies, curves,
pricing policy or observation dates.

`ExerciseDates` and `ExerciseSchedule` are mutually exclusive. Explicit dates
are sorted as in ORE `ExerciseBuilder`; rules schedules are expanded with
QuantLib from their ORE `ScheduleData/Rules` fields. `PaymentData/Dates` must
align one-for-one with the sorted contractual dates. `PaymentData/Rules` is
resolved with its source calendar, business-day convention and day lag. The
`payment_relative_to` enum retains the source flag. ORE 1P
`OptionData::ExerciseBuilder` advances each contractual exercise date for its
exercise settlement schedule, including when `RelativeTo` says `Expiry`; this
adapter follows that implementation behavior.

`ExerciseData` becomes the optional `HistoricalExercise` record: the recorded
date, next contractual date selected by ORE's lower-bound lookup, and, when
present, the cash amount and corresponding explicit/rules payment date. This is
source data only. It does not create a valuation cashflow or alter event replay.
Consumers must continue to fail closed when they cannot represent that history
or an outstanding settlement obligation.

Exercise fees remain `ExerciseFeeTerm` values and are resolved to
`fee_payment_dates`; their amounts and exercise eligibility stay with existing
pricing/lifecycle policy. Exercise schedule/payment support does not widen the
supported product or observation-policy scope of any consumer.
