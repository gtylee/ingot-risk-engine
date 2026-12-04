# Schedule, payment, and day count conventions

`ScheduleTerms` requires explicit calendar, business day conventions, generation
rule, end-of-month flag, payment lag/calendar/convention, coupon day count,
notional, and fixed rate or index. `compile_schedule` returns immutable
periods with both unadjusted contract boundaries and adjusted coupon dates.
The payment date is advanced on the separate payment calendar. Forward and
backward generation, explicit first or next-to-last stub dates, and EOM are
bounded to QuantLib schedules.

`year_fraction` supports the ORE aliases for Actual/360, Actual/365 Fixed,
30/360 US, 30E/360 European, and Actual/Actual ISDA. Coupon DCF uses the
adjusted accrual dates. For an IBOR leg, each period also retains the separate
fixing, value, and index maturity dates and index DCF from the supported
EUR/GBP index adapter. Signed fixed or floating amounts use coupon DCF,
not index DCF, and payer direction changes the sign.

Calendars are explicitly TARGET, UK, or US settlement. The adapter rejects
dated notionals, dated rates, explicit payment dates, and unsupported aliases
until their material step rules are implemented. It is a typed convention
adapter for later orchestration; pricing and input parsing do not use it yet.
