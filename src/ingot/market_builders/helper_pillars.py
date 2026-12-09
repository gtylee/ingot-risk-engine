"""Bounded ORE single-pillar helper ordering and segment selection."""
from __future__ import annotations

from dataclasses import dataclass

import QuantLib as ql

from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class HelperPillarPolicy:
    pillar_choice: str = "LastRelevantDate"
    duplicate_pillar_policy: str = "KeepLast"
    priority: int = 0
    min_distance: int = 1

    def __post_init__(self):
        # ORE's multiple/no/start-pillar choices require its global solver.
        choice = {"LastRelevantPillarDate": "LastRelevantDate",
                  "MaturityPillarDate": "MaturityDate"}.get(self.pillar_choice, self.pillar_choice)
        if choice not in {"MaturityDate", "LastRelevantDate"}:
            raise UnsupportedInputError(f"unsupported single-helper PillarChoice {choice!r}")
        if self.duplicate_pillar_policy not in {"KeepFirst", "KeepLast", "KeepAll", "ThrowError"}:
            raise UnsupportedInputError(f"unsupported DuplicatePillarPolicy {self.duplicate_pillar_policy!r}")
        if (type(self.priority) is not int or type(self.min_distance) is not int
                or self.priority < 0 or self.min_distance < 0):
            raise UnsupportedInputError("invalid curve segment Priority or MinDistance")
        object.__setattr__(self, "pillar_choice", choice)


def ql_pillar_choice(choice: str):
    choice = HelperPillarPolicy(pillar_choice=choice).pillar_choice
    return ql.Pillar.MaturityDate if choice == "MaturityDate" else ql.Pillar.LastRelevantDate


def segment_policy(segment) -> HelperPillarPolicy:
    """Extract policy from an already resolved typed segment."""
    return HelperPillarPolicy(segment.pillar_choice, segment.duplicate_pillar_policy,
                              segment.priority, segment.min_distance)


def select_helper_groups(groups):
    """Apply native within-segment duplicate and adjacent priority semantics.

    Rows are (quote ID, value, live helper, optional ledger metadata).
    Global solver duplicate/multiple-pillar recipes are deliberately rejected.
    """
    groups = [(policy, list(rows)) for policy, rows in groups]
    for policy, rows in groups:
        i = 0
        while i + 1 < len(rows):
            if rows[i][2].pillarDate() != rows[i + 1][2].pillarDate():
                i += 1
            elif policy.duplicate_pillar_policy == "KeepLast":
                del rows[i]
            elif policy.duplicate_pillar_policy == "KeepFirst":
                del rows[i + 1]
            else:
                raise UnsupportedInputError(
                    f"duplicate pillar {rows[i][2].pillarDate()} requires unsupported "
                    f"{policy.duplicate_pillar_policy} or is forbidden by source policy"
                )
    bounds = [
        (min(row[2].pillarDate() for row in rows), max(row[2].pillarDate() for row in rows))
        if rows else None
        for _, rows in groups
    ]
    selected = []
    for i, (policy, rows) in enumerate(groups):
        if i + 1 < len(groups) and bounds[i + 1] is not None and policy.priority > groups[i + 1][0].priority:
            maximum = bounds[i + 1][0] - policy.min_distance
            rows = [row for row in rows if row[2].pillarDate() <= maximum]
        if i and bounds[i - 1] is not None and groups[i - 1][0].priority < policy.priority:
            minimum = bounds[i - 1][1] + groups[i - 1][0].min_distance
            rows = [row for row in rows if row[2].pillarDate() >= minimum]
        selected.extend(rows)
    pillars = [row[2].pillarDate() for row in selected]
    if len(pillars) != len(set(pillars)):
        raise UnsupportedInputError("remaining duplicate pillars require ORE global multi-helper solver")
    return selected


def select_typed_helper_rows(segments, rows):
    """Bind constructed helpers to exact typed segment order."""
    selected = {key: row for row in rows for key in (row[0],)}
    declared = tuple(key for segment in segments for key in segment.quote_ids)
    if (len(selected) != len(rows) or len(declared) != len(set(declared))
            or not set(selected) <= set(declared)):
        raise UnsupportedInputError("helper quote IDs must bind uniquely to selected segments")
    return select_helper_groups((
        segment_policy(segment),
        [selected[key] for key in segment.quote_ids if key in selected],
    ) for segment in segments)
