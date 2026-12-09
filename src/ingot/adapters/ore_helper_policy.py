"""Resolve ORE helper segment pillar selection from XML."""
from ingot.errors import UnsupportedInputError
from ingot.market_builders.helper_pillars import HelperPillarPolicy


def source_helper_policy(segment):
    def field(name, default):
        nodes = segment.findall(f"./{name}")
        if not nodes:
            return default
        if len(nodes) != 1 or not (nodes[0].text or "").strip():
            raise UnsupportedInputError(f"helper segment needs one nonempty {name}")
        return nodes[0].text.strip()
    try:
        return HelperPillarPolicy(
            field("PillarChoice", "LastRelevantDate"),
            field("DuplicatePillarPolicy", "KeepLast"),
            int(field("Priority", "0")), int(field("MinDistance", "1")),
        )
    except ValueError as exc:
        if isinstance(exc, UnsupportedInputError):
            raise
        raise UnsupportedInputError("invalid helper segment pillar policy") from exc


def helper_policy_fields(segment):
    policy = source_helper_policy(segment)
    return dict(pillar_choice=policy.pillar_choice, duplicate_pillar_policy=policy.duplicate_pillar_policy,
                priority=policy.priority, min_distance=policy.min_distance)
