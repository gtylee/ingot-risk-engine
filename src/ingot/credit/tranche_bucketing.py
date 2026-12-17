"""One-factor normal expected loss for a source-defined equity tranche."""
from dataclasses import dataclass
from math import floor, isfinite, sqrt

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class GaussianTrancheBuckets:
    """Fixed midpoint integration and multi-state Hull–White loss buckets."""

    correlation: float
    factor_min: float
    factor_max: float
    steps: int
    buckets: int
    detachment_amount: float

    def __post_init__(self):
        if (not all(isfinite(v) for v in (self.correlation, self.factor_min,
                    self.factor_max, self.detachment_amount))
                or not 0 <= self.correlation < 1
                or not self.factor_min < self.factor_max
                or self.detachment_amount <= 0
                or not 1 <= self.steps <= 2048 or not 2 <= self.buckets <= 2048):
            raise ValueError("invalid normal factor integration or tranche loss buckets")
        # The model allocates unintegrated mass at detachment. A grid
        # integrating more than total probability has no such interpretation.
        step = (self.factor_max - self.factor_min) / self.steps
        if not isfinite(step) or step <= 0:
            raise ValueError("invalid normal factor integration step")
        density = ql.NormalDistribution()
        factor = self.factor_min + step / 2
        integrated_mass = 0.
        for _ in range(self.steps):
            integrated_mass += density(factor) * step
            factor += step
        if not 0 < integrated_mass <= 1. + 1e-14:
            raise ValueError("normal factor grid integrates invalid probability mass")


def expected_equity_tranche_loss(model, default_probabilities, loss_states, state_probabilities):
    """Integrate bucket densities and bucket mean locations before equity capping.

    A name's recovery states occupy adjacent default-probability thresholds,
    in order of decreasing recovery. Conditional bucket mass and loss moments
    move together, with the survival mass staying in its prior bucket.
    """
    if (not default_probabilities
            or len(default_probabilities) != len(loss_states)
            or len(loss_states) != len(state_probabilities)):
        raise ValueError("tranche loss inputs require one distribution per live name")
    eps2 = (42 * 2.220446049250313e-16) ** 2
    inv, cdf, density = ql.InverseCumulativeNormal(), ql.CumulativeNormalDistribution(), ql.NormalDistribution()
    thresholds = []
    for pd, losses, recovery_probs in zip(default_probabilities, loss_states, state_probabilities):
        if (not 0 < pd < 1 or not losses or len(losses) != len(recovery_probs)
                or any(not isfinite(x) or x < 0 for x in (*losses, *recovery_probs))
                or any(a > b for a, b in zip(losses, losses[1:]))
                or abs(sum(recovery_probs) - 1) > 1e-14):
            raise ValueError("invalid tranche constituent loss-state distribution")
        threshold = [inv(pd)]
        cumulative = 0.
        for weight in recovery_probs[:-1]:
            cumulative += weight
            tail = pd * (1 - cumulative)
            threshold.append(inv(tail) if tail > eps2 else float("-inf"))
        thresholds.append(threshold)

    limit = model.detachment_amount
    count = model.buckets
    width = limit / count
    step = (model.factor_max - model.factor_min) / model.steps
    factor = model.factor_min + step / 2
    loading = sqrt(model.correlation)
    residual = sqrt(1. - loading * loading)
    mass = [0.] * count
    locations = [0.] * count
    for _ in range(model.steps):
        weight = density(factor) * step
        current = {1: (1., 0.)}
        for cuts, losses in zip(thresholds, loss_states):
            cprs = [cdf((threshold - loading * factor) / residual)
                    if isfinite(threshold) else 0. for threshold in cuts] + [0.]
            states = tuple((a - b, loss) for a, b, loss in zip(cprs, cprs[1:], losses)
                           if abs(a - b) > eps2 and loss > eps2)
            moved = {}
            for bucket, (p, moment) in sorted(current.items()):
                if abs(p) <= eps2:
                    continue
                default = 0.
                for prob, loss in states:
                    target = max(0, min(count + 1, floor((moment / p + loss) / width) + 1))
                    old_p, old_m = moved.get(target, (0., 0.))
                    moved[target] = old_p + p * prob, old_m + prob * (moment + p * loss)
                    default += prob
                old_p, old_m = moved.get(bucket, (0., 0.))
                moved[bucket] = old_p + p * (1. - default), old_m + moment * (1. - default)
            current = moved
        p0, m0 = current.get(0, (0., 0.))
        p1, m1 = current.get(1, (0., 0.))
        mass[0] += (p0 + p1) * weight
        if abs(p0 + p1) > eps2:
            locations[0] += (m0 + m1) / (p0 + p1) * weight
        for index in range(1, count):
            p, moment = current.get(index + 1, (0., 0.))
            mass[index] += p * weight
            # Empty conditional buckets retain their bucket midpoint rather
            # than contributing a zero centre to the factor integration.
            loc = moment / p if abs(p) > eps2 else ((index * width + (index + 1) * width) / 2)
            locations[index] += loc * weight
        factor += step
    expected = 0.
    for p, loc in zip(mass, locations):
        if loc > limit:
            break
        expected += p * loc
    expected += limit * (1 - sum(mass))
    if not isfinite(expected) or not 0 <= expected <= limit:
        raise ValueError("expected tranche loss is outside zero and detachment bounds")
    return expected
