"""Select same-class image pairs from frozen-teacher and current SAF scores."""

from dataclasses import dataclass
from itertools import product
import math


@dataclass(frozen=True)
class ScoredImage:
    index: int
    patch: float
    relation: float
    teacher: float
    student: float


def image_pair_pools(normal, anomaly, *, teacher_margin, shortlist):
    if any(not all(math.isfinite(v) for v in (row.patch, row.relation, row.teacher, row.student))
           for row in (*normal, *anomaly)):
        raise ValueError('Non-finite score in SAF image mining')

    def gap(pair):
        return pair[1].student - pair[0].student

    # A small gap pairs a high-scoring normal with a low-scoring anomaly.
    ordered = sorted(product(normal, anomaly), key=lambda pair: (gap(pair), pair[0].index, pair[1].index))
    reversed_pairs, low_margin = [], []
    for pair in ordered:
        before = pair[1].teacher - pair[0].teacher
        pool = reversed_pairs if before >= teacher_margin and gap(pair) <= 0 else low_margin
        pool.append(pair)
    return {'reversed': reversed_pairs[:shortlist], 'low_margin': low_margin[:shortlist]}, len(reversed_pairs)


def sample_image_pair(pools, rng):
    # Keep both kinds of difficult pair in circulation when a class has reversals.
    kind = rng.choice([kind for kind, pairs in pools.items() if pairs])
    return kind, rng.choice(pools[kind])
