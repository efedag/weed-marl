"""Klasik görev dağılımı yöntemleri: sıralı açık artırma ve CBBA.

    from baselines.auction import make_policy

    env.reset(seed=0)
    policy = make_policy("cbba")
    policy.reset(env)
    while env.agents:
        env.step(policy.act())
"""

from baselines.auction.cbba import CBBAPolicy
from baselines.auction.common import IndependentNearestPolicy, TeamPolicy
from baselines.auction.sequential import SequentialAuctionPolicy

POLICIES = {
    policy.name: policy
    for policy in (IndependentNearestPolicy, SequentialAuctionPolicy, CBBAPolicy)
}


def make_policy(name: str, **params) -> TeamPolicy:
    if name not in POLICIES:
        raise ValueError(f"Bilinmeyen yöntem: {name!r}. Seçenekler: {sorted(POLICIES)}")
    return POLICIES[name](**params)


__all__ = [
    "CBBAPolicy",
    "IndependentNearestPolicy",
    "POLICIES",
    "SequentialAuctionPolicy",
    "TeamPolicy",
    "make_policy",
]
