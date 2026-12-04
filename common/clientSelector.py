"""

Implementation of client selection of CS strategy.

Every round a bucket is selected and the remaining free slots in the bucket are
filled with additional clients (borrowed from the other buckets).
Selection: the bucket whose clients are the most owed are chosen (deficit round robin).
Clients that do not slow the round down are added, chosen in a way that rounds sample-weighted
positive class ratio is within "eps" of the global ratio. The rounds deadline (time of the slowest client)
is only extended if necessary.

Clients have deficits: credit earned so far minus the rounds that were actually trained. Each client earns
a credit (bucket's share) every round.
"""
import math
import random

import numpy as np

from common.bucketManager import BucketManager


# ----------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------

# distributes round participation credits to bucket shares, each client's credit it limited to at most one round.
def capped_credits(weights: dict, total: float) -> dict:
    credit, free = {}, dict(weights)
    remaining = min(float(total), float(len(weights)))
    while free:
        s = sum(free.values())
        scaled = {c: remaining * w / s for c, w in free.items()}
        over = [c for c, v in scaled.items() if v > 1.0]
        if not over:
            credit.update(scaled)
            break
        for c in over:
            credit[c] = 1.0
            remaining -= 1.0
            free.pop(c)
    return credit


# Add clients from "candidates" to "fixed" (bucket), so that the sample weighted positive class ratio is as close
# to "target" as possible. Client assigned in initial bucketing are fixed and never removed.
def balanced_fill(fixed, candidates, n, p, target, size):
    S = list(fixed)
    sn = sum(n[c] for c in S)
    snp = sum(n[c] * p[c] for c in S)

    def dev(a, b):
        return abs(b / a - target) if a > 0 else float("inf")

    cand = [c for c in candidates if c not in set(S)]
    while len(S) < size and cand:
        best_i, best_v = 0, float("inf")
        for i, c in enumerate(cand):
            v = dev(sn + n[c], snp + n[c] * p[c])
            if v < best_v - 1e-12:
                best_i, best_v = i, v
        c = cand.pop(best_i)
        S.append(c)
        sn += n[c]
        snp += n[c] * p[c]

    # pairwise swaps (a in S but not fixed) <-> (b in cand), first improvement, until no gain
    k = len(fixed)
    improved = True
    while improved and cand:
        improved = False
        cur = dev(sn, snp)
        for ia in range(k, len(S)):
            a = S[ia]
            for ib, b in enumerate(cand):
                nn, nnp = sn - n[a] + n[b], snp - n[a] * p[a] + n[b] * p[b]
                if dev(nn, nnp) < cur - 1e-12:
                    S[ia], cand[ib] = b, a
                    sn, snp = nn, nnp
                    improved = True
                    break
            if improved:
                break
    return S, dev(sn, snp)


# ----------------------------------------------------------------------------------------
# bucket + fillers
# ----------------------------------------------------------------------------------------
class ClientSelector(BucketManager):
    """Picks the clients of each round: bucket (from BucketManager) + fillers.

    BucketManager keeps the profiles and core buckets. This class adds the
    per-round choice. Used by ClientSelectionStrategy.
    """

    def __init__(self, part_clients, core_frac=0.5, eps=0.02, beta=1.0, tol=0.15, slack=0.25, pool_factor=3,
                 ema=0.3, jump_rel=0.5, jump_abs=1.0, overhead_prior=1.0, extend=True, seed=0,
                 owed_limit=1.0, over_limit=1.0, must_share=0.5, lam=5.0, min_share=0.25, window=0.25,
                 min_size_at_least_m=True, time_tol=0.5, passes=5, regroup_margin=0.02, min_gap=5,
                 use_refine=True):
        core = max(1, int(round(core_frac * part_clients)))
        super().__init__(part_clients=core, lam=lam, beta=beta, min_share=min_share, window=window,
                         min_size_at_least_m=min_size_at_least_m, time_tol=time_tol, passes=passes,
                         drop_penalty=None, regroup_margin=regroup_margin, min_gap=min_gap, ema=ema,
                         use_refine=use_refine, jump_rel=jump_rel, jump_abs=jump_abs,
                         overhead_prior=overhead_prior)
        self.core_size = core
        self.round_size = int(part_clients)
        self.eps = eps
        self.tol, self.slack = tol, slack
        self.pool_factor = pool_factor
        self.extend = extend
        self.owed_limit = owed_limit
        self.over_limit = over_limit
        self.must_share = must_share
        self.rng = random.Random(seed)
        self.counts: dict = {}
        self.deficit: dict = {}
        self.excluded: set = set()
        self.last_share = 0.0
        self.last = {}

    def initialize(self, profiles, server_round=0):
        cost = super().initialize(profiles, server_round)
        self.deficit = {c: 0.0 for c in self.profiles}
        return cost

    def _target(self):
        ids = list(self.profiles)
        n = sum(self.profiles[c].num_samples for c in ids)
        return sum(self.profiles[c].num_samples * self.profiles[c].class_ratio for c in ids) / n

    def _np(self):
        return ({c: float(pr.num_samples) for c, pr in self.profiles.items()},
                {c: float(pr.class_ratio) for c, pr in self.profiles.items()})

    def active_ids(self):
        return [c for c in sorted(self.profiles) if c not in self.excluded]

    def deadline_of(self, t):
        return t * (1.0 + self.tol) + self.slack


    # Fill "fixed" with clients of "others" that fit the deadline. The deadline starts at D0 and is raised to the enxt
    # client's deadline if too few clients fir ot the class ratio is off by more than one eps.
    def _fill_with_deadline(self, fixed, others, D0, size):

        n, p = self._np()
        target = self._target()
        K = max(int(math.ceil(self.pool_factor * self.round_size)), self.round_size)
        need = size - len(fixed)
        max_must = int(math.ceil(self.must_share * need))
        later = sorted({self.deadline_of(self.profiles[c].time) for c in others})
        deadlines = [D0] + [d for d in later if d > D0] + [float("inf")]
        best, ext = None, 0
        for D in deadlines:
            pool = [c for c in others if self.profiles[c].time <= D] 
            if len(pool) < need and D != float("inf"):
                continue                       # too few clients fit -> extend 
            
            owed = [c for c in pool if self.deficit.get(c, 0.0) >= self.owed_limit][:max_must]
            for j in range(len(owed), -1, -1):
                must = owed[:j]
                rest = [c for c in pool if c not in set(must)]
                # over-served clients (deficit < -over_limit) only as a last resort
                cand = [c for c in rest if self.deficit.get(c, 0.0) > -self.over_limit][:K]
                if len(cand) < need - len(must):
                    cand += [c for c in rest if c not in set(cand)]
                S, dev = balanced_fill(list(fixed) + must, cand, n, p, target, size)
                if best is None or dev < best[1] - 1e-12:
                    best = (S, dev, D, ext)
                if dev <= self.eps:
                    return S, dev, D, ext
            if not self.extend:
                return best
            ext += 1
        return best

    # Update participation counts and deficits for the selected clients.
    def _pay(self, nodes):
        for c in nodes:
            self.counts[c] = self.counts.get(c, 0) + 1
            self.deficit[c] = self.deficit.get(c, 0.0) - 1.0

    # Select a bucket based on client deficits, then fill the round.
    def select(self):
        ids = set(self.active_ids())
        m = min(self.round_size, len(ids))
        share = self.shares()
        live = [[c for c in b if c in ids] for b in self.buckets]

        credit = capped_credits({c: share[k] for k, b in enumerate(live) for c in b}, m)
        for c, v in credit.items():
            self.deficit[c] = self.deficit.get(c, 0.0) + v

        priority = np.array([max(self.deficit[c] for c in b) if b else -np.inf for b in live])
        k = int(priority.argmax())
        core = live[k][:m]
        tie = {c: self.rng.random() for c in sorted(ids)}
        others = sorted((c for c in ids if c not in set(core)), key=lambda c: (-self.deficit[c], tie[c]))
        D0 = self.deadline_of(max(self.profiles[c].time for c in core))
        S, dev, D, ext = self._fill_with_deadline(core, others, D0, m)
        self._pay(S)
        self.last_share = float(share[k])
        self.last = {"bucket": k, "core": list(core), "deviation": dev, "deadline": D, "extensions": ext,
                     "est_time": max(self.profiles[c].time for c in S)}
        return k, S

    # Client that fails repeatedly, never selected again.
    def exclude(self, nid):
        self.excluded.add(nid)
        self.deficit.pop(nid, None)

    def stats(self):
        ids = self.active_ids()
        cnt = np.array([self.counts.get(c, 0) for c in ids], float)
        d = np.array([self.deficit.get(c, 0.0) for c in ids], float)
        return {
            **super().stats(),
            "sel/round_size": self.round_size,
            "sel/eps": self.eps,
            "sel/last_deviation": self.last.get("deviation", float("nan")),
            "sel/last_deadline_seconds": self.last.get("deadline", float("nan")),
            "sel/last_extensions": self.last.get("extensions", 0),
            "sel/excluded_clients": len(self.excluded),
            "sel/deficit_min": float(d.min()) if len(d) else 0.0,
            "sel/deficit_max": float(d.max()) if len(d) else 0.0,
            "sel/participation_cv": float(cnt.std() / cnt.mean()) if cnt.sum() > 0 else 0.0,
            "sel/overhead_seconds": self.overhead(),
            "sel/core_size": self.core_size,
        }
