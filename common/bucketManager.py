"""Core buckets of the CS strategy

Manages client profiling and bucketing.

Clients are grouped and based on their training times and class distributions using
dynamic programming and local search. The BucketManager tracks client performance 
over time, periodically updates the bucket assignments, and allocates round participation
shares based on estimated bucket execution costs.
"""
import math
import numpy as np

from common.bucketing import ClientProfile, bucketize, refine, total_cost, bucket_stats

class BucketManager:
    def __init__(
        self,
        part_clients: int,
        lam: float = 2.0,
        beta: float = 1.0,
        min_share: float = 0.25,
        window: float = 0.25, 
        min_size_at_least_m: bool = True, 
        time_tol: float = 0.2,
        passes: int = 5,
        drop_penalty=None,
        regroup_margin: float = 0.02,
        min_gap: int = 5,
        ema: float = 0.3,
        use_refine: bool = True,
        jump_rel: float = 0.5,
        jump_abs: float = 1.0,
        overhead_prior: float = 1.0,
    ):
        if not 0.0 <= min_share <= 1.0:
            raise ValueError(f"min_share must be in [0, 1], got {min_share}")
        self.m, self.lam, self.window = part_clients, lam, window
        self.beta, self.min_share, self.min_size_at_least_m = beta, min_share, min_size_at_least_m
        self.time_tol, self.passes, self.drop_penalty = time_tol, passes, drop_penalty
        self.regroup_margin, self.min_gap, self.ema = regroup_margin, min_gap, ema
        self.use_refine = use_refine
        self.jump_rel, self.jump_abs = jump_rel, jump_abs
        self.overhead_prior = overhead_prior

        self.profiles: dict[int, ClientProfile] = {}
        self.buckets: list[list[int]] | None = None
        self.dropped: list[int] = []
        self.overheads: list[float] = []
        self.last_seen: dict[int, int] = {}
        self.last_group_round = 0
        self.force_regroup = False


    # determines feasible bucket sizes around the target number of clients, bounds are relaxed
    # if needed, to ensure all clients can be assigned
    def get_window(self, num_clients):
        low = 1.0 if self.min_size_at_least_m else 1 - self.window
        m_min = max(1, math.floor(round(self.m * low, 9)))
        m_max = max(m_min, math.ceil(round(self.m * (1 + self.window), 9)))
        m_min, m_max = min(m_min, num_clients), min(m_max, num_clients)

        while not any(k * m_min <= num_clients <= k * m_max for k in range(1, num_clients // m_min + 1)):
            m_min, m_max = max(1, m_min - 1), m_max + 1
        return m_min, m_max

    # convert client profiles into sorted numpy arrays and compute the global sample-weighted positive class ratio.
    @staticmethod
    def get_arrays(profiles):

        cids = sorted(profiles)
        times = np.maximum(np.array([profiles[c].time for c in cids], float), 1e-6)
        num_samples = np.array([profiles[c].num_samples for c in cids], float)
        positive_class_ratio = np.array([profiles[c].class_ratio for c in cids], float)
        target = float((num_samples * positive_class_ratio).sum() / num_samples.sum())

        return cids, times, num_samples, positive_class_ratio, target


    # creates initial client partitions using the bucketing logic (dynamic programming and local search)
    def group_clients(self, profiles):

        cids, times, num_samples, positive_ratio, target = self.get_arrays(profiles)
        m_min, m_max = self.get_window(len(cids))

        buckets, dropped = bucketize(times, num_samples, positive_ratio, m_min, m_max, self.lam, target,
                               self.drop_penalty, verbose=False)
        if self.use_refine:
            buckets = refine(buckets, times, num_samples, positive_ratio, m_min, m_max, self.lam, target,
                       self.time_tol, self.passes, verbose=False)

        all_buckets = [[cids[i] for i in b] for b in buckets]
        grouped = max(1, len(cids) - len(dropped))
        cost_per_client = total_cost(buckets, times, num_samples, positive_ratio, self.lam, target) / grouped
        return all_buckets, [cids[i] for i in dropped], cost_per_client


    def as_indices(self):
        cids, times, num_samples, positive_ratio, target = self.get_arrays(self.profiles)
        pos = {c: i for i, c in enumerate(cids)}
        return [[pos[c] for c in b] for b in self.buckets], times, num_samples, positive_ratio, target

    # initialize client profiles and create initial buckets.
    def initialize(self, profiles, server_round=1):
        self.profiles = {
            client: ClientProfile(cid=client, time=float(profile.time), num_samples=int(profile.num_samples),
                             class_ratio=float(profile.class_ratio))
            for client, profile in profiles.items()
        }
        self.buckets, self.dropped, cost_pc = self.group_clients(self.profiles)
        self.last_group_round = server_round
        self.last_seen = {c: server_round for c in self.profiles}
        return cost_pc

    def current_cost(self):
        buckets, times, num_samples, positive_ratio, target = self.as_indices()
        grouped = max(1, sum(len(b) for b in buckets))
        return total_cost(buckets, times, num_samples, positive_ratio, self.lam, target) / grouped


    # Recompute bucket assignments when the minimum regrouping interval has elapsed or a change in client training time is detected.
    def try_regroup(self, server_round):
        if self.buckets is None:
            return {"checked": False}
        forced = self.force_regroup
        self.force_regroup = False
        if server_round - self.last_group_round < self.min_gap and not forced:
            return {"checked": False}

        current = self.current_cost()
        cand, dropped, new = self.group_clients(self.profiles)
        switch = (current - new) > self.regroup_margin
        if switch:
            self.buckets, self.dropped, self.last_group_round = cand, dropped, server_round
        return {"checked": True, "cost_current": current, "cost_candidate": new,
                "regrouped": bool(switch)}


    # fixed time of a round that does not depend on the bucket 
    def observe_overhead(self, seconds):
        if seconds is not None and np.isfinite(seconds) and seconds >= 0:
            self.overheads.append(float(seconds))

    def overhead(self):
        return float(np.median(self.overheads)) if self.overheads else float(self.overhead_prior)

    def bucket_times(self):
        return np.array([max(self.profiles[c].time for c in b) for b in self.buckets])

    
    # Allocate participation shares across buckets based on estimated execution costs, while forcing a minimum share constraint.
    def shares(self):
        cost = np.maximum(self.bucket_times() + self.overhead(), 1e-6)
        raw = cost ** (-self.beta)
        num_buckets = len(raw)
        floor = self.min_share / num_buckets
        share = raw / raw.sum()
        fixed = np.zeros(num_buckets, dtype=bool)

        for _ in range(num_buckets):
            below = (share < floor - 1e-12) & ~fixed
            if not below.any():
                break
            fixed |= below
            share = np.where(fixed, floor, 0.0)
            free = ~fixed
            if free.any():
                share[free] = (1.0 - floor * fixed.sum()) * raw[free] / raw[free].sum()
        return share


    # Update client training time and class-distribution estimates using exponential moving averages (EMA).
    # large training time changes can trigger regrouping.
    def update(self, current_round, reports):
        w = self.ema
        for nid, r in reports.items():
            pr = self.profiles.get(nid)
            if pr is None:
                continue
            t = r.get("time")
            if t is not None:
                t = float(t)
                if self.jump_rel is not None and abs(t - pr.time) > max(self.jump_abs, self.jump_rel * pr.time):
                    pr.time = t
                    self.force_regroup = True
                else:
                    pr.time = (1 - w) * pr.time + w * t
            if r.get("class_ratio") is not None:
                pr.class_ratio = (1 - w) * pr.class_ratio + w * float(r["class_ratio"])
            self.last_seen[nid] = current_round

    def mean_age(self, nodes, current_round):
        return float(np.mean([current_round - self.last_seen.get(c, 0) for c in nodes])) if nodes else 0.0

    def stats(self):
        buckets, time, num_samples, positive_ratio, target = self.as_indices()
        rows = [bucket_stats(b, time, num_samples, positive_ratio, target) for b in buckets]
        share = self.shares()
        return {
            "bucket/share_min": float(share.min()),
            "bucket/share_max": float(share.max()),
            "bucket/expected_round_seconds": float((share * self.bucket_times()).sum() + self.overhead()),
            "bucket/overhead_seconds": self.overhead(),
            "bucket/num": len(buckets),
            "bucket/size_min": min(r[0] for r in rows),
            "bucket/size_max": max(r[0] for r in rows),
            "bucket/idle_mean": float(np.mean([r[2] for r in rows])),
            "bucket/imbalance_mean": float(np.mean([r[4] for r in rows])),
            "bucket/cost_per_client": self.current_cost(),
            "bucket/dropped_clients": len(self.dropped),
        }
