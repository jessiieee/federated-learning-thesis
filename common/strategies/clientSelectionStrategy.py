"""CS strategy: CustomFedAvg with a profiling round and bucket + filler client selection.

    Starting with a profile round, every client participates and sends training time, number of samples and
    positive-class ratio.
    Then, training starts. Each bucket is filled with clients with similar training times (BucketManager). 
    ClientSelector picks a core bucket of clients, which is then filled with clients, called fillers, that 
    balance the class ratio. After every round the profiles are updated with measured times. 
    Clients that don't answer in time cont as slow 
    (round timeout) and clients who crashed `max_failures` times in a row is
    excluded from selection.
"""

from collections.abc import Callable, Iterable
from logging import INFO, WARNING
import time

import numpy as np
import pandas as pd
import wandb
from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.common import log
from flwr.common.constant import ErrorCode
from flwr.serverapp import Grid
from flwr.serverapp.strategy import Result

from common.bucketing import ClientProfile
from common.clientSelector import ClientSelector
from common.strategies.customFedAvg import CustomFedAvg

# Error codes for clients that ran and crashed
FAIL_CODES = {ErrorCode.LOAD_CLIENT_APP_EXCEPTION, ErrorCode.CLIENT_APP_RAISED_EXCEPTION,
              ErrorCode.INVALID_FAB, ErrorCode.CLIENT_APP_CRASHED}


class ClientSelectionStrategy(CustomFedAvg):
    """CustomFedAvg with profiling + bucket + filler client selection."""

    strategy_name = "cs"

    def __init__(
        self,
        lam: float = 2.0,
        beta: float = 1.0,
        min_share: float = 0.25,
        min_size_at_least_m: bool = True,
        window: float = 0.25,
        time_tol: float = 0.5,
        passes: int = 5,
        regroup_margin: float = 0.02,
        min_gap: int = 5,
        ema: float = 0.3,
        use_refine: bool = True,
        eps: float = 0.02,
        tol: float = 0.15,
        core_frac: float = 0.5,
        pool_factor: float = 3.0,
        profiling_timeout: float | None = None, 
        max_failures: int = 2,
        time_key: str = "train-time",
        class_ratio_key: str = "class-ratio",
        penalize_missing: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.bucket_kwargs = dict(
            lam=lam, beta=beta, min_share=min_share, min_size_at_least_m=min_size_at_least_m,
            window=window, time_tol=time_tol, passes=passes, regroup_margin=regroup_margin,
            min_gap=min_gap, ema=ema, use_refine=use_refine,
        )
        self.sel_kwargs = dict(eps=eps, tol=tol, core_frac=core_frac, pool_factor=pool_factor)
        self.profiling_timeout = profiling_timeout
        self.max_failures = max_failures
        self.time_key = time_key
        self.class_ratio_key = class_ratio_key
        self.penalize_missing = penalize_missing

        self.manager: ClientSelector | None = None
        self._round_timeout: float = self.timeout
        self._selected_bucket: dict = {}
        self._profiling_log: dict | None = None
        self._warned: set[str] = set()
        self._fail_streak: dict[int, int] = {}
        self._failed_now: set[int] = set()

    # ------------------------------------------------------------------
    # helper methods
    # ------------------------------------------------------------------
    def _warn_once(self, key: str, text: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            log(WARNING, text)

    @staticmethod
    def _metric_record(msg: Message) -> MetricRecord | dict:
        for value in msg.content.values():
            if isinstance(value, MetricRecord):
                return value
        return {}

    def _build_train_messages(self, node_ids, arrays, config, server_round, delays,  message_type: str = MessageType.TRAIN) -> list[Message]:
        messages = []
        for node_id in node_ids:
            client_config = ConfigRecord(dict(config))
            client_config["server-round"] = server_round
            client_config["delay-seconds"] = delays[node_id]["delay"]
            client_config["delay-interval"] = delays[node_id]["interval"]
            record = RecordDict({self.arrayrecord_key: arrays, self.configrecord_key: client_config})
            messages.extend(self._construct_messages(record, [node_id], message_type))
        return messages

    def _reports_from_replies(self, replies, delays) -> dict[int, dict]:
        """node_id -> {"time", "num_samples", "class_ratio"} from successful train replies. remembers which nodes crashed (self._failed_now)."""
        replies = list(replies)
        self._failed_now = {msg.metadata.src_node_id for msg in replies
                            if msg.has_error() and msg.error.code in FAIL_CODES}
        reports = {}
        for msg in replies:
            if msg.has_error() or not msg.has_content():
                continue
            nid = msg.metadata.src_node_id
            metrics = self._metric_record(msg)

            t = metrics.get(self.time_key)
            if t is None:
                self._warn_once("time", f"Train replies have no '{self.time_key}' metric; "
                                        "using the simulated delay as client time.")
                t = delays.get(nid, {}).get("delay", 0.0)

            ratio = metrics.get(self.class_ratio_key)
            if ratio is None:
                self._warn_once("ratio", f"Train replies have no '{self.class_ratio_key}' metric; "
                                         "class balance cannot be used for bucketing.")

            reports[nid] = {
                "time": float(t),
                "num_samples": metrics.get(self.weighted_by_key),
                "class_ratio": None if ratio is None else float(ratio),
            }
        return reports

    def _register_failures(self, selected, server_round) -> list[int]:
        """Count crashes in a row, exclude a node after max_failures. Returns the nodes that crashed."""
        failed = [nid for nid in selected if nid in self._failed_now]
        for nid in selected:
            self._fail_streak[nid] = self._fail_streak.get(nid, 0) + 1 if nid in self._failed_now else 0
        for nid in failed:
            if self._fail_streak[nid] >= self.max_failures and nid not in self.manager.excluded:
                self.manager.exclude(nid)
                log(WARNING, "Round %s: node %s (partition %s) failed %s times in a row, excluded from selection",
                    server_round, nid, self._client_idx.get(nid, -1), self._fail_streak[nid])
        return failed

    # ------------------------------------------------------------------
    # profiling round
    # ------------------------------------------------------------------
    def profile_clients(self, grid: Grid, arrays: ArrayRecord, train_config: ConfigRecord,
                        timeout: float) -> None:
        log(INFO, "")
        log(INFO, "[PROFILING ROUND]")

        _, all_nodes = self.reproducible_sample_nodes(grid, self.min_available_nodes, 1, 0)
        self.discover_partitions(grid, timeout)
        delays = self.simulate_stragglers(all_nodes, self.size_intervals, self.max_delay, server_round=0)

        config = ConfigRecord(dict(train_config))
        config["round-timeout-seconds"] = timeout
        messages = self._build_train_messages(all_nodes, arrays, config, 0, delays, message_type=MessageType.QUERY)

        t0 = time.time()
        replies = list(grid.send_and_receive(messages=messages, timeout=timeout))
        duration = time.time() - t0

        reports = self._reports_from_replies(replies, delays)
        if not reports:
            raise RuntimeError("Profiling round: no client replied. Increase profiling_timeout.")

        samples = [r["num_samples"] for r in reports.values() if r["num_samples"] is not None]
        default_samples = int(np.median(samples)) if samples else 1
        ratios = [(r["num_samples"] or default_samples, r["class_ratio"])
                  for r in reports.values() if r["class_ratio"] is not None]
        default_ratio = (sum(n * p for n, p in ratios) / sum(n for n, _ in ratios)) if ratios else 0.5

        missing = [nid for nid in all_nodes if nid not in reports]
        profiles = {}
        for nid in all_nodes:
            r = reports.get(nid)
            if r is None:
                profiles[nid] = ClientProfile(cid=nid, time=timeout,
                                              num_samples=default_samples, class_ratio=default_ratio)
            else:
                profiles[nid] = ClientProfile(
                    cid=nid, time=r["time"],
                    num_samples=int(r["num_samples"]) if r["num_samples"] is not None else default_samples,
                    class_ratio=r["class_ratio"] if r["class_ratio"] is not None else default_ratio,
                )

        ok_times = [p.time for c, p in profiles.items() if c not in self._failed_now and p.time < timeout]
        for nid in self._failed_now:
            if nid in profiles and ok_times:
                profiles[nid].time = float(np.median(ok_times))

        part_clients = max(int(len(all_nodes) * self.fraction_train), self.min_train_nodes)
        self.manager = ClientSelector(part_clients, **self.bucket_kwargs, **self.sel_kwargs, seed=self.seed)
        self.manager.initialize(profiles, server_round=0)
        self._register_failures(list(profiles), 0)

        log(INFO, "Profiling: %s/%s nodes replied in %.2fs (%s crashed), %s clients per round, "
                  "%s core buckets (sizes %s)", len(reports), len(all_nodes), duration, len(self._failed_now),
            part_clients, len(self.manager.buckets), [len(b) for b in self.manager.buckets])
        if missing:
            log(WARNING, "Profiling: %s nodes did not reply, profiled with time=%.1fs (crashed: median time)",
                len(missing), timeout)

        bucket_of = {c: k for k, b in enumerate(self.manager.buckets) for c in b}
        self._profiling_log = {
            "metrics": {
                "round": 0,
                "time/profiling_seconds": duration,
                "profiling/replied": len(reports),
                "profiling/missing": len(missing),
                "profiling/failed": len(self._failed_now),
                **self.manager.stats(),
            },
            "rows": [[str(nid), self._client_idx.get(nid, -1), p.time, p.num_samples, p.class_ratio,
                      bucket_of.get(nid, -1)]
                     for nid, p in sorted(profiles.items(), key=lambda kv: self._client_idx.get(kv[0], -1))],
        }

    def _flush_profiling_log(self) -> None:
        if self._profiling_log is None or wandb.run is None:
            return
        wandb.config.update({"strategy": self.strategy_name, "part_clients": self.manager.m,
                             "profiling_timeout": self.profiling_timeout, "max_failures": self.max_failures,
                             **self.bucket_kwargs, **self.sel_kwargs},
                            allow_val_change=True)
        columns = ["node_id", "partition_id", "time", "num_samples", "class_ratio", "bucket"]
        table = wandb.Table(columns=columns, data=self._profiling_log["rows"])
        wandb.log({**self._profiling_log["metrics"], "profiling/clients": table})
        self._record(self._profiling_log["metrics"])
        self._save_profiling(columns, self._profiling_log["rows"])
        self._profiling_log = None

    def _save_profiling(self, columns: list[str], rows: list) -> None:
        if self.results_dir is None:
            return
        try:
            self.results_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows, columns=columns).to_csv(self.results_dir / "profiling.csv", index=False)
        except Exception as e:
            log(WARNING, "Saving profiling.csv failed: %s", e)

    # ------------------------------------------------------------------
    # selection
    # ------------------------------------------------------------------
    def configure_train(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord,
                        grid: Grid) -> Iterable[Message]:
        if self.fraction_train == 0.0:
            return []
        if self.manager is None:
            self._warn_once("noprof", "ClientSelection: no profiling done, using random sampling.")
            return super().configure_train(server_round, arrays, config, grid)

        self._flush_profiling_log()
        self._round_timeout = float(config.get("round-timeout-seconds", self.timeout))

        connected = set(grid.get_node_ids())

        prev = self._history.get(server_round - 1, {})
        if "time/round_seconds" in prev and "bucket/observed_max_time_seconds" in prev:
            self.manager.observe_overhead(prev["time/round_seconds"] - prev["bucket/observed_max_time_seconds"])

        k, nodes = self.manager.select()
        node_ids = [n for n in nodes if n in connected]
        if len(node_ids) < len(nodes):
            log(WARNING, "Bucket %s: %s of %s nodes are not connected", k, len(nodes) - len(node_ids), len(nodes))
        if not node_ids:
            log(WARNING, "Bucket %s has no connected nodes, using random sampling.", k)
            return super().configure_train(server_round, arrays, config, grid)

        est_time = max(self.manager.profiles[c].time for c in node_ids)
        log(INFO, "configure_train: bucket %s with %s nodes (est. time %.2fs)", k, len(node_ids), est_time)

        delays = self.simulate_stragglers(node_ids, self.size_intervals, self.max_delay, server_round)
        active = self.simulate_dropout(node_ids, server_round)
        self.apply_dropouts(delays, active, self._round_timeout)

        self.last_round_simulation = {
            "selected_ids": list(node_ids), "delays": delays, "active": active,
            "clients": self.client_rows(node_ids, delays, active, bucket=k),
        }
        self._selected_bucket = {"bucket": k, "est_time": est_time}

        selection_metrics = {
            "round": server_round,
            "bucket/selected": k,
            "bucket/selected_size": len(node_ids),
            "bucket/est_time_seconds": est_time,
            "bucket/selected_share": self.manager.last_share,
            "bucket/mean_profile_age": self.manager.mean_age(node_ids, server_round),
            "clients/unique_trained": sum(1 for v in self.manager.counts.values() if v > 0),
            "clients/samples_seen_share": (
                sum(p.num_samples for c, p in self.manager.profiles.items() if self.manager.counts.get(c, 0) > 0)
                / max(1, sum(p.num_samples for p in self.manager.profiles.values()))),
            **self.manager.stats(),
        }
        wandb.log(selection_metrics)
        self._record(selection_metrics)
        return self._build_train_messages(node_ids, arrays, config, server_round, delays)

    # ------------------------------------------------------------------
    # profile update after each round
    # ------------------------------------------------------------------
    def aggregate_train(self, server_round: int, replies: Iterable[Message]
                        ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        replies = list(replies)
        if self.manager is not None:
            self._update_buckets(server_round, replies)
        return super().aggregate_train(server_round, replies)

    def _update_buckets(self, server_round: int, replies: list[Message]) -> None:
        sim = self.last_round_simulation
        selected = sim.get("selected_ids", [])
        reports = self._reports_from_replies(replies, sim.get("delays", {}))
        observed = [r["time"] for r in reports.values()]
        for r in reports.values():
            r.pop("num_samples", None)

        failed = self._register_failures(selected, server_round)
        missing = [nid for nid in selected if nid not in reports and nid not in self._failed_now]
        if self.penalize_missing:
            for nid in missing:
                reports[nid] = {"time": self._round_timeout}

        self.manager.update(server_round, reports)
        regroup = self.manager.try_regroup(server_round)
        if regroup.get("regrouped"):
            log(INFO, "Regrouped clients: cost/client %.4f -> %.4f", regroup["cost_current"], regroup["cost_candidate"])

        last = self.manager.last
        metrics = {
            "round": server_round,
            "bucket/missing_replies": len(missing),
            "bucket/regroup_checked": int(regroup.get("checked", False)),
            "bucket/regrouped": int(regroup.get("regrouped", False)),
            "sel/failed_replies": len(failed),
            "sel/deviation": last.get("deviation", float("nan")),
            "sel/deadline_extensions": last.get("extensions", 0),
        }
        if observed:
            metrics["bucket/observed_max_time_seconds"] = max(observed)
            metrics["bucket/est_error_seconds"] = max(observed) - self._selected_bucket.get("est_time", 0.0)
        if regroup.get("checked"):
            metrics["bucket/regroup_cost_current"] = regroup["cost_current"]
            metrics["bucket/regroup_cost_candidate"] = regroup["cost_candidate"]
        wandb.log(metrics)
        self._record(metrics)

    # ------------------------------------------------------------------
    # start: same loop as in CustomFedAvg but with a profiling round
    # ------------------------------------------------------------------
    def start(
        self,
        grid: Grid,
        initial_arrays: ArrayRecord,
        num_rounds: int = 3,
        timeout: float = 14,
        model: str = "",
        iid: bool = True,
        total_clients: int = 40,
        train_config: ConfigRecord | None = None,
        first_round_timeout: float = 60,
        evaluate_config: ConfigRecord | None = None,
        evaluate_fn: Callable[[int, ArrayRecord], MetricRecord | None] | None = None,
        dirichlet_alpha: float | None = None,
        experiment: str = "",
    ) -> Result:
        self.timeout = timeout
        train_config = ConfigRecord() if train_config is None else train_config
        if self.profiling_timeout is None:
            self.profiling_timeout = first_round_timeout

        self.profile_clients(grid, initial_arrays, train_config, self.profiling_timeout)

        # Clients are warm after profiling, so round 1 uses the normal timeout.
        return super().start(
            grid=grid, initial_arrays=initial_arrays, num_rounds=num_rounds, timeout=timeout,
            model=model, iid=iid, total_clients=total_clients, train_config=train_config,
            first_round_timeout=timeout, evaluate_config=evaluate_config, evaluate_fn=evaluate_fn,
            dirichlet_alpha=dirichlet_alpha, experiment=experiment,
        )
