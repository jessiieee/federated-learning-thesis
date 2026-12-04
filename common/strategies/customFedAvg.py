"""Custom FedAvg Strategy. 

Extends the original FedAvg Strategy with additional functionality for
tracking, system heterogeneity simulation, and reproducibility.

- W&B integration for tracking and metric visualization.
- Local logging of training and training metrics.
- Straggler and Dropout simulation.
- Customized and Logging client sampling.
- Based randomization on seeds for reproducible client selection and experiments. 

"""
from collections.abc import Callable, Iterable
from logging import INFO, WARNING
from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.common import log
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg, Result
from flwr.serverapp.strategy.strategy_utils import log_strategy_start_info, aggregate_arrayrecords, validate_message_reply_consistency
import wandb
import random
import time
import io
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from common.straggler import DelayConfig, client_delay, client_dropout

# Every run saves its results
RESULTS_ROOT = Path(__file__).resolve().parents[2] / "results" / "raw"

PROJECT_NAME = "FLOWER-Experiments-Thesis"

class CustomFedAvg(FedAvg):
    """Custom FedAvg strategy."""

    strategy_name = "default"

    def __init__(self, seed: int = 42, straggler_alpha: float = 0.0, max_delay: float = 0.0, size_intervals: int = 0, dropout_prob: float = 0.0,
                 jitter: float = 0.1, change_every: int = 0, change_share: float = 0.2, spike_prob: float = 0.0, **kwargs) -> None:

        super().__init__(**kwargs)
        self.seed = seed
        self.last_round_simulation = {}
        self.edges = np.linspace(0, max_delay, size_intervals) if size_intervals >= 2 and max_delay > 0 else None
        self.straggler_alpha = straggler_alpha
        self.max_delay = max_delay
        self.size_intervals = size_intervals
        self.dropout_prob = dropout_prob
        self.delay_cfg = DelayConfig(
            seed=seed, size_intervals=size_intervals, max_delay=max_delay,
            straggler_alpha=straggler_alpha, jitter=jitter, change_every=change_every,
            change_share=change_share, spike_prob=spike_prob, dropout_prob=dropout_prob
        )
        self._node_rank = {}
        self._client_idx: dict[int, int] = {}
        self.timeout = 3600
        self.dirichlet_alpha: float | None = None
        self.experiment: str = ""
        self._history: dict[int, dict] = defaultdict(dict)
        self.results_dir: Path | None = None

    # ------------------------------------------------------------------
    # local logging
    # ------------------------------------------------------------------
    def _record(self, metrics: dict) -> None:
        """Keep the metrics that were sent to W&B, grouped by round."""
        if "round" in metrics:
            self._history[int(metrics["round"])].update(metrics)

    def _save_results(self, client_columns: list[str], client_rows: list, config: dict) -> None:
        """Write metrics.csv, clients.csv and config.json for this run."""
        if self.results_dir is None:
            return
        try:
            self.results_dir.mkdir(parents=True, exist_ok=True)
            metrics = pd.DataFrame([self._history[r] for r in sorted(self._history)])
            metrics.to_csv(self.results_dir / "metrics.csv", index=False)
            pd.DataFrame(client_rows, columns=client_columns).to_csv(self.results_dir / "clients.csv", index=False)
            with (self.results_dir / "config.json").open("w") as f:
                json.dump(config, f, indent=2, default=str)
            log(INFO, "Results saved to %s", self.results_dir)
        except Exception as e:
            log(WARNING, "Saving results to %s failed: %s", self.results_dir, e)


    
    def discover_partitions(self, grid: Grid, timeout: float = 60.0) -> None:
        """Ask every connected node for its partition id (QUERY with query-type=partition-id)."""
        _, all_nodes = self.reproducible_sample_nodes(grid, self.min_available_nodes, 1, 0)
        unknown = [nid for nid in all_nodes if nid not in self._client_idx]
        if not unknown:
            return

        record = RecordDict({self.configrecord_key: ConfigRecord({"query-type": "partition-id"})})
        messages = self._construct_messages(record, unknown, MessageType.QUERY)
        replies = grid.send_and_receive(messages=messages, timeout=timeout)

        for msg in replies:
            if msg.has_error() or not msg.has_content():
                continue
            for value in msg.content.values():
                if isinstance(value, MetricRecord) and "partition-id" in value:
                    self._client_idx[msg.metadata.src_node_id] = int(value["partition-id"])
                    break

        missing = [nid for nid in unknown if nid not in self._client_idx]
        if missing:
            log(WARNING, "Partition discovery: %s of %s nodes did not report a partition id; "
                         "using their rank among connected nodes instead (not stable across runs).",
                len(missing), len(unknown))
            for nid in missing:
                self._client_idx[nid] = self._node_rank[nid]

        idx = list(self._client_idx.values())
        if len(set(idx)) != len(idx):
            log(WARNING, "Partition discovery: duplicate client indices %s", sorted(idx))
        log(INFO, "Partition discovery: %s/%s nodes reported their partition id",
            len(unknown) - len(missing), len(unknown))

    def client_idx(self, node_id: int) -> int:
        """Straggler index of a node (its partition id)."""
        if node_id not in self._client_idx:
            raise KeyError(f"Node {node_id} has no partition id; call discover_partitions() first.")
        return self._client_idx[node_id]

    @staticmethod
    def apply_dropouts(delays: dict, active: dict, round_timeout: float, margin: float = 5.0) -> None:
        """Dropped clients sleep past the round timeout, so they never answer in time."""
        for node_id, is_active in active.items():
            if not is_active:
                delays[node_id]["delay"] = float(round_timeout) + margin

    def client_rows(self, node_ids, delays, active, bucket: int = -1) -> dict[int, dict]:
        """Per-client record of this round's simulation, used for logging."""
        return {
            nid: {
                "node_id": str(nid),
                "partition_id": self._client_idx.get(nid, -1),
                "bucket": bucket,
                "delay": delays[nid]["delay"],
                "interval": delays[nid]["interval"],
                "active": bool(active[nid]),
            }
            for nid in node_ids
        }

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Configure the next round of federated training."""
        if self.fraction_train == 0.0:
            return []

        num_nodes = int(len(list(grid.get_node_ids())) * self.fraction_train)
        sample_size = max(num_nodes, self.min_train_nodes)
        node_ids, num_total =  self.reproducible_sample_nodes(grid, self.min_available_nodes, sample_size, server_round)

        log(INFO, "configure_train: Sampled %s nodes (out of %s)", len(node_ids), len(num_total))

        delays = self.simulate_stragglers(node_ids=node_ids, size_intervals=self.size_intervals, max_delay=self.max_delay, server_round=server_round)
        active = self.simulate_dropout(node_ids=node_ids, server_round=server_round)
        self.apply_dropouts(delays, active, float(config.get("round-timeout-seconds", self.timeout)))

        self.last_round_simulation = {
            "selected_ids": list(node_ids),
            "delays": delays,
            "active": active,
            "clients": self.client_rows(node_ids, delays, active),
        }

        messages = []

        for node_id in node_ids:
            client_config = ConfigRecord(dict(config))
            client_config["server-round"] = server_round
            client_config["delay-seconds"] = delays[node_id]["delay"]
            client_config["delay-interval"] = delays[node_id]["interval"]

            record = RecordDict({self.arrayrecord_key: arrays, self.configrecord_key: client_config,})

            messages.extend(
                self._construct_messages(record, [node_id], MessageType.TRAIN)
            )

        return messages

    def _check_and_log_replies(
        self, replies: Iterable[Message], is_train: bool, validate: bool = True
    ) -> tuple[list[Message], list[Message]]:
        
        if not replies:
            return [], []

        valid_replies: list[Message] = []
        error_replies: list[Message] = []
        for msg in replies:
            if msg.has_error():
                error_replies.append(msg)
            else:
                valid_replies.append(msg)

        log(INFO, "%s: Received %s results and %s failures", "aggregate_train" if is_train else "aggregate_evaluate", len(valid_replies), len(error_replies))

        for msg in error_replies:
            log(INFO, "\t> Received error in reply from node %d: %s", msg.metadata.src_node_id, msg.error.reason)

        if validate and valid_replies:
            validate_message_reply_consistency(
                replies=[msg.content for msg in valid_replies],
                weighted_by_key=self.weighted_by_key,
                check_arrayrecord=is_train,
            )

        return valid_replies, error_replies

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Aggregate ArrayRecords and MetricRecords in the received Messages."""
        valid_replies, _ = self._check_and_log_replies(replies, is_train=True)

        arrays, metrics = None, None
        if valid_replies:
            reply_contents = [msg.content for msg in valid_replies]

            # Aggregate ArrayRecords
            arrays = aggregate_arrayrecords(
                reply_contents,
                self.weighted_by_key,
            )

            # Aggregate MetricRecords
            metrics = self.train_metrics_aggr_fn(
                reply_contents,
                self.weighted_by_key,
            )
        return arrays, metrics

    def configure_evaluate(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Configure the next round of federated evaluation."""
        # Do not configure federated evaluation if fraction_evaluate is 0.
        if self.fraction_evaluate == 0.0:
            return []

        # Sample nodes
        num_nodes = int(len(list(grid.get_node_ids())) * self.fraction_evaluate)
        sample_size = max(num_nodes, self.min_evaluate_nodes)

        node_ids, num_total = self.reproducible_sample_nodes(grid, self.min_available_nodes, sample_size,
                                                             server_round, seed_offset=100_000)
        log(INFO, "configure_evaluate: Sampled %s nodes (out of %s)", len(node_ids), len(num_total))

        eval_config = ConfigRecord(dict(config))
        eval_config["server-round"] = server_round

        # Construct messages
        record = RecordDict(
            {self.arrayrecord_key: arrays, self.configrecord_key: eval_config}
        )
        return self._construct_messages(record, node_ids, MessageType.EVALUATE)

    def aggregate_evaluate(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> MetricRecord | None:
        """Aggregate MetricRecords in the received Messages."""
        valid_replies, _ = self._check_and_log_replies(replies, is_train=False)

        metrics = None
        if valid_replies:
            reply_contents = [msg.content for msg in valid_replies]

            # Aggregate MetricRecords
            metrics = self.evaluate_metrics_aggr_fn(
                reply_contents,
                self.weighted_by_key,
            )
        return metrics

    def simulate_stragglers(self, node_ids: list[int], size_intervals: int, max_delay: int, server_round: int) -> dict[int, dict[str, float | int]]:
        if size_intervals >= 2 and max_delay > 0:
            self.edges = np.linspace(0, max_delay, size_intervals)

        delays = {}

        for node_id in node_ids:
            delay = client_delay(self.delay_cfg, self.client_idx(node_id), server_round)
            delays[node_id] = {"delay": delay["delay"], "interval": delay["interval"]}

        return delays

    def simulate_dropout(self, node_ids: list[int], server_round: int) -> dict[int, bool]:
        return {
            node_id: not client_dropout(self.delay_cfg, self.client_idx(node_id), server_round)
            for node_id in node_ids
        }

    def reproducible_sample_nodes(
        self, grid: Grid, min_available_nodes: int, sample_size: int, server_round: int,
        seed_offset: int = 0,
    ) -> tuple[list[int], list[int]]:
        round_rng = random.Random(self.seed + seed_offset + server_round)

        min_available_nodes = max(min_available_nodes, sample_size)

        all_nodes = sorted(grid.get_node_ids())

        while len(all_nodes) < min_available_nodes:
            log(INFO, "Waiting for nodes to connect: %d connected (minimum required: %d).", len(all_nodes), min_available_nodes)
            time.sleep(1)
            all_nodes = sorted(grid.get_node_ids())

        self._node_rank = {nid: i for i, nid in enumerate(sorted(all_nodes))}
        return round_rng.sample(all_nodes, sample_size), all_nodes


    @staticmethod
    def _short_model(model):
        return {
            "Logistic Regression": "lr",
            "Multi Layer Perceptron": "mlp",
            "Support Vector Machine": "svm",
            "XGBoost": "xgboost"
        }[model]

    def name_suffix(self, iid):
        """'-<dirichlet alpha>' for non-iid runs, plus '-<experiment>' if set (e.g. '-0.6-straggler')."""
        suffix = "" if iid or self.dirichlet_alpha is None else f"-{float(self.dirichlet_alpha)}"
        return suffix + (f"-{self.experiment}" if self.experiment else "")

    def make_run_name(self, model, iid, fraction, seed):
        """e.g. 'lr-non-iid-0.1-10-0.6-straggler'."""
        data_type = "iid" if iid else "non-iid"
        return f"{self._short_model(model)}-{data_type}-{fraction}-{seed}{self.name_suffix(iid)}"

    def make_run_group_name(self, model, iid, fraction):
        """Run name without the seed, so one group holds the runs of all seeds."""
        data_type = "iid" if iid else "non-iid"
        return f"{self._short_model(model)}-{data_type}-{fraction}{self.name_suffix(iid)}"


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
        log(INFO, "Starting %s strategy:", self.__class__.__name__)
        self.dirichlet_alpha = dirichlet_alpha
        self.experiment = experiment
        log_strategy_start_info(
            num_rounds, initial_arrays, train_config, evaluate_config
        )
        self.summary()
        log(INFO, "")

        self.timeout = timeout
        # Initialize if None
        train_config = ConfigRecord() if train_config is None else train_config
        evaluate_config = ConfigRecord() if evaluate_config is None else evaluate_config
        result = Result()

        clients = int(total_clients * self.fraction_train)
        run_name = self.make_run_name(model, iid, self.fraction_train, self.seed)
        run_group = self.make_run_group_name(model, iid, self.fraction_train)
        run_config = {
            "model": model,
            "num_rounds": num_rounds,
            "clients": clients,
            "fraction_train": self.fraction_train,
            "iid": iid,
            "seed": self.seed,
            "dirichlet_alpha": None if iid else dirichlet_alpha,
            "experiment": experiment,
            **self.delay_cfg.to_dict(),
        }
        wandb.init(
            project=PROJECT_NAME,
            name=run_name,
            group=run_group,
            config=run_config)

        wandb.define_metric("round")
        wandb.define_metric("*", step_metric="round")

        self._history = defaultdict(dict)
        self.results_dir = RESULTS_ROOT / run_name
        (self.results_dir / "config.json").unlink(missing_ok=True)

        t_start = time.time()

        self.discover_partitions(grid, timeout=first_round_timeout)

        # Evaluate starting global parameters
        if evaluate_fn:
            res = evaluate_fn(0, initial_arrays)
            log(INFO, "Initial global evaluation results: %s", res)
            if res is not None:
                result.evaluate_metrics_serverapp[0] = res

                initial_metrics = {
                    "round": 0,
                    "global/loss": res.get("loss"),
                    "global/accuracy": res.get("accuracy"),
                    "global/precision": res.get("precision"),
                    "global/recall": res.get("recall"),
                    "global/f1": res.get("f1_score"),
                    "global/roc_auc": res.get("roc_auc"),
                }
                wandb.log(initial_metrics)
                self._record(initial_metrics)


        table_rows = []
        client_round_rows = []
        arrays = initial_arrays

        for current_round in range(1, num_rounds + 1):
            round_start = time.time()
            log(INFO, "")
            log(INFO, "[ROUND %s/%s]", current_round, num_rounds)

            # -----------------------------------------------------------------
            # --- TRAINING (CLIENTAPP-SIDE) -----------------------------------
            # -----------------------------------------------------------------

            # Call strategy to configure training round
            # Send messages and wait for replies
            round_timeout = (
                first_round_timeout
                if current_round == 1
                else timeout
            )

            round_config = ConfigRecord(dict(train_config))
            round_config["round-timeout-seconds"] = round_timeout

            self.last_round_simulation = {}
            train_start = time.time()
            train_replies = list(grid.send_and_receive(
                messages=self.configure_train(
                    current_round,
                    arrays,
                    round_config,
                    grid,
                ),
                timeout=round_timeout,
            ))

            train_duration = time.time() - train_start

            # -----------------------------------------------------------------
            # --- LOGGING STRAGGLER METRICS -----------------------------------
            # -----------------------------------------------------------------

            simulation = self.last_round_simulation
            selected_ids = simulation.get("selected_ids", [])
            delay_assignments = simulation.get("delays", {})
            active_assignments = simulation.get("active", {})

            replied = {}
            for reply in train_replies:
                if reply.has_content() and not reply.has_error():
                    metrics = next((v for v in reply.content.values() if isinstance(v, MetricRecord)), {})
                    replied[reply.metadata.src_node_id] = metrics.get("train-time", -1.0)
            for nid, info in simulation.get("clients", {}).items():
                client_round_rows.append([
                    current_round, info["node_id"], info["partition_id"], info["bucket"],
                    info["delay"], info["interval"], info["active"],
                    nid in replied, float(replied.get(nid, -1.0)),
                ])

            selected_count = len(selected_ids)
            dropout_count = sum(not is_active for is_active in active_assignments.values())

            assigned_delays = [item["delay"] for item in delay_assignments.values()]
            successful_replies = sum(reply.has_content() and not reply.has_error() for reply in train_replies)

            interval_counts = [sum(item["interval"] == interval for item in delay_assignments.values()) for interval in range(self.size_intervals)]
            max_delay = np.max(assigned_delays) if assigned_delays else 0.0

            row = ( [current_round] + interval_counts + [ max_delay, round_timeout, successful_replies, ])

            table_rows.append(row)

            wandb_metrics = {
                "round": current_round,
                "time/train_phase_seconds": train_duration,
                "clients/selected": selected_count,
                "clients/simulated_dropouts": dropout_count,
                "clients/simulated_dropout_rate": ( dropout_count / selected_count if selected_count else 0.0),
                "clients/successful_replies": successful_replies,
                "delays/mean_assigned_seconds": (float(np.mean(assigned_delays)) if assigned_delays else 0.0),
                "delays/max_assigned_seconds": (float(np.max(assigned_delays)) if assigned_delays else 0.0),
            }

            for interval in range(self.size_intervals):
                count = sum( item["interval"] == interval for item in delay_assignments.values())

                wandb_metrics[f"delays/interval_{interval}/clients"] = count
                wandb_metrics[f"delays/interval_{interval}/fraction"] = ( count / selected_count if selected_count else 0.0)

            wandb.log(wandb_metrics)
            self._record(wandb_metrics)
            # -----------------------------------------------------------------
            # --- END OF LOGGING STRAGGLER METRICS ----------------------------
            # -----------------------------------------------------------------
    
            # Aggregate train
            agg_arrays, agg_train_metrics = self.aggregate_train(
                current_round,
                train_replies,
            )

            if agg_arrays is not None:
                result.arrays = agg_arrays
                arrays = agg_arrays
            
            if agg_train_metrics is not None:
                log(INFO, "\t└──> Aggregated MetricRecord: %s", agg_train_metrics)
                result.train_metrics_clientapp[current_round] = agg_train_metrics

                train_metrics = {
                    "round": current_round,
                    "num-examples": agg_train_metrics.get("num-examples"),
                    "client/train_accuracy": agg_train_metrics.get("accuracy"),
                    "client/train_loss": agg_train_metrics.get("loss"),
                    "client/train_precision": agg_train_metrics.get("precision"),
                    "client/train_recall": agg_train_metrics.get("recall"),
                    "client/train_f1": agg_train_metrics.get("f1_score"),
                    "client/train_roc_auc": agg_train_metrics.get("auc"),
                }
                wandb.log(train_metrics)

                local = dict(train_metrics)
                local["client/train_num_examples"] = local.pop("num-examples")
                self._record(local)

            # -----------------------------------------------------------------
            # --- EVALUATION (CLIENTAPP-SIDE) ---------------------------------
            # -----------------------------------------------------------------

            # Call strategy to configure evaluation round
            # Send messages and wait for replies
            evaluate_replies = grid.send_and_receive(
                messages=self.configure_evaluate(
                    current_round,
                    arrays,
                    evaluate_config,
                    grid,
                ),
                timeout=timeout,
            )

            # Aggregate evaluate
            agg_evaluate_metrics = self.aggregate_evaluate(
                current_round,
                evaluate_replies,
            )

            # Log training metrics and append to history
            if agg_evaluate_metrics is not None:
                log(INFO, "\t└──> Aggregated MetricRecord: %s", agg_evaluate_metrics)
                result.evaluate_metrics_clientapp[current_round] = agg_evaluate_metrics

                eval_metrics = {
                    "round": current_round,
                    "num-examples": agg_evaluate_metrics.get("num-examples"),
                    "client/eval_accuracy": agg_evaluate_metrics.get("accuracy"),
                    "client/eval_loss": agg_evaluate_metrics.get("loss"),
                    "client/eval_precision": agg_evaluate_metrics.get("precision"),
                    "client/eval_recall": agg_evaluate_metrics.get("recall"),
                    "client/eval_f1": agg_evaluate_metrics.get("f1_score"),
                    "client/eval_roc_auc": agg_evaluate_metrics.get("auc"),
                }
                wandb.log(eval_metrics)
                local = dict(eval_metrics)
                local["client/eval_num_examples"] = local.pop("num-examples")
                self._record(local)
            
            # -----------------------------------------------------------------
            # --- EVALUATION (SERVERAPP-SIDE) ---------------------------------
            # -----------------------------------------------------------------
            # Centralized evaluation
            if evaluate_fn:
                log(INFO, "Global evaluation")
                res = evaluate_fn(current_round, arrays)
                log(INFO, "\t└──> MetricRecord: %s", res)
                if res is not None:
                    result.evaluate_metrics_serverapp[current_round] = res
                    global_metrics = {
                        "round": current_round,
                        "global/loss": res.get("loss"),
                        "global/accuracy": res.get("accuracy"),
                        "global/precision": res.get("precision"),
                        "global/recall": res.get("recall"),
                        "global/f1": res.get("f1_score"),
                        "global/roc_auc": res.get("roc_auc"),
                    }
                    wandb.log(global_metrics)
                    self._record(global_metrics)

            round_duration = (time.time() - round_start)
            time_metrics = {
                "round": current_round,
                "time/round_seconds": round_duration,
            }
            wandb.log(time_metrics)
            self._record(time_metrics)

        
        table_columns = (
            ["round", "delay = 0"]
            + [
                f"{self.edges[i-1]:.2f}".replace(".", ",")
                + "–"
                + f"{self.edges[i]:.2f}".replace(".", ",")
                for i in range(1, self.size_intervals)
            ]
            + [
                "max_delay",
                "round_timeout",
                "successful_replies",
            ]
        )

        client_columns = ["round", "node_id", "partition_id", "bucket", "delay", "interval",
                          "active", "replied", "train_time"]
        round_table = wandb.Table(columns=table_columns, data=table_rows)
        clients_table = wandb.Table(
            columns=client_columns,
            data=client_round_rows,
        )
        wandb.log({
            "training_table": round_table,
            "clients_per_round": clients_table,
        })

        self._save_results(client_columns, client_round_rows, {
            **run_config,
            **(dict(wandb.config) if wandb.run else {}),
            "run_name": run_name,
            "group": run_group,
            "wandb_project": PROJECT_NAME,
            "wandb_id": wandb.run.id if wandb.run else None,
            "strategy": self.strategy_name,
            "strategy_class": self.__class__.__name__,
            "duration_seconds": round(time.time() - t_start, 2),
            "finished": datetime.now().isoformat(timespec="seconds"),
        })

        log(INFO, "")
        log(INFO, "Strategy execution finished in %.2fs", time.time() - t_start)
        log(INFO, "")
        log(INFO, "Final results:")
        log(INFO, "")
        for line in io.StringIO(str(result)):
            log(INFO, "\t%s", line.strip("\n"))
        log(INFO, "")

        wandb.finish()
        return result