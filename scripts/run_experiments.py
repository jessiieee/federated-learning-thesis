"""Run all thesis experiments."""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLWR = str(ROOT / ".venv" / "bin" / "flwr")
LOG_FILE = ROOT / "scripts" / "runs_log.csv"

SEEDS = [10, 22, 42, 90]
FRACTIONS = [0.1, 0.25, 0.5, 0.75, 1.0]
DIRICHLET_ALPHAS = [0.6, 2.0]
NUM_SUPERNODES = 40

MODELS = {
    "lr": ("federated_logistic_regression", "fraction_train"),
    "mlp": ("federated_multi_layer_perceptron", "fraction_train"),
    "svm": ("federated_support_vector_machines", "fraction_train"),
    "xgboost": ("federated_xgboost", "fraction-train"),
}

HOMOGENEOUS = {
    "straggler-alpha": 0.0, "max-delay": 12, "size-intervals": 5, "jitter": 0.01,
    "change-every": 10, "change-share": 0.3, "spike-prob": 0.0, "dropout-prob": 0.0,
}

STRAGGLERS = {**HOMOGENEOUS, "straggler-alpha": 0.4, "spike-prob": 0.01}
DROPOUT = {**STRAGGLERS, "dropout-prob": 0.07}

PHASES = {
    "iid":              (list(MODELS), True,  [None],           HOMOGENEOUS, "",                 "default"),
    "noniid":           (list(MODELS), False, DIRICHLET_ALPHAS, HOMOGENEOUS, "",                 "default"),
    "stragglers":       (list(MODELS), False, DIRICHLET_ALPHAS, STRAGGLERS,  "straggler",        "default"),
    "dropout":          (list(MODELS), False, DIRICHLET_ALPHAS, DROPOUT,     "dropout",          "default"),
    "cs-strategy":      (list(MODELS), False, DIRICHLET_ALPHAS, STRAGGLERS,  "cs-strategy",      "cs"),
}

PHASE_FRACTIONS = {
    "cs-strategy": [0.1, 0.25, 0.5],
}


def run_name(model, iid, fraction, seed, alpha, tag):
    """Same scheme as CustomFedAvg.make_run_name, e.g. 'lr-non-iid-0.1-10-0.6-straggler'."""
    name = f"{model}-{'iid' if iid else 'non-iid'}-{fraction}-{seed}"
    if not iid and alpha is not None:
        name += f"-{float(alpha)}"
    return name + (f"-{tag}" if tag else "")


def build_runs(phases, models):
    """All runs in order: phase -> model -> alpha -> fraction -> seed (seeds of one config run back to back)."""
    runs = []
    for phase in phases:
        phase_models, iid, alphas, system, tag, strategy = PHASES[phase]
        for model in phase_models:
            if model not in models:
                continue
            app, fraction_key = MODELS[model]
            for alpha in alphas:
                for fraction in PHASE_FRACTIONS.get(phase, FRACTIONS):
                    for seed in SEEDS:
                        config = {"iid": iid, "seed": seed, fraction_key: fraction}
                        if alpha is not None:
                            config["dirichlet-alpha"] = alpha
                        config.update({"experiment": tag, **system})
                        if strategy != "default":
                            config["strategy"] = strategy
                        name = run_name(model, iid, fraction, seed, alpha, tag)
                        runs.append({"key": f"{phase}/{name}", "phase": phase, "model": model,
                                     "name": name, "app": app, "config": config})
    return runs


def app_config_keys(app):
    with (ROOT / "federated_experiments" / app / "pyproject.toml").open("rb") as f:
        cfg = tomllib.load(f)["tool"]["flwr"]["app"]["config"]
    return set(cfg)


def unsupported_keys(run, cache={}):
    if run["app"] not in cache:
        cache[run["app"]] = app_config_keys(run["app"])
    return sorted(set(run["config"]) - cache[run["app"]])

def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v)
    return str(v)


def flwr_json(args, cwd=ROOT, timeout=120):
    out = subprocess.run([FLWR, *args, "--format", "json"], cwd=cwd, capture_output=True,
                         text=True, timeout=timeout)
    text = out.stdout
    start = text.find("{")
    if start < 0:
        raise RuntimeError(f"flwr {' '.join(args)} gave no JSON:\n{out.stdout}\n{out.stderr}")
    return json.loads(text[start:])


def run_status(run_id):
    res = flwr_json(["ls", "--run-id", str(run_id)])
    runs = res.get("runs") or []
    return runs[0] if runs else {}


def active_runs():
    res = flwr_json(["ls"])
    return [r for r in res.get("runs", []) if not str(r.get("status", "")).startswith("finished")]


def simulation_processes():
    pids = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
            state = (proc / "stat").read_text().split(")")[-1].split()[0]
        except OSError:
            continue
        if "flwr-simulation" in cmd and state != "Z":
            pids.append(int(proc.name))
    return pids


def kill_leftovers(procs):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in procs:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        time.sleep(5)
        procs = simulation_processes()
        if not procs:
            return
    print(f"  ! could not stop leftover processes {procs}")


def wait_until_idle(max_wait=300, leftover_grace=60):
    t0 = time.time()
    idle_since = None
    while True:
        busy = active_runs()
        procs = simulation_processes()
        if not busy and not procs:
            return
        if not busy:
            idle_since = idle_since or time.time()
            if time.time() - idle_since > leftover_grace:
                print(f"  ! all runs finished, but simulation processes {procs} did not exit...stopping them")
                kill_leftovers(procs)
                idle_since = None
                continue
        else:
            idle_since = None
        if time.time() - t0 > max_wait:
            print(f"  ! still busy after {max_wait}s (runs: {[r['run-id'] for r in busy]}, "
                  f"processes: {procs}); waiting on...")
            t0 = time.time()
        time.sleep(10)


def submit(run):
    args = ["run", str(ROOT / "federated_experiments" / run["app"])]
    for k, v in run["config"].items():
        args += ["--run-config", f"{k}={toml_value(v)}"]
    args += ["--federation-config", f"num-supernodes={NUM_SUPERNODES}"]
    res = flwr_json(args, cwd=ROOT / "federated_experiments" / run["app"], timeout=600)
    if not res.get("success") or not res.get("run-id"):
        raise RuntimeError(f"Submitting failed: {res}")
    return res["run-id"]


def wait_for(run_id, max_hours, poll):
    t0 = time.time()
    while True:
        time.sleep(poll)
        try:
            info = run_status(run_id)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            print(f"  ! could not read status ({e}); retrying")
            continue
        status = str(info.get("status", "unknown"))
        if status.startswith("finished"):
            return status, info.get("elapsed")
        if time.time() - t0 > max_hours * 3600:
            print(f"  ! run {run_id} exceeded {max_hours}h, stopping it")
            subprocess.run([FLWR, "stop", str(run_id)], cwd=ROOT)
            return "timeout", time.time() - t0


FIELDS = ["key", "phase", "model", "name", "run_id", "status", "elapsed_s", "started", "finished",
          "config"]


def completed_keys():
    if not LOG_FILE.exists():
        return set()
    with LOG_FILE.open() as f:
        return {row["key"] for row in csv.DictReader(f) if row["status"] == "finished:completed"}


def log_row(row):
    new = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", nargs="+", choices=list(PHASES), default=list(PHASES))
    p.add_argument("--model", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--fraction", nargs="+", type=float, default=None, help="only these fractions")
    p.add_argument("--alpha", nargs="+", type=float, default=None, help="only these dirichlet alphas")
    p.add_argument("--seed", nargs="+", type=int, default=None, help="only these seeds")
    p.add_argument("--dry-run", action="store_true", help="only list the runs")
    p.add_argument("--rerun", action="store_true", help="also redo runs already in the log as completed")
    p.add_argument("--retries", type=int, default=1, help="extra attempts for a failed run")
    p.add_argument("--max-hours", type=float, default=4.0, help="stop a single run after this long")
    p.add_argument("--poll", type=float, default=20.0, help="seconds between status checks")
    p.add_argument("--cooldown", type=float, default=15.0, help="seconds to wait between runs")
    p.add_argument("--limit", type=int, default=None, help="only do the first N remaining runs")
    args = p.parse_args()

    runs = build_runs(args.phase, args.model)
    if args.fraction is not None:
        runs = [r for r in runs if r["config"].get("fraction_train", r["config"].get("fraction-train")) in args.fraction]
    if args.alpha is not None:
        runs = [r for r in runs if r["config"].get("dirichlet-alpha") in args.alpha]
    if args.seed is not None:
        runs = [r for r in runs if r["config"]["seed"] in args.seed]
    done = set() if args.rerun else completed_keys()
    remaining = [r for r in runs if r["key"] not in done]
    unsupported = [r for r in remaining if unsupported_keys(r)]
    remaining = [r for r in remaining if not unsupported_keys(r)]
    todo = remaining[:args.limit]
    print(f"{len(runs)} runs in selection, {len(runs) - len(remaining) - len(unsupported)} already completed, "
          f"{len(unsupported)} not supported yet, {len(remaining)} remaining, doing {len(todo)}")

    if unsupported:
        skipped = {}
        for r in unsupported:
            skipped.setdefault((r["phase"], r["app"], ", ".join(unsupported_keys(r))), []).append(r)
        print("Skipping runs whose app doesn't define these config keys yet:")
        for (phase, app, keys), rs in skipped.items():
            print(f"  {phase:18s} {app:36s} missing: {keys}  ({len(rs)} runs)")

    if args.dry_run:
        for r in todo:
            print(f"  {r['key']:60s} {r['app']}")
        return

    current = None
    try:
        for i, run in enumerate(todo, 1):
            for attempt in range(1 + args.retries):
                wait_until_idle()
                started = datetime.now().isoformat(timespec="seconds")
                print(f"[{i}/{len(todo)}] {run['key']}" + (f" (retry {attempt})" if attempt else ""), flush=True)
                try:
                    current = submit(run)
                    print(f"  run id {current}", flush=True)
                    status, elapsed = wait_for(current, args.max_hours, args.poll)
                except (RuntimeError, subprocess.TimeoutExpired) as e:
                    status, elapsed = "submit-error", None
                    print(f"  ! {e}")
                print(f"  -> {status}" + (f" after {float(elapsed) / 60:.1f} min" if elapsed else ""), flush=True)
                log_row({"key": run["key"], "phase": run["phase"], "model": run["model"], "name": run["name"],
                         "run_id": current, "status": status,
                         "elapsed_s": f"{float(elapsed):.0f}" if elapsed else "",
                         "started": started, "finished": datetime.now().isoformat(timespec="seconds"),
                         "config": json.dumps(run["config"])})
                current = None
                time.sleep(args.cooldown)
                if status == "finished:completed":
                    break
    except KeyboardInterrupt:
        print("\nInterrupted.")
        if current is not None:
            print(f"Stopping run {current} ...")
            subprocess.run([FLWR, "stop", str(current)], cwd=ROOT)
        sys.exit(130)


if __name__ == "__main__":
    main()
