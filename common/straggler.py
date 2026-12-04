"""
Logic for straggler and dropout simulation.

Client delays are created using configurable delay intervals, with probabilites
controlled by a straggler parameter. Simulation supports temporal changes in client delay,
random jitter, occasional delay spikes, and client dropout to account for different types of
system heterogeneity.

Client-specific and round-specific seeds are used to make the random behavior reproducible.

"""
from dataclasses import dataclass, asdict, fields
import numpy as np


@dataclass(frozen=True)
class DelayConfig:
    seed: int = 42
    size_intervals: int = 5
    max_delay: float = 10.0
    straggler_alpha: float = 0.4
    jitter: float = 0.01
    change_every: int = 10
    change_share: float = 0.3
    spike_prob: float = 0.2
    spike_max: float = 12.0
    dropout_prob: float = 0.0

    def to_dict(self):
        return asdict(self)

    def to_config(self) -> dict:
        """Flat dict with keys like 'delay-max-delay' for a Flower ConfigRecord."""
        return {f"delay-{k.replace('_', '-')}": v for k, v in asdict(self).items()}

    @classmethod
    def from_config(cls, config) -> "DelayConfig":
        kw = {}
        for f in fields(cls):
            key = f"delay-{f.name.replace('_', '-')}"
            if key in config:
                kw[f.name] = type(f.default)(config[key])
        return cls(**kw)

# creates a reproducible random generator from the provided keys, which allows
# each client and round to have independent, deterministic randomness.
def randg(*key):
    return np.random.default_rng([int(k) for k in key])


# samples the base delay of a client from exponentially weighted delay intervals
# lower intervals = faster clients
def base_delay(config: DelayConfig, idx: int, epoch: int):

    size_intervals = config.size_intervals
    if size_intervals < 2 or config.max_delay <= 0 or config.straggler_alpha == 0.0:
        return 0.0, 0
    
    rg = randg(config.seed, idx, epoch, 1)
    probs = np.exp(-config.straggler_alpha * np.arange(size_intervals))
    probs /= probs.sum()
    group = int(rg.choice(size_intervals, p=probs))

    if group == 0:
        return 0.0, 0
    
    edges = np.linspace(0, config.max_delay, size_intervals)

    return float(rg.uniform(edges[group - 1], edges[group])), group


# determine the current epoch of the client's delay profile
def epoch_of(config: DelayConfig, idx: int, server_round: int) -> int:

    if config.change_every <= 0:
        return 0
    events = max(0, (server_round - 1) // config.change_every)
    return sum(1 for k in range(1, events + 1)
               if randg(config.seed, idx, k, 2).random() < config.change_share)


# calculate the client's total simulated delay for the current round, including base delay, jitter and optional delay spikes.
def client_delay(config: DelayConfig, idx: int, server_round: int) -> dict:

    r = max(0, server_round)
    epoch = epoch_of(config, idx, r)
    base, interval = base_delay(config, idx, epoch)
    rg = randg(config.seed, idx, r, 3)
    delay = base * (1.0 + config.jitter * rg.uniform(-1.0, 1.0))

    if config.spike_prob > 0 and rg.random() < config.spike_prob:
        delay += rg.uniform(0.0, config.spike_max or config.max_delay)

    return {"delay": max(0.0, float(delay)), "base": base,
            "interval": interval, "epoch": epoch}


# simulate droputs using a reproducible per-client and per-round droput probability.
def client_dropout(config: DelayConfig, idx: int, server_round: int) -> bool:

    if config.dropout_prob <= 0:
        return False

    if config.dropout_prob >= 1:
        return True

    rg = randg(config.seed, idx, server_round, 4)

    return bool(rg.random() < config.dropout_prob)

