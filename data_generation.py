"""
Coalition-value datasets for Coalition Structure Generation (CSG).

A dataset is a dense float64 numpy array `v` of length 2**n where v[mask] is the
value of the coalition whose members are the set bits of `mask` (v[0] = 0).
Datasets are saved once to disk as .npy files so every algorithm sees the
exact same game.
"""
from pathlib import Path
import numpy as np

DATA_DIR = Path("coalition_data")
DISTRIBUTIONS = ("uniform", "normal", "exponential", "agent_based")


def _popcount_table(n):
    """pc[mask] = number of agents in coalition `mask`."""
    pc = np.zeros(1 << n, dtype=np.int16)
    for i in range(n):
        pc[1 << i: 1 << (i + 1)] = pc[: 1 << i] + 1
    return pc


def _subset_sums(weights):
    """s[mask] = sum of weights[i] for i in mask."""
    n = len(weights)
    s = np.zeros(1 << n)
    for i in range(n):
        s[1 << i: 1 << (i + 1)] = s[: 1 << i] + weights[i]
    return s


def generate_values(n, distribution="uniform", seed=0):
    """
    Distributions (|C| = coalition size):
      uniform      v(C) ~ U(0, |C|)
      normal       v(C) ~ N(mean=|C|, std=0.1)
      exponential  v(C) ~ Exp(mean=|C|)
      agent_based  v(C) = |C| * sum_{i in C} w_i,  w_i ~ U(0, 1)   (structured / synergistic)
    """
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"distribution must be one of {DISTRIBUTIONS}")
    rng = np.random.default_rng(seed)
    size = 1 << n
    pc = _popcount_table(n).astype(np.float64)

    if distribution == "uniform":
        v = rng.uniform(0.0, pc)
    elif distribution == "normal":
        v = rng.normal(loc=pc, scale=0.1)
    elif distribution == "exponential":
        v = rng.exponential(scale=np.maximum(pc, 1.0))
    else:  # agent_based
        v = pc * _subset_sums(rng.uniform(0.0, 1.0, size=n))

    v[0] = 0.0
    return v


def dataset_path(n, distribution="uniform", seed=0, data_dir=DATA_DIR):
    return Path(data_dir) / f"{distribution}_n{n}_seed{seed}.npy"


def get_dataset_path(n, distribution="uniform", seed=0, data_dir=DATA_DIR, regenerate=False):
    """Return the path of the stored dataset, generating + saving it if missing."""
    path = dataset_path(n, distribution, seed, data_dir)
    if regenerate or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, generate_values(n, distribution, seed))
    return path


def load_values(n, distribution="uniform", seed=0, data_dir=DATA_DIR, mmap=False):
    """Load v as a numpy array (generates it first if it isn't stored yet)."""
    path = get_dataset_path(n, distribution, seed, data_dir)
    return np.load(path, mmap_mode="r" if mmap else None)


def generate_datasets(n_values, distribution="uniform", seed=0, data_dir=DATA_DIR):
    """Create and store datasets for all n in n_values. Returns {n: path}."""
    return {n: get_dataset_path(n, distribution, seed, data_dir) for n in n_values}


def to_dict(v):
    """Convert array form to {frozenset(coalition): value} (the format of your original function)."""
    n = len(v).bit_length() - 1
    return {frozenset(i for i in range(n) if m >> i & 1): float(v[m]) for m in range(1, len(v))}


if __name__ == "__main__":
    for d in DISTRIBUTIONS:
        paths = generate_datasets(range(10, 30), d, seed=0)
        print(d, "->", len(paths), "datasets stored in", DATA_DIR)