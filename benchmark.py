"""
Benchmark harness for CSG algorithms.
 
For each algorithm and each n (increasing) it:
  1. loads the stored dataset (generating it first if needed),
  2. runs the algorithm in a separate process with a hard wall-clock limit,
  3. records runtime, optimal value, coalition structure and a validity check,
  4. appends one row to a CSV immediately (so partial results survive a crash),
  5. stops that algorithm's sweep as soon as it hits the time limit.
 
The time limit covers only the algorithm itself, not dataset loading.
 
An algorithm is given either as a name ("dp") or as (name, kwargs), e.g.
    ("bounded_dp", {"l": 2, "u": 4})
kwargs are passed to the algorithm and stored in the `params` column.
"""
import csv
import json
import math
import multiprocessing as mp
import time
from pathlib import Path
 
import numpy as np
 
from dp import ALGORITHMS
from data_generation import DATA_DIR, get_dataset_path
 
FIELDS = ["algorithm", "params", "distribution", "seed", "n", "status", "runtime_s",
          "optimal_value", "num_coalitions", "valid", "stats", "structure"]
 
 
def _worker(algo_name, kwargs, path, n, ready, q):
    try:
        v = np.load(path).tolist()           # python floats: much faster to index in pure python
        ready.set()                          # clock starts here (parent side)
        t0 = time.perf_counter()
        res = ALGORITHMS[algo_name](n, v, **kwargs)
        dt = time.perf_counter() - t0
        stats = res[2] if len(res) > 2 else None   # optional 3rd element: stats dict
        q.put(("ok", (res[0], stats), res[1], dt))
    except Exception as e:                   # report instead of hanging the parent
        ready.set()
        q.put(("error", repr(e), None, 0.0))
 
 
def _is_valid(n, v, value, structure, l=1, u=None):
    """Partition of all agents, sizes within [l, u], and values add up to `value`."""
    u = n if u is None else u
    seen, total = 0, 0.0
    for coalition in structure:
        mask = 0
        for a in coalition:
            mask |= 1 << a
        if mask == 0 or seen & mask or not l <= len(coalition) <= u:
            return False
        seen |= mask
        total += v[mask]
    return seen == (1 << n) - 1 and math.isclose(total, value, rel_tol=1e-9, abs_tol=1e-9)
 
 
def run_single(algo_name, n, distribution="uniform", seed=0, time_limit=60.0,
               data_dir=DATA_DIR, kwargs=None):
    """Run one (algorithm, n) job. Status: ok / infeasible / timeout / error."""
    kwargs = kwargs or {}
    path = get_dataset_path(n, distribution, seed, data_dir)
    ctx = mp.get_context()
    ready, q = ctx.Event(), ctx.Queue()
    p = ctx.Process(target=_worker, args=(algo_name, kwargs, str(path), n, ready, q))
    p.start()
 
    while not ready.is_set() and p.is_alive():   # wait for data to load
        ready.wait(0.05)
 
    t_start = time.perf_counter()
    p.join(time_limit)
 
    row = dict(algorithm=algo_name, params=json.dumps(kwargs, sort_keys=True),
               distribution=distribution, seed=seed, n=n, status="", runtime_s=None,
               optimal_value=None, num_coalitions=None, valid=None, stats=None, structure=None)
 
    if p.is_alive():
        p.terminate()
        p.join()
        row.update(status="timeout", runtime_s=round(time.perf_counter() - t_start, 4))
        return row
 
    try:
        kind, a, b, dt = q.get(timeout=2)
    except Exception:
        row["status"] = "error: worker died"
        return row
 
    if kind == "error":
        row["status"] = f"error: {a}"
        return row
 
    a, stats = a
    row["stats"] = json.dumps(stats) if stats else None
    if a is None:                                 # algorithm returned the bottom symbol
        row.update(status="infeasible", runtime_s=round(dt, 4))
        return row
 
    v = np.load(path)
    row.update(status="ok", runtime_s=round(dt, 4), optimal_value=a,
               num_coalitions=len(b),
               valid=_is_valid(n, v, a, b, kwargs.get("l", 1), kwargs.get("u")),
               structure=json.dumps(b))
    return row
 
 
def run_benchmark(algorithms=("dp",), n_values=range(2, 16), distribution="uniform", seed=0,
                  time_limit=60.0, out_csv="results/benchmark.csv", data_dir=DATA_DIR,
                  stop_on_timeout=True, verbose=True):
    """
    Sweep n in increasing order for each algorithm. Results are appended to out_csv.
    `algorithms`: names or (name, kwargs) pairs. For bounded algorithms where the
    bounds depend on n, kwargs may be a callable n -> dict.
    Returns the list of result rows.
    """
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    rows = []
 
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
 
        for spec in algorithms:
            algo, kw = (spec, {}) if isinstance(spec, str) else spec
            for n in sorted(n_values):
                kwargs = kw(n) if callable(kw) else kw
                row = run_single(algo, n, distribution, seed, time_limit, data_dir, kwargs)
                writer.writerow(row)
                f.flush()
                rows.append(row)
 
                tag = f"{algo}{row['params'] if kwargs else ''}"
                if verbose:
                    if row["status"] == "ok":
                        print(f"[{tag}] n={n:<3} {row['runtime_s']:>9.3f}s  "
                              f"opt={row['optimal_value']:.6f}  valid={row['valid']}  {row['stats'] or ''}")
                    elif row["status"] == "infeasible":
                        print(f"[{tag}] n={n:<3} infeasible (no valid structure)")
                    else:
                        print(f"[{tag}] n={n:<3} {row['status']} after {row['runtime_s']}s")
 
                if stop_on_timeout and (row["status"] == "timeout" or row["status"].startswith("error")):
                    if verbose:
                        print(f"[{tag}] stopping sweep at n={n}")
                    break
    return rows
 
 
def check_agreement(rows, tol=1e-9):
    """For each (n, params): do all algorithms that finished agree on the optimal value?"""
    groups = {}
    for r in rows:
        if r["status"] in ("ok", "infeasible"):
            val = r["optimal_value"]                # None for infeasible
            groups.setdefault((r["n"], r["params"]), {})[r["algorithm"]] = val
    bad = {}
    for key, d in groups.items():
        vals = list(d.values())
        none = [x is None for x in vals]
        if any(none) and not all(none):
            bad[key] = d                            # one says infeasible, another doesn't
        elif not any(none) and len(vals) > 1 and max(vals) - min(vals) > tol:
            bad[key] = d
    return bad  # empty dict means all agree
 
 
if __name__ == "__main__":
    rows = run_benchmark(
        algorithms=[
            ("bounded_dp_opt", {"l": 2, "u": 4}),
            
        ],
        n_values=range(4, 30),
        distribution="uniform",
        seed=0,
        time_limit=1800,          # seconds per run
    )
    print("disagreements:", check_agreement(rows) or "none")
 