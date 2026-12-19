"""
CSG algorithms. Every algorithm has the signature

    algo(n: int, v: list[float]) -> (optimal_value, structure)

(optional extra keyword args such as l, u are passed through the benchmark)
where v is indexed by coalition bitmask (see cs_dataset.py) and structure is a
list of coalitions (each a list of agent indices). Register new algorithms in
ALGORITHMS and the benchmark picks them up by name.
"""
NEG = float("-inf")


def dp_csg(n, v):
    """O(3^n) subset DP; anchor = lowest set bit so each partition is counted once."""
    size = 1 << n
    dp = [NEG] * size
    choice = [0] * size
    dp[0] = 0.0

    for mask in range(1, size):
        anchor = mask & -mask
        rest = mask ^ anchor
        sub = rest
        best, best_s = NEG, 0
        while True:
            S = sub | anchor
            cand = v[S] + dp[mask ^ S]
            if cand > best:
                best, best_s = cand, S
            if sub == 0:
                break
            sub = (sub - 1) & rest
        dp[mask], choice[mask] = best, best_s

    structure, mask = [], size - 1
    while mask:
        c = choice[mask]
        structure.append([i for i in range(n) if c >> i & 1])
        mask ^= c
    return dp[size - 1], structure


def brute_force_csg(n, v, l=1, u=None):
    """Enumerate all set partitions (Bell(n)) with coalition sizes in [l, u]. Validation only, n <= ~11."""
    u = n if u is None else u
    best = [NEG, None]

    def rec(i, blocks):
        if i == n:
            if all(l <= bin(b).count("1") <= u for b in blocks):
                val = sum(v[b] for b in blocks)
                if val > best[0]:
                    best[0], best[1] = val, list(blocks)
            return
        bit = 1 << i
        for k in range(len(blocks)):
            if bin(blocks[k]).count("1") < u:
                blocks[k] |= bit
                rec(i + 1, blocks)
                blocks[k] ^= bit
        blocks.append(bit)
        rec(i + 1, blocks)
        blocks.pop()

    rec(0, [])
    if best[1] is None:
        return None, None
    return best[0], [[i for i in range(n) if b >> i & 1] for b in best[1]]


from itertools import combinations


def _next_combination(c):
    """Gosper's hack: next larger integer with the same number of set bits."""
    low = c & -c
    ripple = c + low
    return ripple + (((ripple ^ c) // low) >> 2)


def bounded_dp_csg(n, v, l=1, u=None):
    """
    Optimized bounded-size DP: only coalitions with l <= |C| <= u are allowed.
    Returns (None, None) if no feasible structure exists (the bottom symbol).

    f2[C] = best value of partitioning C into allowed coalitions
    f1[C] = the coalition C' (containing min C) chosen in that optimum
    """
    u = n if u is None else u
    if not 1 <= l <= u:
        raise ValueError("need 1 <= l <= u")

    # Feasibility of the whole set: n must be writable as a sum of sizes in [l, u]
    if -(-n // u) > n // l:                       # ceil(n/u) > floor(n/l)
        return None, None

    # Feasible sub-sizes s: ceil(s/u) <= floor(s/l)
    s_feas = {s for s in range(l, n + 1) if -(-s // u) <= s // l}

    size = 1 << n
    f2 = [NEG] * size
    f1 = [0] * size
    f2[0] = 0.0

    for s in sorted(s_feas):                      # increasing size => f2[R] already final
        c = (1 << s) - 1                          # first mask with s bits
        while c < size:                           # iterate all C with |C| = s (Gosper)
            a = c & -c                            # anchor = min C
            rest = c ^ a
            bits = [1 << i for i in range(n) if rest >> i & 1]
            best, best_cp = NEG, 0

            for k in range(l - 1, min(u - 1, s - 1) + 1):   # |S| = k  =>  |C'| = k+1
                r_size = s - (k + 1)
                if r_size and r_size not in s_feas:         # remainder can never be partitioned
                    continue
                for combo in combinations(bits, k):
                    cp = a + sum(combo)           # C' = {a} U S  (distinct powers of two)
                    fr = f2[c ^ cp]               # R = C \ C'
                    if fr == NEG:
                        continue
                    q = v[cp] + fr
                    if q > best:
                        best, best_cp = q, cp

            f2[c], f1[c] = best, best_cp
            c = _next_combination(c)

    full = size - 1
    if f2[full] == NEG:
        return None, None

    # Reconstruction: repeatedly split C into f1[C] and C \ f1[C] until f1[C] == C
    structure, mask = [], full
    while mask:
        cp = f1[mask]
        structure.append([i for i in range(n) if cp >> i & 1])
        mask ^= cp
    return f2[full], structure

from itertools import combinations

def bounded_dp_csg_opt(n, v, l=1, u=None, NEG=float('-inf')):
    """
    Optimized bounded-size DP with:
      1. Co-feasible pruning (s_co)
      2. Meet-in-the-middle cap at s_mid = (n + u) // 2
      3. Atomic shortcut for s < 2*l
      4. O(1) k-level upper-bound pruning via vmax + layer_max
      5. O(s) bit extraction & fast paths for k <= 1
    """
    u = n if u is None else u
    if not 1 <= l <= u:
        raise ValueError("need 1 <= l <= u")
    if -(-n // u) > n // l:
        return None, None

    s_feas = {s for s in range(l, n + 1) if -(-s // u) <= s // l}
    s_co = {s for s in s_feas if (n - s) == 0 or (n - s) in s_feas}

    size = 1 << n
    full = size - 1
    f2 = [NEG] * size
    f1 = [0] * size
    f2[0] = 0.0

    # Precompute vmax[t] = max v[C] for |C| = t (l <= t <= min(u, n))
    vmax = [NEG] * (min(u, n) + 1)
    for t in range(l, min(u, n) + 1):
        c = (1 << t) - 1
        m = NEG
        while c < size:
            val = v[c]
            if val > m:
                m = val
            c = _next_combination(c)
        vmax[t] = m

    s_mid = (n + u) // 2
    s_limit = min(n - l, s_mid)
    dp_sizes = sorted(s for s in s_co if s <= s_limit)
    layer_max = [NEG] * (n + 1)
    layer_max[0] = 0.0

    # Precompute valid k values for each DP size s (excluding r_size == 0)
    valid_ks = {
        s: [
            k for k in range(l - 1, min(u - 1, s - l - 1) + 1)
            if (s - k - 1) in s_feas
        ]
        for s in dp_sizes
    }

    for s in dp_sizes:
        lmax = NEG
        c = (1 << s) - 1

        # Shortcut: atomic sizes s < 2*l cannot be split
        if s < 2 * l:
            while c < size:
                val = v[c]
                f2[c] = val
                f1[c] = c
                if val > lmax:
                    lmax = val
                c = _next_combination(c)
            layer_max[s] = lmax
            continue

        ks = valid_ks[s]
        is_atomic_allowed = (l <= s <= u)

        while c < size:
            if is_atomic_allowed:
                best, best_cp = v[c], c
            else:
                best, best_cp = NEG, 0

            a = c & -c
            x = c ^ a
            bits = []
            while x:
                b = x & -x
                bits.append(b)
                x ^= b

            for k in ks:
                r_size = s - k - 1
                # O(1) upper-bound pruning for the entire k-loop
                if vmax[k + 1] + layer_max[r_size] <= best:
                    continue

                if k == 0:
                    fr = f2[c ^ a]
                    if fr != NEG:
                        q = v[a] + fr
                        if q > best:
                            best, best_cp = q, a
                elif k == 1:
                    for b in bits:
                        cp = a | b
                        fr = f2[c ^ cp]
                        if fr != NEG:
                            q = v[cp] + fr
                            if q > best:
                                best, best_cp = q, cp
                else:
                    for combo in combinations(bits, k):
                        cp = a + sum(combo)
                        fr = f2[c ^ cp]
                        if fr != NEG:
                            q = v[cp] + fr
                            if q > best:
                                best, best_cp = q, cp

            f2[c], f1[c] = best, best_cp
            if best > lmax:
                lmax = best
            c = _next_combination(c)

        layer_max[s] = lmax

    # Final Meet-in-the-Middle pass for the grand coalition A
    best_full = v[full] if l <= n <= u else NEG
    best_split = full if l <= n <= u else 0

    # Both C and A\C lie in [n - s_mid, s_mid]; fix bit 0 in C to avoid double-counting
    half_size = 1 << (n - 1)
    for s in sorted(s for s in s_co if n - s_limit <= s <= s_limit):
        if layer_max[s] + layer_max[n - s] <= best_full:
            continue
        if s == 1:
            c = 1
            q = f2[c] + f2[full ^ c]
            if q > best_full:
                best_full, best_split = q, c
            continue

        # Iterate subsets of size s-1 over agents {1..n-1}, then shift and add agent 0
        sub = (1 << (s - 1)) - 1
        while sub < half_size:
            c = (sub << 1) | 1
            q = f2[c] + f2[full ^ c]
            if q > best_full:
                best_full, best_split = q, c
            sub = _next_combination(sub)

    if best_full == NEG:
        return None, None

    # Reconstruction
    def unpack(mask):
        res = []
        while mask:
            cp = f1[mask]
            res.append([i for i in range(n) if cp >> i & 1])
            mask ^= cp
        return res

    if best_split == full:
        structure = [list(range(n))]
    else:
        structure = unpack(best_split) + unpack(full ^ best_split)

    return best_full, structure


def bounded_dp_csg_cofeas(n, v, l=1, u=None):
    """
    Bounded-size DP + co-feasibility pruning only.
    Only layers s with s feasible AND n-s feasible (or 0) are computed: any set that
    can occur as a remainder on the way to the grand coalition has this property.
    """
    u = n if u is None else u
    if not 1 <= l <= u:
        raise ValueError("need 1 <= l <= u")
    if -(-n // u) > n // l:
        return None, None

    s_feas = {s for s in range(l, n + 1) if -(-s // u) <= s // l}
    s_co = {s for s in s_feas if (n - s) == 0 or (n - s) in s_feas}

    size = 1 << n
    f2 = [NEG] * size
    f1 = [0] * size
    f2[0] = 0.0

    for s in sorted(s_co):
        c = (1 << s) - 1
        while c < size:
            a = c & -c
            bits, x = [], c ^ a
            while x:
                b = x & -x
                bits.append(b)
                x ^= b
            best, best_cp = NEG, 0
            for k in range(l - 1, min(u - 1, s - 1) + 1):
                r_size = s - (k + 1)
                if r_size and r_size not in s_feas:
                    continue
                for combo in combinations(bits, k):
                    cp = a + sum(combo)
                    fr = f2[c ^ cp]
                    if fr == NEG:
                        continue
                    q = v[cp] + fr
                    if q > best:
                        best, best_cp = q, cp
            f2[c], f1[c] = best, best_cp
            c = _next_combination(c)

    full = size - 1
    if f2[full] == NEG:
        return None, None
    structure, mask = [], full
    while mask:
        cp = f1[mask]
        structure.append([i for i in range(n) if cp >> i & 1])
        mask ^= cp
    return f2[full], structure


def bounded_dp_csg_mitm(n, v, l=1, u=None):
    """
    Bounded-size DP + meet-in-the-middle only.
    The DP runs only up to s_limit = min(n-l, (n+u)//2); the grand coalition is then
    obtained by combining C (containing agent 0) with A\\C, both of size <= s_mid.
    Any optimal structure with >= 2 coalitions has such a split (adding coalitions one
    at a time crosses n-s_mid with a total <= s_mid), so this is exact.
    """
    u = n if u is None else u
    if not 1 <= l <= u:
        raise ValueError("need 1 <= l <= u")
    if -(-n // u) > n // l:
        return None, None

    s_feas = {s for s in range(l, n + 1) if -(-s // u) <= s // l}
    size = 1 << n
    full = size - 1
    f2 = [NEG] * size
    f1 = [0] * size
    f2[0] = 0.0

    s_mid = (n + u) // 2
    s_limit = min(n - l, s_mid)

    for s in sorted(x for x in s_feas if x <= s_limit):
        c = (1 << s) - 1
        while c < size:
            a = c & -c
            bits, x = [], c ^ a
            while x:
                b = x & -x
                bits.append(b)
                x ^= b
            best, best_cp = NEG, 0
            for k in range(l - 1, min(u - 1, s - 1) + 1):
                r_size = s - (k + 1)
                if r_size and r_size not in s_feas:
                    continue
                for combo in combinations(bits, k):
                    cp = a + sum(combo)
                    fr = f2[c ^ cp]
                    if fr == NEG:
                        continue
                    q = v[cp] + fr
                    if q > best:
                        best, best_cp = q, cp
            f2[c], f1[c] = best, best_cp
            c = _next_combination(c)

    # Combine: grand coalition as one block, or a split C | A\C with 0 in C
    best_full = v[full] if l <= n <= u else NEG
    best_split = full if l <= n <= u else 0
    half_size = 1 << (n - 1)

    for s in range(max(1, n - s_limit), s_limit + 1):
        if s not in s_feas or (n - s) not in s_feas:
            continue
        if s == 1:
            c = 1
            q = f2[c] + f2[full ^ c]
            if q > best_full:
                best_full, best_split = q, c
            continue
        sub = (1 << (s - 1)) - 1
        while sub < half_size:
            c = (sub << 1) | 1
            q = f2[c] + f2[full ^ c]
            if q > best_full:
                best_full, best_split = q, c
            sub = _next_combination(sub)

    if best_full == NEG:
        return None, None

    def unpack(mask):
        res = []
        while mask:
            cp = f1[mask]
            res.append([i for i in range(n) if cp >> i & 1])
            mask ^= cp
        return res

    if best_split == full:
        return best_full, [list(range(n))]
    return best_full, unpack(best_split) + unpack(full ^ best_split)


ALGORITHMS = {
    "dp": dp_csg,
    "brute_force": brute_force_csg,
    "bounded_dp": bounded_dp_csg,
    "bounded_dp_opt": bounded_dp_csg_opt,
    "bounded_dp_cofeas": bounded_dp_csg_cofeas,
    "bounded_dp_mitm": bounded_dp_csg_mitm,
}