
import math


def bounded_csg_dp(n, coalition_values, l, u):
    """
    Bounded-Size Coalition Structure Generation using DP.

    Parameters
    ----------
    n : int
        Number of agents (indexed 0 to n-1).

    coalition_values : dict
        Coalition values:
        {frozenset(coalition): value}

    l : int
        Minimum coalition size.

    u : int
        Maximum coalition size.

    Returns
    -------
    optimal_value : float or None
    coalition_structure : list or None
    """

    # ------------------------------------------------
    # 1. Initial feasibility check
    # ------------------------------------------------

    if l < 1 or u < l:
        raise ValueError("Require 1 <= l <= u")

    if math.ceil(n / u) > math.floor(n / l):
        return None, None

    # ------------------------------------------------
    # 2. Convert coalitions into bitmasks
    # ------------------------------------------------

    values = {}

    for coalition, value in coalition_values.items():

        if not (l <= len(coalition) <= u):
            continue

        mask = 0

        for agent in coalition:

            if not (0 <= agent < n):
                raise ValueError("Invalid agent index")

            mask |= (1 << agent)

        values[mask] = value

    # ------------------------------------------------
    # 3. Initialize DP tables
    # ------------------------------------------------

    total_masks = 1 << n

    dp = [float('-inf')] * total_masks
    choice = [0] * total_masks

    # Base case
    dp[0] = 0

    # ------------------------------------------------
    # 4. Dynamic programming
    # ------------------------------------------------

    for mask in range(1, total_masks):

        s = mask.bit_count()

        # Skip subsets smaller than minimum size
        if s < l:
            continue

        # Intermediate subset feasibility check
        if math.ceil(s / u) > math.floor(s / l):
            continue

        # Identify smallest-indexed agent
        anchor = mask & -mask

        # Generate all submasks
        submask = mask

        while submask:

            # Coalition must contain anchor
            if submask & anchor:

                coalition_size = submask.bit_count()

                # Enforce coalition size bounds
                if l <= coalition_size <= u:

                    remaining = mask ^ submask

                    # Check whether remaining subset is feasible
                    if dp[remaining] != float('-inf'):

                        # Check whether coalition value exists
                        if submask in values:

                            candidate = (
                                values[submask] + dp[remaining]
                            )

                            # Update optimal solution
                            if candidate > dp[mask]:

                                dp[mask] = candidate
                                choice[mask] = submask

            # Generate next submask
            submask = (submask - 1) & mask

    # ------------------------------------------------
    # 5. Check final feasibility
    # ------------------------------------------------

    full_mask = total_masks - 1

    if dp[full_mask] == float('-inf'):
        return None, None

    # ------------------------------------------------
    # 6. Reconstruct optimal coalition structure
    # ------------------------------------------------

    coalition_structure = []

    mask = full_mask

    while mask:

        coalition_mask = choice[mask]

        if coalition_mask == 0:
            return None, None

        coalition = []

        for i in range(n):

            if coalition_mask & (1 << i):
                coalition.append(i)

        coalition_structure.append(coalition)

        # Remove selected coalition
        mask ^= coalition_mask

    return dp[full_mask], coalition_structure
