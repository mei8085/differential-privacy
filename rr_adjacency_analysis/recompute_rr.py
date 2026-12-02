#!/usr/bin/env python3
"""Independent recomputation of Randomized-Response RDP / (epsilon, delta).

This script does NOT import the repository's dp_accounting code. It implements
both neighboring-relation formulas from first principles (direct Renyi
divergence on the explicit output PMFs) and cross-checks them against:

  1. the closed-form logsumexp formulas used by the library
     (rdp_privacy_accountant.py), and
  2. the hard-coded expected test vectors in rdp_privacy_accountant_test.py.

Mechanism contract (dp_event.RandomizedResponseDpEvent):
  domain = output alphabet = k buckets; on input x,
    with prob 1-p output x, with prob p output a bucket uniform over k.
  So Pr[R(x)=x] = 1-p+p/k, and for y != x, Pr[R(x)=y] = p/k.

Two claims / neighboring relations:
  REPLACE_ONE     : neighbors differ by swapping one real bucket x -> x'
                    (both distributions live on the same k-bucket alphabet;
                     the two PMFs are symmetric permutations).
  REPLACE_SPECIAL : neighbor replaces x by a virtual 'bot' record on which the
                    mechanism always emits the uniform distribution 1/k.
                    (the 'special' input is NOT one of the k output buckets).

Run:  python3 -I rr_adjacency_analysis/recompute_rr.py
"""

import math

import numpy as np
from scipy.special import logsumexp

INF = float("inf")


# ---------------------------------------------------------------------------
# Explicit output PMFs (the ground truth every formula must match).
# ---------------------------------------------------------------------------
def pmf_real_input(p, k):
    """PMF of R(x) for a real input bucket x (bucket 0 WLOG)."""
    q = np.full(k, p / k)
    q[0] = 1.0 - p + p / k
    return q


def pmf_other_real_input(p, k):
    """PMF of R(x') for a different real input x' (bucket 1 WLOG); k >= 2."""
    q = np.full(k, p / k)
    q[1] = 1.0 - p + p / k
    return q


def pmf_special_input(k):
    """PMF of R('bot'): the augmented special input -> uniform over k."""
    return np.full(k, 1.0 / k)


def renyi_divergence(pmf_p, pmf_q, alpha):
    """D_alpha(P || Q) computed directly, honoring zero-probability atoms."""
    if alpha <= 1:
        raise ValueError("alpha must be > 1")
    if math.isinf(alpha):
        # max-support epsilon: sup over Q-positive atoms of log(P/Q).
        mask = pmf_q > 0
        return float(np.max(np.log(pmf_p[mask] / pmf_q[mask])))
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(pmf_p > 0, pmf_p ** alpha * pmf_q ** (1.0 - alpha), 0.0)
    total = np.sum(terms)
    return math.log(total) / (alpha - 1.0)


# ---------------------------------------------------------------------------
# Ground-truth RDP from explicit PMFs (max over both divergence directions).
# ---------------------------------------------------------------------------
def rdp_replace_one_direct(p, k, alpha):
    if k == 1 or p == 1:
        return 0.0
    if p == 0:
        return INF
    p_x = pmf_real_input(p, k)
    p_xp = pmf_other_real_input(p, k)
    # Symmetric relation: the two directions are equal; take max anyway.
    return max(
        renyi_divergence(p_x, p_xp, alpha),
        renyi_divergence(p_xp, p_x, alpha),
    )


def rdp_replace_special_direct(p, k, alpha):
    if k == 1 or p == 1:
        return 0.0
    if p == 0:
        return INF
    p_x = pmf_real_input(p, k)
    p_bot = pmf_special_input(k)
    # Asymmetric: privacy guarantee needs both divergence directions.
    return max(
        renyi_divergence(p_x, p_bot, alpha),   # remove / x -> bot
        renyi_divergence(p_bot, p_x, alpha),   # add    / bot -> x
    )


# ---------------------------------------------------------------------------
# Library closed forms (transcribed from rdp_privacy_accountant.py).
# ---------------------------------------------------------------------------
def rdp_replace_special_formula(p, k, alpha):
    if alpha <= 1:
        raise ValueError("alpha must be > 1")
    if k == 1 or p == 1:
        return 0.0
    if p == 0:
        return INF
    log_1 = math.log(k * (1 - p) + p)
    log_2 = math.log(p)
    if math.isinf(alpha):
        return max(log_1, -log_2)
    bound1, bound2 = (
        logsumexp([x * log_1, x * log_2], b=[1 / k, 1 - 1 / k])
        for x in (alpha, 1 - alpha)
    )
    return max(bound1, bound2) / (alpha - 1)


def rdp_replace_one_formula(p, k, alpha):
    if alpha <= 1:
        raise ValueError("alpha must be > 1")
    if k == 1 or p == 1:
        return 0.0
    if p == 0:
        return INF
    log_1 = math.log(k / p - k + 1)
    if math.isinf(alpha):
        return log_1
    return logsumexp(
        a=[alpha * log_1, -alpha * log_1, 0.0],
        b=[p / k, 1 - p + p / k, (1 - 2 / k) * p],
    ) / (alpha - 1)


# ---------------------------------------------------------------------------
# Standard RDP -> (epsilon, delta) conversion (Canonne et al. / Mironov).
# epsilon(delta) = min_alpha [ rdp(alpha) + log((alpha-1)/(alpha*delta)) ].
# ---------------------------------------------------------------------------
def rdp_to_eps(rdp_values, alphas, delta):
    best = INF
    best_alpha = None
    for r, a in zip(rdp_values, alphas):
        if math.isinf(r):
            continue
        cand = r + math.log((a - 1.0) / (a * delta))
        if cand < best:
            best, best_alpha = cand, a
    return best, best_alpha


def main():
    orders = [1.5, 2.5, 5.0, 50.0, 100.0, INF]

    # Hard-coded expected vectors from rdp_privacy_accountant_test.py.
    cases = [
        # (label, p, k, expected_replace_special, expected_replace_one)
        ("small_eps  p=0.3 k=10", 0.3, 10,
         [1.5030552584146897, 1.7801182478869704, 1.9091969256833639,
          1.9814516798923105, 1.9846954517418232, 1.9878743481543455],
         [2.6946320226546314, 2.983865364028855, 3.11316970070507,
          3.1854244842182466, 3.1886682560677593, 3.1918471524802814]),
        ("medium_eps p=0.05 k=20", 0.05, 20,
         [2.8985312222056674, 2.9615414620514047, 2.982908949957726,
          2.994685471627712, 2.9952141594692665, 2.995732273553991],
         [5.850317703374384, 5.910360162307462, 5.930633082131939,
          5.94180620835157, 5.942307807732949, 5.942799375126701]),
        ("large_eps  p=0.01 k=3", 0.01, 3,
         [3.851345343526459, 4.334924907685137, 4.503803908976894,
          4.596895387863428, 4.601074578835478, 4.605170185988092],
         [5.684126770932727, 5.692634596034571, 5.695421239467805,
          5.696956976543137, 5.697025920968522, 5.697093486505405]),
    ]

    print("=" * 78)
    print("PART 1  direct Renyi divergence vs library closed forms vs test vectors")
    print("=" * 78)
    max_err = 0.0
    for label, p, k, exp_special, exp_one in cases:
        print(f"\n{label}")
        got_special_d = [rdp_replace_special_direct(p, k, a) for a in orders]
        got_special_f = [rdp_replace_special_formula(p, k, a) for a in orders]
        got_one_d = [rdp_replace_one_direct(p, k, a) for a in orders]
        got_one_f = [rdp_replace_one_formula(p, k, a) for a in orders]
        for name, got_d, got_f, exp in (
            ("REPLACE_SPECIAL", got_special_d, got_special_f, exp_special),
            ("REPLACE_ONE    ", got_one_d, got_one_f, exp_one),
        ):
            err = max(abs(a - b) for a, b in zip(got_d, got_f))
            terr = max(abs(a - b) for a, b in zip(got_f, exp))
            max_err = max(max_err, err, terr)
            print(f"  {name}: max|direct-formula|={err:.2e}  "
                  f"max|formula-testvector|={terr:.2e}")
        print(f"  RDP special @orders {orders[:-1]}+inf: "
              f"{[round(v, 4) for v in got_special_f]}")
        print(f"  RDP one     @orders {orders[:-1]}+inf: "
              f"{[round(v, 4) for v in got_one_f]}")
    print(f"\nGLOBAL max discrepancy (all three methods): {max_err:.2e}")

    print("\n" + "=" * 78)
    print("PART 2  pure-DP (alpha -> inf) epsilon limits and closed-form checks")
    print("=" * 78)
    p, k = 0.1, 10
    eps_one = math.log(k / p - k + 1)
    eps_special = max(math.log(k * (1 - p) + p), -math.log(p))
    print(f"p={p}, k={k}")
    print(f"  REPLACE_ONE     inf-order RDP = log(k/p-k+1)        = {eps_one:.15f}")
    print(f"  test vector expects                                  = 4.51085950651685")
    print(f"  REPLACE_SPECIAL inf-order RDP = max(log(k(1-p)+p),"
          f"-log p) = {eps_special:.15f}")
    print(f"  test vector expects                                  = 2.302585092994046")

    print("\n" + "=" * 78)
    print("PART 3  finite-order RDP gap and (epsilon, delta) on a dense grid")
    print("=" * 78)
    p, k = 0.3, 10
    dense_orders = [1 + i / 10 for i in range(1, 100)] + list(range(11, 64)) \
        + [128, 256, 512, 1024]
    rdp_s = [rdp_replace_special_formula(p, k, a) for a in dense_orders]
    rdp_o = [rdp_replace_one_formula(p, k, a) for a in dense_orders]
    gaps = [o - s for o, s in zip(rdp_o, rdp_s)]
    print(f"p={p}, k={k}")
    print(f"  RDP gap (one - special): min={min(gaps):.4f} "
          f"max={max(gaps):.4f}; always >= 0: {all(g >= -1e-12 for g in gaps)}")
    for delta in (1e-3, 1e-6, 1e-10):
        eps_s, a_s = rdp_to_eps(rdp_s, dense_orders, delta)
        eps_o, a_o = rdp_to_eps(rdp_o, dense_orders, delta)
        print(f"  delta={delta:g}: eps_special={eps_s:.4f} (alpha*={a_s})  "
              f"eps_one={eps_o:.4f} (alpha*={a_o})  "
              f"under-accounting if swapped={eps_o - eps_s:.4f}")

    print("\n" + "=" * 78)
    print("PART 4  boundary behavior")
    print("=" * 78)
    print("k=1 (single bucket), any p: ",
          rdp_replace_one_formula(0.1, 1, 2.0),
          rdp_replace_special_formula(0.1, 1, 2.0), "(both 0 -> NoOp)")
    print("p=1 (fully random), k=10:   ",
          rdp_replace_one_formula(1.0, 10, 2.0),
          rdp_replace_special_formula(1.0, 10, 2.0), "(both 0)")
    print("p=0 (no noise), k=10:       ",
          rdp_replace_one_formula(0.0, 10, 2.0),
          rdp_replace_special_formula(0.0, 10, 2.0), "(both inf -> non-private)")

    print("\n" + "=" * 78)
    print("PART 5  why the special bucket cannot be one of the k output buckets")
    print("=" * 78)
    # If someone claimed 'special' is a real output bucket with R(bot)=uniform,
    # adjacency x -> bot is then just REPLACE_ONE between x and bot; the correct
    # divergence is the (larger) replace-one value, not the replace-special one.
    p, k, alpha = 0.3, 10, 5.0
    claimed = rdp_replace_special_formula(p, k, alpha)
    actual = rdp_replace_one_formula(p, k, alpha)
    print(f"p={p}, k={k}, alpha={alpha}")
    print(f"  REPLACE_SPECIAL formula (assumes R(bot)=1/k, bot outside alphabet)"
          f" = {claimed:.6f}")
    print(f"  actual RDP if bot were an in-alphabet bucket (REPLACE_ONE truth) "
          f"= {actual:.6f}")
    print(f"  => using the special formula would under-report by "
          f"{actual - claimed:.6f} nats")


if __name__ == "__main__":
    main()
