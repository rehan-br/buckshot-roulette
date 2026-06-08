"""Spec §7 — the expectimax oracle: exact, and consistent with the engine.

Verification strategy:
- Policy-evaluation is cross-checked against independent brute-force enumeration over
  every distinct shell ordering (validates the chance/turn recursion).
- Optimal play is checked on hand-computed cases, by symmetry, and by monotonicity.
- The whole thing is cross-checked against the real engine by Monte Carlo: optimal-vs-
  optimal self-play (no items, single load) must match the solver's exact value.
"""
import itertools
import random

from buckshot import (
    GameConfig,
    GreedyPolicy,
    HeuristicDealer,
    RandomPolicy,
    new_round,
    play_match,
    step,
)
from buckshot.solver import (
    OPP,
    SELF,
    EndgameSolver,
    OptimalEndgamePolicy,
    OptimalFullPolicy,
    always_opponent,
    always_self,
    greedy_ratio,
)


# ---- independent brute-force reference (fixed deterministic policies) --------- #
def _distinct_orders(L, B):
    return set(itertools.permutations([1] * L + [0] * B))


def _play_reduced(order, c0, c1, cur, pol0, pol1, draw=0.5):
    charges = [c0, c1]
    shells = list(order)
    while shells and charges[0] > 0 and charges[1] > 0:
        L = sum(shells)
        B = len(shells) - L
        dist = (pol0 if cur == 0 else pol1)(charges[0], charges[1], L, B, cur)
        a = max(dist, key=dist.get)
        shell = shells.pop(0)
        if a == SELF:
            if shell == 1:
                charges[cur] -= 1
                cur = 1 - cur
        else:
            if shell == 1:
                charges[1 - cur] -= 1
            cur = 1 - cur
    if charges[0] <= 0:
        return 0.0
    if charges[1] <= 0:
        return 1.0
    return draw


def _brute(c0, c1, L, B, cur, pol0, pol1):
    orders = _distinct_orders(L, B)
    return sum(_play_reduced(o, c0, c1, cur, pol0, pol1) for o in orders) / len(orders)


POLICIES = [always_self, always_opponent, greedy_ratio]
STATES = [(1, 1, 1, 1, 0), (2, 2, 2, 2, 0), (2, 1, 3, 2, 0), (3, 2, 2, 3, 1), (2, 2, 1, 4, 0)]


def test_evaluate_matches_bruteforce_for_fixed_policies():
    s = EndgameSolver(draw=0.5)
    for (c0, c1, L, B, cur) in STATES:
        for p0 in POLICIES:
            for p1 in POLICIES:
                got = s.evaluate(c0, c1, L, B, cur, p0, p1)
                ref = _brute(c0, c1, L, B, cur, p0, p1)
                assert abs(got - ref) < 1e-9, (c0, c1, L, B, cur, p0.__name__, p1.__name__, got, ref)


# ---- hand-computed optimal cases -------------------------------------------- #
def test_optimal_known_small_cases():
    s = EndgameSolver(draw=0.5)
    # Only a live shell: current player shoots the opponent and wins.
    assert s.minimax_value(1, 1, 1, 0, 0) == 1.0
    assert s.optimal_action(1, 1, 1, 0, 0) == OPP
    # Only a blank: nobody can deal damage -> draw.
    assert s.minimax_value(1, 1, 0, 1, 0) == 0.5
    # One live + one blank, 1 charge each: it works out to an even 0.5.
    assert abs(s.minimax_value(1, 1, 1, 1, 0) - 0.5) < 1e-12


def test_value_is_a_probability():
    s = EndgameSolver()
    for (c0, c1, L, B, cur) in STATES:
        v = s.minimax_value(c0, c1, L, B, cur)
        assert 0.0 <= v <= 1.0


def test_symmetry_first_player_split():
    # With equal charges, value(cur=0) + value(cur=1) == 1 (relabel the players).
    s = EndgameSolver()
    for c in (1, 2, 3):
        for L in range(1, 4):
            for B in range(1, 4):
                v0 = s.minimax_value(c, c, L, B, 0)
                v1 = s.minimax_value(c, c, L, B, 1)
                assert abs(v0 + v1 - 1.0) < 1e-9, (c, L, B, v0, v1)


def test_optimal_opponent_is_hardest():
    # You do at least as well against a fixed (weaker) opponent as against an optimal one.
    s = EndgameSolver()
    for (c0, c1, L, B, cur) in STATES:
        mm = s.minimax_value(c0, c1, L, B, cur)
        for opp in POLICIES:
            br = s.best_response_value(c0, c1, L, B, cur, opponent=opp, agent=0)
            assert br >= mm - 1e-9, (c0, c1, L, B, cur, opp.__name__, br, mm)


# ---- engine cross-check: exact value == Monte-Carlo optimal self-play -------- #
def _exact_initial_value(cfg, solver):
    """Exact expected score for player 0 at the start of a no-item round, over cfg's
    charge + (balanced) load distribution, agent moving first."""
    n_mc = cfg.charge_max - cfg.charge_min + 1
    n_tot = cfg.shells_max - cfg.shells_min + 1
    total_v = 0.0
    for mc in range(cfg.charge_min, cfg.charge_max + 1):
        for total in range(cfg.shells_min, cfg.shells_max + 1):
            if total % 2 == 0:
                splits = [(total // 2, 1.0)]
            else:
                splits = [(total // 2, 0.5), (total // 2 + 1, 0.5)]
            for live, sp in splits:
                blank = total - live
                v = solver.minimax_value(mc, mc, live, blank, 0)
                total_v += v * (1.0 / n_mc) * (1.0 / n_tot) * sp
    return total_v


def test_solver_matches_engine_montecarlo():
    cfg = GameConfig(enable_items=False)  # balanced_shells stays True (matches _exact)
    solver = EndgameSolver(draw=0.5)
    exact = _exact_initial_value(cfg, solver)

    pol = OptimalEndgamePolicy(solver)
    master = random.Random(20240605)
    n, acc = 6000, 0.0
    for _ in range(n):
        state = new_round(config=cfg, rng=random.Random(master.random()), first_player=0)
        start_set = state.set_index
        outcome = 0.5  # load emptied with both alive -> draw (matches the solver leaf)
        while state.winner is None:
            step(state, pol.choose_action(state))
            if state.winner is not None:
                outcome = 1.0 if state.winner == 0 else 0.0
                break
            if state.set_index > start_set:  # a reload happened -> stop, count as draw
                break
        acc += outcome
    mc = acc / n
    assert abs(mc - exact) < 0.03, f"exact={exact:.4f} mc={mc:.4f}"


# ---- full-game (reload-aware) no-item solver -------------------------------- #
def _full_exact_initial(cfg, solver):
    n_mc = cfg.charge_max - cfg.charge_min + 1
    return sum(solver.full_initial_value(mc, 0) for mc in range(cfg.charge_min, cfg.charge_max + 1)) / n_mc


def test_full_value_is_a_probability():
    cfg = GameConfig(enable_items=False)
    s = EndgameSolver(config=cfg)
    for mc in (2, 3, 4):
        for L in range(1, 5):
            for B in range(1, 5):
                assert 0.0 <= s.full_value(mc, mc, L, B, 0) <= 1.0


def test_full_solver_matches_engine_montecarlo():
    cfg = GameConfig(enable_items=False)
    s = EndgameSolver(config=cfg)
    exact = _full_exact_initial(cfg, s)
    full = OptimalFullPolicy(s)
    # P0 always first so the empirical win-rate equals the exact game value.
    res = play_match((full, full), games=6000, seed=7, config=cfg, alternate_first=False)
    assert abs(res.p0_winrate - exact) < 0.03, (exact, res.p0_winrate)


def test_full_optimal_guarantees_game_value_vs_any_opponent():
    # Minimax: as player 0 (moving first), the full-optimal policy secures at least the
    # game value against ANY opponent.
    cfg = GameConfig(enable_items=False)
    s = EndgameSolver(config=cfg)
    exact = _full_exact_initial(cfg, s)
    full = OptimalFullPolicy(s)
    for opp, seed in [(GreedyPolicy(), 11), (HeuristicDealer(), 12), (RandomPolicy(), 13)]:
        wr = play_match((full, opp), games=4000, seed=seed, config=cfg, alternate_first=False).p0_winrate
        assert wr >= exact - 0.03, (type(opp).__name__, wr, exact)


def test_full_optimal_beats_single_load_optimal():
    # The full-game solver values inter-load charge leads; the single-load one doesn't.
    cfg = GameConfig(enable_items=False)
    s = EndgameSolver(config=cfg)
    wr = play_match(
        (OptimalFullPolicy(s), OptimalEndgamePolicy()), games=4000, seed=21, config=cfg
    ).p0_winrate
    assert wr > 0.6, wr
