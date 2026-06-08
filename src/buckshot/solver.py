"""Exact expectiminimax oracle for the no-item single-load endgame (spec §7).

This is the correctness oracle: it (a) sanity-checks the simulator's probability/turn
math, (b) bounds how good "optimal" is, and (c) lets us audit where a learned policy
diverges. It solves over the BELIEF state — the public counts (L live, B blank) with the
firing order hidden — so chance nodes branch on live/blank weighted by L/(L+B).

Scope (deliberate, per spec §7): one load, no items, no reload. The leaf when a load
empties with both players alive is worth `draw` (default 0.5). Item-aware solving is
future work; the engine's item rules are validated separately by the unit tests.

Value convention: `value` is player 0's expected SCORE = P(player 0 wins) + draw·P(draw),
making the game zero-sum (player 1's score = 1 − value), so minimax is well defined.
"""
from __future__ import annotations

from collections import namedtuple

from . import engine as E
from .config import GameConfig
from .dealer import Policy
from .state import GameState

# Local action codes that coincide with Action.SHOOT_SELF / SHOOT_OPPONENT (0 / 1).
SELF, OPP = 0, 1

# Belief state of the endgame.
Endgame = namedtuple("Endgame", "c0 c1 L B cur")

# A policy here is a function (c0, c1, L, B, cur) -> {action: probability}.
# Pass the string "optimal" instead to have that player play optimally (min/max).


def load_distribution(config: GameConfig) -> list[tuple[int, int, float]]:
    """The (live, blank, probability) distribution of a fresh load under `config` —
    mirrors `engine._load_magazine` (uniform total in [min,max], then the balanced or
    uniform live split). Used by the full-game solver's reload leaves."""
    n_tot = config.shells_max - config.shells_min + 1
    pt = 1.0 / n_tot
    dist: dict[tuple[int, int], float] = {}
    for total in range(config.shells_min, config.shells_max + 1):
        if config.balanced_shells:
            splits = [(total // 2, 1.0)] if total % 2 == 0 else [
                (total // 2, 0.5), (total // 2 + 1, 0.5)
            ]
        else:
            k = total - 1
            splits = [(live, 1.0 / k) for live in range(1, total)]
        for live, sp in splits:
            key = (live, total - live)
            dist[key] = dist.get(key, 0.0) + pt * sp
    return [(L, B, p) for (L, B), p in dist.items()]


class EndgameSolver:
    """Exact solver for the no-item game.

    Two horizons:
    - **single-load** (`minimax_value`, `optimal_action`): one load, leaf = `draw` when
      it empties with both alive. The verified correctness oracle (spec §7).
    - **full-game** (`full_value`, `full_optimal_action`): models reloads — a load-empty
      leaf transitions to a fresh load (same charges/turn). Exactly solvable because
      every load fires >=1 live, so charges strictly decrease each load. Requires
      `config=` (for the load distribution). This is the true no-item optimal.
    """

    def __init__(self, draw: float = 0.5, config: GameConfig | None = None):
        self.draw = draw
        self._mm: dict[Endgame, float] = {}  # cache for the minimax (optimal/optimal) tree
        self._load_dist = load_distribution(config) if config is not None else None
        # Who starts a fresh load after a reload (matches config.first_player_each_set):
        # None => continue with whoever's turn it is.
        self._reset_first = config.first_player_each_set if config is not None else None
        self._full: dict[Endgame, float] = {}
        self._w: dict[tuple[int, int, int], float] = {}

    # ---- public API -------------------------------------------------------- #
    def minimax_value(self, c0: int, c1: int, L: int, B: int, cur: int = 0) -> float:
        """Both players optimal. Returns player 0's expected score."""
        return self._solve(Endgame(c0, c1, L, B, cur), ("optimal", "optimal"), self._mm)

    def best_response_value(self, c0, c1, L, B, cur, opponent, agent: int = 0) -> float:
        """`agent` plays optimally; the other player follows the fixed `opponent`
        policy. Returns player 0's expected score."""
        strat = ["optimal", "optimal"]
        strat[1 - agent] = opponent
        return self._solve(Endgame(c0, c1, L, B, cur), tuple(strat), {})

    def evaluate(self, c0, c1, L, B, cur, pol0, pol1) -> float:
        """Both players follow fixed policies. Returns player 0's expected score."""
        return self._solve(Endgame(c0, c1, L, B, cur), (pol0, pol1), {})

    def optimal_action(self, c0, c1, L, B, cur) -> int:
        """The optimal SELF/OPP action for the current player (assuming both optimal)."""
        state = Endgame(c0, c1, L, B, cur)
        afters = {a: self._after(state, a, ("optimal", "optimal"), self._mm) for a in (SELF, OPP)}
        # Player 0 maximizes player-0 score; player 1 minimizes it. Tie -> SELF (safe).
        if cur == 0:
            return OPP if afters[OPP] > afters[SELF] else SELF
        return OPP if afters[OPP] < afters[SELF] else SELF

    # ---- full game (models reloads) ---------------------------------------- #
    def full_value(self, c0, c1, L, B, cur=0) -> float:
        """Player 0's exact win probability for the full no-item game (with reloads)."""
        if self._load_dist is None:
            raise ValueError("full-game solving needs EndgameSolver(config=...)")
        return self._fsolve(Endgame(c0, c1, L, B, cur))

    def full_initial_value(self, max_charges: int, cur: int = 0) -> float:
        """Value at the start of a round (a fresh load, both at `max_charges`)."""
        return self._wvalue(max_charges, max_charges, cur)

    def full_optimal_action(self, c0, c1, L, B, cur) -> int:
        afters = {a: self._fafter(Endgame(c0, c1, L, B, cur), a) for a in (SELF, OPP)}
        if cur == 0:
            return OPP if afters[OPP] > afters[SELF] else SELF
        return OPP if afters[OPP] < afters[SELF] else SELF

    def _fsolve(self, state: Endgame) -> float:
        if state in self._full:
            return self._full[state]
        c0, c1, L, B, cur = state
        if c0 <= 0:
            v = 0.0
        elif c1 <= 0:
            v = 1.0
        elif L + B == 0:
            # Load empty, both alive -> rack a new load. The new load's first turn is the
            # reset player (single-player) or continues with `cur` if no reset is configured.
            next_cur = self._reset_first if self._reset_first is not None else cur
            v = self._wvalue(c0, c1, next_cur)
        else:
            afters = {a: self._fafter(state, a) for a in (SELF, OPP)}
            v = max(afters.values()) if cur == 0 else min(afters.values())
        self._full[state] = v
        return v

    def _wvalue(self, c0, c1, cur) -> float:
        """Value of starting a fresh load at these charges. Well-founded: every load
        fires >=1 live, so this only ever recurses to strictly smaller charge totals."""
        key = (c0, c1, cur)
        if key in self._w:
            return self._w[key]
        v = sum(p * self._fsolve(Endgame(c0, c1, L, B, cur)) for (L, B, p) in self._load_dist)
        self._w[key] = v
        return v

    def _fafter(self, state: Endgame, action: int) -> float:
        c0, c1, L, B, cur = state
        n = L + B
        branches = []
        if L > 0:
            branches.append((True, L / n))
        if B > 0:
            branches.append((False, B / n))
        ev = 0.0
        for is_live, prob in branches:
            nc0, nc1 = c0, c1
            if is_live:
                target = cur if action == SELF else 1 - cur
                if target == 0:
                    nc0 -= 1
                else:
                    nc1 -= 1
            nL = L - 1 if is_live else L
            nB = B if is_live else B - 1
            keep = action == SELF and not is_live
            ncur = cur if keep else 1 - cur
            ev += prob * self._fsolve(Endgame(nc0, nc1, nL, nB, ncur))
        return ev

    # ---- recursion (single-load) ------------------------------------------- #
    def _solve(self, state: Endgame, strat, memo) -> float:
        if state in memo:
            return memo[state]
        c0, c1, L, B, cur = state
        if c0 <= 0:
            v = 0.0
        elif c1 <= 0:
            v = 1.0
        elif L + B == 0:
            v = self.draw
        else:
            afters = {a: self._after(state, a, strat, memo) for a in (SELF, OPP)}
            chooser = strat[cur]
            if chooser == "optimal":
                v = max(afters.values()) if cur == 0 else min(afters.values())
            else:
                dist = chooser(c0, c1, L, B, cur)
                v = sum(prob * afters[a] for a, prob in dist.items())
        memo[state] = v
        return v

    def _after(self, state: Endgame, action: int, strat, memo) -> float:
        """Expected value after `action`, averaging over the chambered shell's identity."""
        c0, c1, L, B, cur = state
        n = L + B
        branches = []
        if L > 0:
            branches.append((True, L / n))
        if B > 0:
            branches.append((False, B / n))
        ev = 0.0
        for is_live, prob in branches:
            nc0, nc1 = c0, c1
            if is_live:
                target = cur if action == SELF else 1 - cur
                if target == 0:
                    nc0 -= 1
                else:
                    nc1 -= 1
            nL = L - 1 if is_live else L
            nB = B if is_live else B - 1
            keep = action == SELF and not is_live
            ncur = cur if keep else 1 - cur
            ev += prob * self._solve(Endgame(nc0, nc1, nL, nB, ncur), strat, memo)
        return ev


# --------------------------------------------------------------------------- #
# Info-state policies (functions of the belief state) — for evaluation/cross-check.
# --------------------------------------------------------------------------- #
def always_opponent(c0, c1, L, B, cur):
    return {OPP: 1.0}


def always_self(c0, c1, L, B, cur):
    return {SELF: 1.0}


def greedy_ratio(c0, c1, L, B, cur):
    """Shoot the opponent when live >= blank, else shoot self. Deterministic."""
    return {OPP: 1.0} if L >= B else {SELF: 1.0}


# --------------------------------------------------------------------------- #
# Bridge to the engine: play the exact optimal no-item endgame.
# --------------------------------------------------------------------------- #
class OptimalEndgamePolicy(Policy):
    """Plays the solver's exact optimal SELF/OPP action. Valid only for no-item states
    (it ignores items/saw/cuffs); used to cross-check the solver against the engine."""

    def __init__(self, solver: EndgameSolver | None = None):
        self.solver = solver or EndgameSolver()

    def choose_action(self, state: GameState) -> int:
        return self.solver.optimal_action(
            state.charges[0], state.charges[1],
            state.live_remaining, state.blank_remaining,
            state.current_player,
        )


class OptimalFullPolicy(Policy):
    """Plays the exact full-game (reload-aware) no-item optimal. Needs a solver built
    with the matching config: `EndgameSolver(config=cfg)`. The true no-item ceiling."""

    def __init__(self, solver: EndgameSolver):
        if solver._load_dist is None:
            raise ValueError("OptimalFullPolicy needs EndgameSolver(config=...)")
        self.solver = solver

    def choose_action(self, state: GameState) -> int:
        return self.solver.full_optimal_action(
            state.charges[0], state.charges[1],
            state.live_remaining, state.blank_remaining,
            state.current_player,
        )
