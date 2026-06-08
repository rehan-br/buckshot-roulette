# Buckshot Roulette Agent

An ML agent that plays **Buckshot Roulette** via screen capture → trained policy →
mouse/keyboard. The policy is trained entirely in a fast, seeded simulator and only
meets the real game at deployment.

Game-mechanics fidelity and the verified strategy digest live in
[`docs/strategy.md`](./docs/strategy.md) — read it for engine-fidelity notes, the
optimal item orderings, and how the trained policy is expected to behave.

## Status

Milestones 1–2 complete: a deterministic, fully unit-tested simulator (the full 9-item
roster, all of spec §3) and a code-faithful heuristic Dealer + baselines, plus an exact
expectiminimax solver for the no-item endgame (spec §7). **104 tests pass.**

## Quickstart

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt   # Windows: .venv\Scripts\python.exe
.venv/bin/python -m pytest
```

```python
from buckshot import play_match, HeuristicDealer, RandomPolicy
print(play_match((HeuristicDealer(), RandomPolicy()), games=2000))
```

### Query the exact solver

For the no-item endgame you can ask the solver for the optimal move and the current
player's win probability directly from the command line:

```bash
# 2 charges each, a load of 3 live + 2 blank, player 0 to act:
.venv/bin/python -m buckshot.solve --c0 2 --c1 2 --live 3 --blank 2
```

It prints the optimal action (`SHOOT_SELF` / `SHOOT_OPPONENT`) and the expected score
for player 0. Add `--full` to use the reload-aware full-game solver instead of the
single-load endgame.

## Layout

- `src/buckshot/` — the simulator core (engine, state, items, dealer, solver, encoder).
- `tests/` — 104 unit tests covering shells, items, turn logic, masking, determinism,
  the Gym wrapper, and the solver-vs-engine cross-check.
- `docs/strategy.md` — strategy + game-mechanics reference.
