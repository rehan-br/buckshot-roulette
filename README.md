# Buckshot Roulette Agent

An ML agent that plays **Buckshot Roulette** via screen capture → trained policy →
mouse/keyboard. The policy is trained entirely in a fast, seeded simulator and only
meets the real game at deployment.

👉 **Start with [`CLAUDE.md`](./CLAUDE.md)** — it's the source-of-truth for status,
architecture, design decisions, and how to run things.
Game-mechanics fidelity reference: [`docs/game-mechanics.md`](./docs/game-mechanics.md).

## Status

Milestones 1–2 complete: a deterministic, fully unit-tested simulator (the full 9-item
roster, all of spec §3) and a code-faithful heuristic Dealer + baselines. **67 tests pass.**

## Quickstart

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt   # don't `--upgrade pip` in a Dropbox folder
./.venv/Scripts/python.exe -m pytest
```

```python
from buckshot import play_match, HeuristicDealer, RandomPolicy
print(play_match((HeuristicDealer(), RandomPolicy()), games=2000))
```
