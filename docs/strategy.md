# Buckshot Roulette — Strategy Reference (for simulator validation + RL)

Digest of the verified strategy-research pass. **Headline: our engine already supports
every documented combo and the optimal item-ordering**, and an action audit shows the
trained policy uses them (51% item actions, 58.5% of turns chain an item before the shot).
Use this to (a) confirm fidelity, (b) sanity-check the policy, (c) shape curriculum.

## Item combos (sequence · precondition · payoff) — all supported by the engine

| Combo | Precondition | Payoff |
|---|---|---|
| **Peek → Saw → shoot opp** | shell unknown; have saw | guaranteed 2 dmg if peek shows live (abort saw if blank) |
| **Saw on a deduced live** | `known_current==LIVE` (no blanks left / last shell) | 2 dmg, zero info cost |
| **Handcuffs → shoot opp** | opp not cuffed | opp skips → two of your actions back-to-back (tempo) |
| **Cuff → self-blank (keep turn)** | known blank to self-shoot | double tempo: keep your turn *and* opp loses one |
| **Inverter on a known shell** | shell known (peek or deduction) | blank→live to attack, OR live→blank to self-shoot safely & keep turn |
| **Invert known-live → self-shoot → shoot opp** | two lives / survival line | survive the 2-live trap, still land a live (unit-tested) |
| **Peek → invert → saw** | unknown shell, all three items | turn a dead turn into a guaranteed kill |
| **Beer to eject a known blank / dig** | `known_current != LIVE`, ≥2 shells | discard unwanted shell, improve live odds, gain info |
| **Adrenaline steal-and-use** | opp has a usable non-adrenaline item | deny + use it now (steal cigs to heal, cuffs to cuff, saw on a live) |
| **Burner Phone → plan** | ≥2 shells | learn a future shell → line up later free self-blanks / known-live saws |
| **Cigarettes first, Medicine as backup** | damaged | safe +1, then risky 50/50 (never at 1 HP) |

## Optimal item ordering within a turn — "gather info first, then commit"

**Information (peek / burner) → control (handcuffs) → conditional (inverter, only on a
known shell) → damage commit (saw, only on a confirmed live) → exactly one shot.**
The engine enforces the spirit of this via `mask_wasteful`: it masks re-peeking a known
shell, a second saw, burner with <2 shells, and smoke/medicine at full HP. The
`HeuristicDealer` follows this fixed greedy chain, and (per the saw-fix) commits to the
opponent immediately once the barrel is sawed.

## Turn-order interplay

- **Keep-turn chaining:** self+blank keeps the turn, so you can stack multiple item
  actions in one turn (the combos above). Only blanks let you chain.
- **First-move-each-set edge (single-player):** a reload hands the first turn back to the
  player and clears cuffs (`first_player_each_set=0`) — a real, exploitable tempo gain.
- **Public-count information leakage:** firing a live changes the public live/blank count,
  which the Dealer then plays — e.g. with two lives, shooting the dealer tells it the last
  shell is live and it shoots you. The policy learns this by training vs the faithful Dealer.
- **Parity:** because opponent-directed shots alternate the turn, the remaining-shell parity
  affects who is "on" for the decisive shell — worth reasoning about late in a load.

## Item value (rough tiers) & shoot-self-vs-opponent

- **Strong:** Magnifying Glass (information), Hand Saw (burst on known live), Handcuffs
  (tempo), Adrenaline (flexible deny+use). **Situational:** Inverter, Burner Phone, Beer.
  **Weakest:** Expired Medicine (50/50 gamble — only when desperate and not at 1 HP).
- **Shoot self vs opponent:** if the chamber is known, act on it (blank→self to keep turn,
  live→opponent, ideally sawed). If unknown, shoot the opponent when live≥blank, else self;
  on the last shell the type is public, so always play it correctly.

## Simulator / training implications

- **Fidelity: confirmed** — every combo above maps to existing engine mechanics; the
  inverter knowledge-carry fix (`pre_known`) is what makes the invert combos real.
- **Curriculum ideas (future):** start from item-rich, few-shell positions to force combo
  discovery; or add a small shaped bonus for landing sawed-live hits / successful cuprobes,
  annealed out. Current terminal-reward training already discovers the combos, so this is
  optional polish.
- Full raw per-facet research (with sources) is in the `research-buckshot-strategy`
  workflow transcript under the session directory.
