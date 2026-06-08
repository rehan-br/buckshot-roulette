"""Human-readable rendering of a GameState + a turn-by-turn game watcher (spec §8).

`render_state` is the text "debug HUD": it shows everything the agent can see (and,
with reveal_hidden, the true shell order for debugging). It works on ANY GameState —
a simulated one now, or a perceived one from the real screen later — which is exactly
the overlay the spec wants for verifying perception.

`watch_game` plays two policies and narrates every decision so you can *watch* the
model play the Dealer and confirm it behaves correctly before going to the real game.
"""
from __future__ import annotations

from . import engine as E
from .config import GameConfig
from .dealer import Policy
from .state import GameState
from .types import Action, Item, ShellType, other

_ITEM_SHORT = {
    Item.CIGARETTES: "cigs", Item.HAND_SAW: "saw", Item.MAGNIFYING_GLASS: "glass",
    Item.BEER: "beer", Item.HANDCUFFS: "cuffs", Item.ADRENALINE: "adren",
    Item.BURNER_PHONE: "phone", Item.EXPIRED_MEDICINE: "meds", Item.INVERTER: "invert",
}
_ACTION_SHORT = {
    Action.SHOOT_SELF: "shoot SELF", Action.SHOOT_OPPONENT: "shoot OPPONENT",
    Action.USE_CIGARETTES: "use cigarettes", Action.USE_HAND_SAW: "use hand-saw",
    Action.USE_MAGNIFYING_GLASS: "use magnifying glass", Action.USE_BEER: "use beer",
    Action.USE_HANDCUFFS: "use handcuffs", Action.USE_ADRENALINE: "use adrenaline",
    Action.USE_BURNER_PHONE: "use burner phone", Action.USE_EXPIRED_MEDICINE: "use expired medicine",
    Action.USE_INVERTER: "use inverter",
}


def describe_action(action: int) -> str:
    return _ACTION_SHORT.get(Action(action), f"action {action}")


def _items_str(counts: list[int]) -> str:
    parts = []
    for it in Item:
        c = counts[it]
        if c:
            parts.append(_ITEM_SHORT[it] + (f" x{c}" if c > 1 else ""))
    return ", ".join(parts) if parts else "(none)"


def _shell_word(s: ShellType | None) -> str:
    return "unknown" if s is None else ("LIVE" if s == ShellType.LIVE else "blank")


def render_state(state: GameState, agent_id: int = 0, reveal_hidden: bool = False) -> str:
    me, opp = agent_id, other(agent_id)
    if state.winner is not None:
        turn = "ROUND OVER -> winner: " + ("AGENT" if state.winner == me else "DEALER")
    else:
        turn = "AGENT" if state.current_player == me else "DEALER"

    L, B, N = state.live_remaining, state.blank_remaining, state.total_remaining
    bar = ("".join("L" if s == ShellType.LIVE else "." for s in state.shells)
           if reveal_hidden else "L" * L + "." * B)

    lines = [
        f"+-- Buckshot  set {state.set_index}  turn: {turn} " + "-" * 8,
        f"| shells: {N} left  [{bar}]  live={L} blank={B}  p(live)={state.p_live():.2f}",
        f"| chamber known to agent: {_shell_word(state.known_current(me))}",
    ]
    fut = state.knowledge[me].future
    if fut:
        lines.append("| agent future-knowledge: "
                     + ", ".join(f"+{o}:{_shell_word(v)[0].upper()}" for o, v in sorted(fut.items())))
    lines += [
        f"| saw:{'ON' if state.saw_active else 'off'}  "
        f"agent_cuffed:{'Y' if state.cuffed[me] else 'n'}  "
        f"dealer_cuffed:{'Y' if state.cuffed[opp] else 'n'}",
        f"| AGENT  HP {state.charges[me]}/{state.max_charges}  items: [{_items_str(state.items[me])}]",
        f"| DEALER HP {state.charges[opp]}/{state.max_charges}  items: [{_items_str(state.items[opp])}]",
        "+" + "-" * 40,
    ]
    return "\n".join(lines)


def narrate_events(events: list, agent_id: int = 0) -> list[str]:
    """Turn engine StepResult events into readable lines, from the agent's viewpoint."""
    def who(p):
        return "AGENT" if p == agent_id else "DEALER"

    out = []
    for e in events:
        t = e["type"]
        if t == "shot":
            target = "SELF" if e["shooter"] == e["target"] else who(e["target"])
            shell = "LIVE" if e["shell"] == ShellType.LIVE else "blank"
            dmg = f" (-{e['damage']})" if e["damage"] else " (no damage)"
            out.append(f"{who(e['shooter'])} fires at {target}: {shell}{dmg}")
        elif t == "peek":
            out.append(f"{who(e['player'])} peeks chamber: {_shell_word(ShellType(e['shell']))}")
        elif t == "saw":
            out.append(f"{who(e['player'])} saws the barrel (next shot deals 2)")
        elif t == "beer":
            out.append(f"{who(e['player'])} ejects a {_shell_word(ShellType(e['shell']))} shell")
        elif t == "cuff":
            out.append(f"{who(e['player'])} handcuffs {who(e['target'])}")
        elif t == "heal":
            out.append(f"{who(e['player'])} smokes (+{e['amount']} HP)")
        elif t == "medicine":
            out.append(f"{who(e['player'])} takes expired medicine: {e['result']} ({e['amount']})")
        elif t == "invert":
            out.append(f"{who(e['player'])} inverts the chamber")
        elif t == "burner":
            out.append(f"{who(e['player'])} burner-phones shell +{e['offset']}: "
                       f"{_shell_word(ShellType(e['shell']))}")
        elif t == "adrenaline":
            out.append(f"{who(e['player'])} adrenaline-steals {_ITEM_SHORT[Item(e['stole'])]}")
    return out


def watch_game(
    agent: Policy,
    opponent: Policy,
    seed: int | None = None,
    config: GameConfig | None = None,
    first_player: int = 0,
    reveal: bool = False,
    out=print,
) -> int:
    """Play agent (seat 0) vs opponent (seat 1) and narrate every decision. Returns the
    winner. `out` is the sink (default print); pass a list's .append to capture."""
    state = E.new_round(config=config, seed=seed, first_player=first_player)
    out(render_state(state, 0, reveal))
    while state.winner is None:
        actor = state.current_player
        action = (agent if actor == 0 else opponent).choose_action(state)
        res = E.step(state, action)
        out(f"\n[{'AGENT' if actor == 0 else 'DEALER'}] {describe_action(action)}")
        for line in narrate_events(res.events, 0):
            out("    " + line)
        if action in (Action.SHOOT_SELF, Action.SHOOT_OPPONENT) or state.winner is not None:
            out(render_state(state, 0, reveal))
    out(f"\n==> {'AGENT' if state.winner == 0 else 'DEALER'} WINS")
    return state.winner
