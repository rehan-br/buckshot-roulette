"""Spec §8 — the state renderer (debug HUD) and game watcher."""
from buckshot import HeuristicDealer, RandomPolicy, ShellType
from buckshot.render import describe_action, narrate_events, render_state, watch_game
from buckshot.testkit import controlled_state
from buckshot.types import Action, Item


def test_render_state_shows_key_fields():
    s = controlled_state(shells="LLB", charges=[3, 2], max_charges=4, current_player=0,
                         items0={Item.HAND_SAW: 1, Item.BEER: 2}, items1={Item.CIGARETTES: 1})
    text = render_state(s, agent_id=0)
    assert "AGENT  HP 3/4" in text
    assert "DEALER HP 2/4" in text
    assert "live=2 blank=1" in text
    assert "saw" in text and "beer x2" in text
    assert "turn: AGENT" in text


def test_render_hides_order_unless_revealed():
    s = controlled_state(shells="LB", current_player=0)
    # Default: only counts (order hidden) — the bar is sorted lives-then-blanks.
    assert "[L.]" in render_state(s, 0, reveal_hidden=False)
    # Revealed: the true order is shown.
    s2 = controlled_state(shells="BL", current_player=0)
    assert "[.L]" in render_state(s2, 0, reveal_hidden=True)


def test_render_reports_winner():
    s = controlled_state(shells="LB", current_player=0)
    s.winner = 0
    assert "winner: AGENT" in render_state(s, 0)


def test_narrate_events_readable():
    events = [
        {"type": "saw", "player": 0},
        {"type": "shot", "shooter": 0, "target": 1, "shell": int(ShellType.LIVE), "damage": 2},
    ]
    lines = narrate_events(events, agent_id=0)
    assert any("saws the barrel" in ln for ln in lines)
    assert any("AGENT fires at DEALER: LIVE (-2)" in ln for ln in lines)


def test_describe_action():
    assert describe_action(Action.SHOOT_OPPONENT) == "shoot OPPONENT"
    assert describe_action(Action.USE_INVERTER) == "use inverter"


def test_watch_game_runs_and_narrates():
    lines = []
    winner = watch_game(HeuristicDealer(), RandomPolicy(), seed=1, out=lines.append)
    assert winner in (0, 1)
    text = "\n".join(lines)
    assert "Buckshot" in text          # rendered at least one HUD
    assert "WINS" in text              # narrated the result
    assert any("[" in ln and "]" in ln for ln in lines)
