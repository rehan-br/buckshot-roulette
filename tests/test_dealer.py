"""Spec §6 — the heuristic Dealer and baseline policies."""
from buckshot import (
    Action,
    GameConfig,
    GreedyPolicy,
    HeuristicDealer,
    RandomPolicy,
    ShellType,
    legal_actions,
    new_round,
    play_match,
    step,
)
from buckshot.testkit import controlled_state


def test_dealer_shoots_self_on_known_blank():
    s = controlled_state(shells="B", current_player=0)   # last shell, deducibly blank
    assert HeuristicDealer().choose_action(s) == Action.SHOOT_SELF


def test_dealer_shoots_opponent_on_known_live():
    s = controlled_state(shells="L", current_player=0)   # last shell, deducibly live
    assert HeuristicDealer().choose_action(s) == Action.SHOOT_OPPONENT


def test_dealer_plays_the_probabilities():
    high = controlled_state(shells="LLB", current_player=0)  # p_live = 2/3 > 0.5
    assert HeuristicDealer().choose_action(high) == Action.SHOOT_OPPONENT
    low = controlled_state(shells="LBB", current_player=0)   # p_live = 1/3 < 0.5
    assert HeuristicDealer().choose_action(low) == Action.SHOOT_SELF


def test_dealer_always_returns_a_legal_action_and_games_terminate():
    cfg = GameConfig()
    dealer = HeuristicDealer()
    for seed in range(150):
        s = new_round(config=cfg, seed=seed)
        steps = 0
        while s.winner is None and steps < 3000:
            a = dealer.choose_action(s)
            assert legal_actions(s)[a], f"dealer chose illegal action {a}"
            step(s, a)
            steps += 1
        assert s.winner is not None, "dealer self-play did not terminate"


def test_dealer_commits_to_opponent_after_sawing():
    # Regression: once the barrel is sawed the Dealer must shoot the opponent and use
    # NO further items, even when holding items that would otherwise fire (burner,
    # adrenaline, expired medicine). Mirrors the decompiled "saw + shoot opponent".
    from buckshot import Action, Item
    from buckshot.testkit import controlled_state

    s = controlled_state(
        shells="LBLB", charges=[3, 3], max_charges=4, current_player=0,
        items0={Item.BURNER_PHONE: 1, Item.ADRENALINE: 1, Item.EXPIRED_MEDICINE: 1},
        items1={Item.CIGARETTES: 1},
    )
    s.saw_active = True
    assert HeuristicDealer().choose_action(s) == Action.SHOOT_OPPONENT


def test_dealer_beats_random_decisively():
    res = play_match((HeuristicDealer(), RandomPolicy()), games=400, seed=1)
    assert res.p0_winrate > 0.6, str(res)


def test_greedy_beats_random():
    res = play_match((GreedyPolicy(), RandomPolicy()), games=400, seed=2)
    assert res.p0_winrate > 0.55, str(res)
