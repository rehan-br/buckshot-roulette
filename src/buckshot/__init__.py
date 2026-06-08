"""Buckshot Roulette agent — simulator core (milestones 1-2).

Public surface used by tests and (later) the Gym wrapper, policy, and perception
layer. Import from here, e.g. `from buckshot import new_round, step, legal_actions`.
"""
from __future__ import annotations

from .config import GameConfig
from .dealer import GreedyPolicy, HeuristicDealer, Policy, RandomPolicy
from .encoder import (
    OBS_DIM,
    OBS_FIELDS,
    current_known_shell,
    encode_observation,
    encode_observation_dict,
)
from .engine import (
    IllegalActionError,
    StepResult,
    legal_actions,
    new_round,
    step,
)
from .render import describe_action, narrate_events, render_state, watch_game
from .simulate import GameResult, MatchResult, play_game, play_match
from .solver import (
    EndgameSolver,
    OptimalEndgamePolicy,
    OptimalFullPolicy,
    always_opponent,
    always_self,
    greedy_ratio,
    load_distribution,
)
from .state import GameState, Knowledge
# NOTE: BuckshotEnv lives in buckshot.env and is NOT imported here, so the simulator
# core stays importable without gymnasium. Use `from buckshot.env import BuckshotEnv`.
from .types import (
    MAX_ITEM_SLOTS,
    NUM_ACTIONS,
    NUM_ITEMS,
    Action,
    Item,
    ShellType,
    action_to_item,
    item_to_action,
    other,
)

__all__ = [
    "GameConfig",
    "GameState", "Knowledge",
    "Action", "Item", "ShellType",
    "NUM_ACTIONS", "NUM_ITEMS", "MAX_ITEM_SLOTS",
    "action_to_item", "item_to_action", "other",
    "new_round", "step", "legal_actions", "StepResult", "IllegalActionError",
    "encode_observation", "encode_observation_dict", "current_known_shell",
    "OBS_DIM", "OBS_FIELDS",
    "Policy", "RandomPolicy", "GreedyPolicy", "HeuristicDealer",
    "play_game", "play_match", "GameResult", "MatchResult",
    "render_state", "watch_game", "describe_action", "narrate_events",
    "EndgameSolver", "OptimalEndgamePolicy", "OptimalFullPolicy",
    "always_opponent", "always_self", "greedy_ratio", "load_distribution",
]
