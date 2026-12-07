"""
ensemble.py — Weighted-vote ensemble over the four RL agents.

Each agent votes for HOLD / BUY / SELL; its vote counts with its weight. The
action with the largest total weight wins and that total is the confidence.

Weights come from (in priority order) an explicit argument, the file written
by the retrainer (models/ensemble_weights.json), or config defaults, and are
renormalized over the agents that actually loaded.
"""

import json
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

from config import config
from env import ACTION_NAMES, BUY, HOLD, SELL, StockTradingEnv
from logger import get_logger

logger = get_logger(__name__)

AGENT_NAMES = ["ppo", "dqn", "ddqn", "a2c"]


# ─────────────────────────────────────────────────────────────────────────────
# WEIGHT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def load_weights(path: str = None) -> Dict[str, float]:
    """Persisted weights merged over config defaults (so no agent goes missing)."""
    path = path or config.ensemble.weights_file
    weights = dict(config.ensemble.weights)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            weights.update({k: float(v) for k, v in saved.items() if k in AGENT_NAMES})
        except Exception as e:
            logger.warning(f"Could not load ensemble weights from {path}: {e}")
    return weights


def save_weights(weights: Dict[str, float], path: str = None) -> None:
    path = path or config.ensemble.weights_file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: round(float(v), 6) for k, v in weights.items()}, f, indent=2)


def weights_from_sharpe(
    sharpe_scores: Dict[str, float],
    previous: Optional[Dict[str, float]] = None,
    temperature: float = 2.0,
) -> Dict[str, float]:
    """
    Turn per-agent Sharpe ratios into ensemble weights with a softmax.

    Agents that were not re-evaluated keep their previous share. Every agent
    keeps at least config.ensemble.min_weight so none is silenced for good.
    """
    previous = dict(previous or load_weights())
    if not sharpe_scores:
        return previous

    names = list(sharpe_scores)
    # Sharpe on a few validation days is noisy; clipping keeps one lucky
    # agent from taking the whole ensemble.
    s = np.array([np.clip(sharpe_scores[n], -3.0, 3.0) for n in names], dtype=float)
    soft = np.exp((s - s.max()) / temperature)
    soft /= soft.sum()

    # Share of the total weight currently held by the re-evaluated agents
    prev_total = sum(previous.get(n, 0.0) for n in AGENT_NAMES) or 1.0
    evaluated_share = sum(previous.get(n, 0.0) for n in names) / prev_total
    if evaluated_share <= 0:
        evaluated_share = len(names) / len(AGENT_NAMES)

    new = {n: previous.get(n, 0.0) / prev_total for n in AGENT_NAMES if n not in names}
    for n, w in zip(names, soft):
        new[n] = w * evaluated_share

    # Guarantee the floor exactly: w = floor + (1 - n*floor) * share
    floor = min(config.ensemble.min_weight, 1.0 / len(new))
    total = sum(new.values()) or 1.0
    return {k: float(floor + (1 - len(new) * floor) * v / total) for k, v in new.items()}


# ─────────────────────────────────────────────────────────────────────────────
# ENSEMBLE ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class EnsembleEngine:

    def __init__(self, models: Dict[str, Any], weights: Optional[Dict[str, float]] = None):
        if not models:
            raise ValueError("EnsembleEngine needs at least one model")
        self.models = models
        self.weights = dict(weights) if weights is not None else load_weights()

        active = {k: max(0.0, float(self.weights.get(k, 0.0))) for k in self.models}
        total = sum(active.values())
        if total < 1e-9:
            logger.warning("Ensemble weights are all zero for loaded models; using equal weights.")
            active = {k: 1.0 for k in self.models}
            total = float(len(active))
        self.active_weights = {k: v / total for k, v in active.items()}

        logger.info(
            f"Ensemble initialized with {len(self.models)} agents | weights: "
            + ", ".join(f"{k}={v:.2f}" for k, v in self.active_weights.items())
        )

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> Tuple[int, float, Dict]:
        vote_scores = {HOLD: 0.0, BUY: 0.0, SELL: 0.0}
        agent_actions = {}

        for name, model in self.models.items():
            weight = self.active_weights.get(name, 0.0)
            if weight <= 0.0:
                continue
            try:
                action, _ = model.predict(obs, deterministic=deterministic)
                action = int(np.clip(int(np.asarray(action).flatten()[0]), HOLD, SELL))
                agent_actions[name] = {
                    "action": action, "action_name": ACTION_NAMES[action], "weight": weight,
                }
            except Exception as e:
                logger.warning(f"Agent '{name}' prediction failed: {e}. Counting as HOLD.")
                action = HOLD
                agent_actions[name] = {
                    "action": HOLD, "action_name": "HOLD", "weight": weight, "error": str(e),
                }
            vote_scores[action] += weight

        # Highest weighted vote wins. Any tie (incl. BUY vs SELL) resolves to
        # HOLD: conflicting signals are not a reason to trade.
        top = max(vote_scores.values())
        leaders = [a for a, v in vote_scores.items() if abs(v - top) < 1e-9]
        final_action = leaders[0] if len(leaders) == 1 else HOLD
        confidence = vote_scores[final_action]

        breakdown = {
            "vote_scores": {ACTION_NAMES[k]: round(v, 4) for k, v in vote_scores.items()},
            "agent_votes": agent_actions,
            "final_action": ACTION_NAMES[final_action],
            "confidence": round(confidence, 4),
        }
        return final_action, confidence, breakdown

    def update_weights_from_sharpe(self, sharpe_scores: Dict[str, float]) -> Dict[str, float]:
        """Recompute weights from Sharpe ratios and apply them to this engine."""
        self.weights = weights_from_sharpe(sharpe_scores, previous=self.weights)
        active = {k: self.weights.get(k, 0.0) for k in self.models}
        total = sum(active.values()) or 1.0
        self.active_weights = {k: v / total for k, v in active.items()}
        logger.info(f"Ensemble weights updated from Sharpe ratios: {self.active_weights}")
        return self.weights


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_all_models(env: StockTradingEnv) -> Dict[str, Any]:
    """
    Load every trained agent found in config.train.models_dir.

    Agents whose observation size doesn't match the current environment
    (i.e. trained with an older feature set) are skipped with a warning.
    """
    from train_dqn import DoubleDQNAgent, load_dqn
    from train_ppo import load_a2c, load_ppo

    models_dir = config.train.models_dir
    expected_dim = env.observation_space.shape[0]
    models: Dict[str, Any] = {}

    def check_dim(name: str, dim: int) -> bool:
        if dim != expected_dim:
            logger.warning(
                f"Skipping {name}: trained on {dim}-dim states, current env has "
                f"{expected_dim}. Retrain with `python src/train_all.py`."
            )
            return False
        return True

    for name, loader in (("ppo", load_ppo), ("a2c", load_a2c), ("dqn", load_dqn)):
        path = os.path.join(models_dir, f"{name}_stock")
        if not os.path.exists(path + ".zip"):
            logger.warning(f"{name} model not found at {path}.zip")
            continue
        try:
            model = loader(path, env)
            if check_dim(name, model.observation_space.shape[0]):
                models[name] = model
                logger.info(f"Loaded {name}")
        except Exception as e:
            logger.warning(f"Failed to load {name}: {e}")

    ddqn_path = os.path.join(models_dir, "ddqn_stock.pt")
    if os.path.exists(ddqn_path):
        try:
            agent = DoubleDQNAgent.load(ddqn_path)
            if check_dim("ddqn", agent.state_dim):
                models["ddqn"] = agent
                logger.info("Loaded ddqn")
        except Exception as e:
            logger.warning(f"Failed to load ddqn: {e}")
    else:
        logger.warning(f"ddqn model not found at {ddqn_path}")

    if not models:
        logger.error("No models loaded! Train them first: python src/train_all.py")
    else:
        logger.info(f"Loaded {len(models)} models: {list(models)}")
    return models


def build_ensemble(env: StockTradingEnv) -> Optional[EnsembleEngine]:
    models = load_all_models(env)
    return EnsembleEngine(models) if models else None
