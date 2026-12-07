"""
train_ppo.py — PPO and A2C agents (stable-baselines3).

`train_ppo` / `train_a2c` always build a fresh model unless `finetune=True`
is passed explicitly, in which case an existing checkpoint is loaded and
training continues (used by the sliding-window retrainer).
"""

import os

from stable_baselines3 import A2C, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import DummyVecEnv

from config import config
from env import StockTradingEnv
from logger import get_logger

logger = get_logger(__name__)


def _checkpoint_exists(path: str) -> bool:
    return os.path.exists(path + ".zip") or os.path.exists(path)


def _fit(
    algo_cls,
    name: str,
    env: StockTradingEnv,
    timesteps: int,
    save_path: str,
    finetune: bool,
    build_kwargs: dict,
    log_interval: int,
) -> BaseAlgorithm:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    vec_env = DummyVecEnv([lambda: env])

    if finetune and _checkpoint_exists(save_path):
        logger.info(f"Fine-tuning {name} from {save_path} for {timesteps} steps")
        model = algo_cls.load(save_path, env=vec_env, device="auto")
        reset = False
    else:
        logger.info(f"Training {name} from scratch for {timesteps} steps")
        model = algo_cls(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=config.train.learning_rate,
            gamma=config.train.gamma,
            seed=config.train.seed,
            verbose=0,
            device="auto",
            **build_kwargs,
        )
        reset = True

    model.learn(total_timesteps=timesteps, log_interval=log_interval,
                reset_num_timesteps=reset)
    model.save(save_path)
    logger.info(f"{name} model saved at {save_path}")
    return model


def train_ppo(
    env: StockTradingEnv,
    timesteps: int = None,
    save_path: str = None,
    finetune: bool = False,
) -> PPO:
    return _fit(
        PPO, "PPO", env,
        timesteps or config.train.timesteps,
        save_path or os.path.join(config.train.models_dir, "ppo_stock"),
        finetune,
        dict(
            n_steps=config.train.ppo_n_steps,
            batch_size=config.train.batch_size,
            n_epochs=config.train.ppo_n_epochs,
            gae_lambda=0.95,
            clip_range=config.train.ppo_clip_range,
            ent_coef=0.01,  # keeps the policy from collapsing to "always HOLD"
        ),
        log_interval=10,
    )


def train_a2c(
    env: StockTradingEnv,
    timesteps: int = None,
    save_path: str = None,
    finetune: bool = False,
) -> A2C:
    return _fit(
        A2C, "A2C", env,
        timesteps or config.train.timesteps,
        save_path or os.path.join(config.train.models_dir, "a2c_stock"),
        finetune,
        dict(n_steps=config.train.a2c_n_steps, ent_coef=0.01),
        log_interval=1_000,
    )


def load_ppo(path: str, env: StockTradingEnv) -> PPO:
    return PPO.load(path, env=DummyVecEnv([lambda: env]), device="auto")


def load_a2c(path: str, env: StockTradingEnv) -> A2C:
    return A2C.load(path, env=DummyVecEnv([lambda: env]), device="auto")
