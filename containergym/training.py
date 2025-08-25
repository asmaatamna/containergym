import os
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from containergym.env import ContainerEnv
from containergym.wrappers import ReseedOnReset


def make_eval_seeds(seed_train: int, n_eval_episodes: int) -> list[int]:
    """
    Derive a stable set of per-episode eval seeds from the training seed.
    Example scheme: base = seed_train * 1000, then base + i
    """
    base = seed_train * 1000
    return [base + i for i in range(n_eval_episodes)]


def train(config_file: str,
          total_timesteps: int,
          eval_freq: int,
          seed_train: int,
          n_eval_episodes: int,
          log_dir: str = "logs",
          verbose: int = 1):

    os.makedirs(log_dir, exist_ok=True)

    # Build training env
    train_env = Monitor(ContainerEnv.from_json(config_file),
                        filename=os.path.join(log_dir, "train"))
    # Seed the very first reset of the training env
    train_env.reset(seed=seed_train)

    # Build eval env with fixed per-episode seeds
    eval_seeds = make_eval_seeds(seed_train, n_eval_episodes)
    eval_env = Monitor(
        ReseedOnReset(ContainerEnv.from_json(config_file), eval_seeds),
        filename=os.path.join(log_dir, "eval")
    )

    # PPO model
    model = PPO(
        MultiInputActorCriticPolicy,              # Personalized actor-critic architecture
        train_env,
        policy_kwargs=dict(
            optimizer_class=torch.optim.Adam,
            optimizer_kwargs={},
            net_arch=[5],
        ),
        seed=seed_train,                          # Algorithm/model RNG
        verbose=verbose
    )

    # Deterministic periodic evaluation (reuses the same eval_seeds each round)
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(log_dir, "best"),
        log_path=os.path.join(log_dir, "eval_metrics"),
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
    )

    model.learn(total_timesteps=total_timesteps, callback=eval_cb)

    return model, train_env, eval_env
