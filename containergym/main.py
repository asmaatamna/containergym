import argparse
from containergym.training import train

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="../configs/5containers_2presses_timestep_2min.json")
    p.add_argument("--total-timesteps", type=int, default=5_000_000)
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--seed-train", type=int, default=42)
    p.add_argument("--n-eval-episodes", type=int, default=5)
    p.add_argument("--log-dir", type=str, default="../logs")
    p.add_argument("--verbose", type=int, default=1)
    args = p.parse_args()

    train(
        config_file=args.config,
        total_timesteps=args.total_timesteps,
        eval_freq=args.eval_freq,
        seed_train=args.seed_train,
        n_eval_episodes=args.n_eval_episodes,
        log_dir=args.log_dir,
        verbose=args.verbose
    )

if __name__ == "__main__":
    main()
