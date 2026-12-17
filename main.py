import argparse

from maze_rl.config import TrainConfig
from maze_rl.trainer import SelfPlayTrainer


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train multi-agent Maze Tag via MAPPO self-play.")
    parser.add_argument("--updates", type=int, default=TrainConfig.total_updates)
    parser.add_argument("--num-envs", type=int, default=TrainConfig.num_envs)
    parser.add_argument("--grid-size", type=int, default=TrainConfig.grid_size)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--save-dir", type=str, default=TrainConfig.save_dir)
    parser.add_argument("--gif-dir", type=str, default=TrainConfig.gif_dir)
    parser.add_argument("--no-gif", action="store_true", help="Disable evaluation GIF recording.")
    args = parser.parse_args()

    return TrainConfig(
        total_updates=args.updates,
        num_envs=args.num_envs,
        grid_size=args.grid_size,
        seed=args.seed,
        save_dir=args.save_dir,
        gif_dir=args.gif_dir,
        record_gifs=not args.no_gif,
    )


def main() -> None:
    cfg = parse_args()
    trainer = SelfPlayTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()