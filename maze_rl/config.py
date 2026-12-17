from dataclasses import dataclass


@dataclass
class TrainConfig:
    grid_size: int = 15
    braid_prob: float = 0.42
    num_blue: int = 3
    num_red: int = 2
    num_coins: int = 2
    coin_ttl: int = 30
    max_steps: int = 250

    num_envs: int = 32
    rollout_steps: int = 128
    total_updates: int = 800
    red_warmup_updates: int = 50

    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef_start: float = 0.02
    ent_coef_end: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 512

    record_gifs: bool = True
    gif_dir: str = "gifs"
    gif_interval: int = 100
    gif_steps: int = 250
    gif_fps: int = 15

    save_dir: str = "checkpoints"
    log_interval: int = 10
    save_interval: int = 100
    seed: int = 42