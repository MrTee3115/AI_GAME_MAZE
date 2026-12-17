import os
import random
import time
from collections import deque
from typing import Any

import numpy as np
import torch

from maze_rl.config import TrainConfig
from maze_rl.env import MazeTagEnv
from maze_rl.ppo import TeamPPO
from maze_rl.renderer import record_eval_clip, stitch_progress_gif


class SelfPlayTrainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self._seed_everything(cfg.seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        os.makedirs(cfg.save_dir, exist_ok=True)
        if cfg.record_gifs:
            os.makedirs(cfg.gif_dir, exist_ok=True)

        self.envs = [
            MazeTagEnv(
                grid_size=cfg.grid_size,
                braid_prob=cfg.braid_prob,
                num_blue=cfg.num_blue,
                num_red=cfg.num_red,
                num_coins=cfg.num_coins,
                coin_ttl=cfg.coin_ttl,
                max_steps=cfg.max_steps,
            )
            for _ in range(cfg.num_envs)
        ]

        self.blue_agent = TeamPPO(cfg, num_agents=cfg.num_blue, device=self.device)
        self.red_agent = TeamPPO(cfg, num_agents=cfg.num_red, device=self.device)

        self.recent_coins: deque[int] = deque(maxlen=100)
        self.recent_tags: deque[int] = deque(maxlen=100)
        self.recent_blue_ret: deque[float] = deque(maxlen=100)
        self.recent_red_ret: deque[float] = deque(maxlen=100)

        self.ep_blue_ret = np.zeros(cfg.num_envs, dtype=np.float32)
        self.ep_red_ret = np.zeros(cfg.num_envs, dtype=np.float32)
        self.total_env_steps = 0
        self.total_episodes = 0

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def _reset_envs(self) -> tuple[torch.Tensor, torch.Tensor]:
        blue_obs_list, red_obs_list = [], []
        for env in self.envs:
            ob_b, ob_r = env.reset()
            blue_obs_list.append(ob_b)
            red_obs_list.append(ob_r)

        obs_blue = torch.from_numpy(np.concatenate(blue_obs_list, axis=0)).to(self.device)
        obs_red = torch.from_numpy(np.concatenate(red_obs_list, axis=0)).to(self.device)
        return obs_blue, obs_red

    def _collect_rollout(
        self, obs_blue: torch.Tensor, obs_red: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg

        for step in range(cfg.rollout_steps):
            with torch.no_grad():
                b_act, b_logp, _, b_val = self.blue_agent.model.get_action_and_value(obs_blue)
                r_act, r_logp, _, r_val = self.red_agent.model.get_action_and_value(obs_red)

            b_act_np = b_act.cpu().numpy().reshape(cfg.num_envs, cfg.num_blue)
            r_act_np = r_act.cpu().numpy().reshape(cfg.num_envs, cfg.num_red)

            next_blue_list, next_red_list = [], []
            b_rew_list, r_rew_list = [], []
            term_blue_list, term_red_list = [], []

            for i, env in enumerate(self.envs):
                ob_b, ob_r, rew_b, rew_r, done, info = env.step(b_act_np[i], r_act_np[i])

                self.ep_blue_ret[i] += rew_b.sum()
                self.ep_red_ret[i] += rew_r.sum()

                if done:
                    self.total_episodes += 1
                    self.recent_coins.append(info["coins"])
                    self.recent_tags.append(info["tags"])
                    self.recent_blue_ret.append(float(self.ep_blue_ret[i]))
                    self.recent_red_ret.append(float(self.ep_red_ret[i]))
                    self.ep_blue_ret[i] = 0.0
                    self.ep_red_ret[i] = 0.0
                    ob_b, ob_r = env.reset()

                next_blue_list.append(ob_b)
                next_red_list.append(ob_r)
                b_rew_list.append(rew_b)
                r_rew_list.append(rew_r)
                d_flag = 1.0 if done else 0.0
                term_blue_list.append([d_flag] * cfg.num_blue)
                term_red_list.append([d_flag] * cfg.num_red)

            b_rew_t = torch.from_numpy(np.concatenate(b_rew_list, axis=0)).to(self.device)
            r_rew_t = torch.from_numpy(np.concatenate(r_rew_list, axis=0)).to(self.device)
            term_b_t = torch.tensor(term_blue_list, dtype=torch.float32, device=self.device).reshape(-1)
            term_r_t = torch.tensor(term_red_list, dtype=torch.float32, device=self.device).reshape(-1)

            self.blue_agent.store(step, obs_blue, b_act, b_logp, b_rew_t, term_b_t, b_val)
            self.red_agent.store(step, obs_red, r_act, r_logp, r_rew_t, term_r_t, r_val)

            obs_blue = torch.from_numpy(np.concatenate(next_blue_list, axis=0)).to(self.device)
            obs_red = torch.from_numpy(np.concatenate(next_red_list, axis=0)).to(self.device)
            self.total_env_steps += cfg.num_envs

        return obs_blue, obs_red

    def _save_checkpoints(self, update: int, archive: bool = True) -> None:
        save_dir = self.cfg.save_dir
        self.blue_agent.save(os.path.join(save_dir, "blue_latest.pt"), update)
        self.red_agent.save(os.path.join(save_dir, "red_latest.pt"), update)
        if archive:
            self.blue_agent.save(os.path.join(save_dir, f"blue_upd{update}.pt"), update)
            self.red_agent.save(os.path.join(save_dir, f"red_upd{update}.pt"), update)

    def _log_progress(self, update: int, start_time: float, b_ent: float, r_ent_str: str) -> None:
        elapsed = time.time() - start_time
        sps = int(self.total_env_steps / max(1e-6, elapsed))
        avg_coins = float(np.mean(self.recent_coins)) if self.recent_coins else 0.0
        avg_tags = float(np.mean(self.recent_tags)) if self.recent_tags else 0.0
        avg_b_ret = float(np.mean(self.recent_blue_ret)) if self.recent_blue_ret else 0.0
        avg_r_ret = float(np.mean(self.recent_red_ret)) if self.recent_red_ret else 0.0

        print(
            f"Upd {update:4d}/{self.cfg.total_updates} | "
            f"Games: {self.total_episodes:6d} | SPS: {sps:5d} | "
            f"Coins: {avg_coins:5.2f} | Tags: {avg_tags:5.2f} | "
            f"Ret B: {avg_b_ret:6.1f} R: {avg_r_ret:6.1f} | "
            f"Ent B:{b_ent:.2f} R:{r_ent_str}"
        )

    def train(self) -> None:
        cfg = self.cfg
        params_count = sum(p.numel() for p in self.blue_agent.model.parameters())
        print(f"Device: {self.device}")
        print(f"Parameters per model: {params_count:,} (total: {params_count * 2:,})")
        print(
            f"Grid: {cfg.grid_size}x{cfg.grid_size} | {cfg.num_blue}B vs {cfg.num_red}R | "
            f"Coins: {cfg.num_coins} (TTL: {cfg.coin_ttl}) | Red warmup: {cfg.red_warmup_updates} upd\n"
        )

        obs_blue, obs_red = self._reset_envs()
        start_time = time.time()
        last_update = 0
        clips_meta: list[dict[str, Any]] = []

        if cfg.record_gifs:
            clips_meta.append(
                record_eval_clip(cfg, self.blue_agent.model, self.red_agent.model, self.device, 0, 0)
            )

        try:
            for update in range(1, cfg.total_updates + 1):
                last_update = update
                progress = (update - 1.0) / max(1, cfg.total_updates - 1)
                lr_now = cfg.lr * max(0.1, 1.0 - progress)
                ent_now = cfg.ent_coef_start + (cfg.ent_coef_end - cfg.ent_coef_start) * progress

                self.blue_agent.set_lr(lr_now)
                self.red_agent.set_lr(lr_now)

                obs_blue, obs_red = self._collect_rollout(obs_blue, obs_red)

                b_ent = self.blue_agent.update(obs_blue, ent_now)
                if update > cfg.red_warmup_updates:
                    r_ent = self.red_agent.update(obs_red, ent_now)
                    r_ent_str = f"{r_ent:.2f}"
                else:
                    r_ent_str = "warm"

                if update % cfg.log_interval == 0:
                    self._log_progress(update, start_time, b_ent, r_ent_str)

                if update % cfg.save_interval == 0 or update == cfg.total_updates:
                    self._save_checkpoints(update, archive=True)

                if cfg.record_gifs and (update % cfg.gif_interval == 0 or update == cfg.total_updates):
                    clips_meta.append(
                        record_eval_clip(
                            cfg,
                            self.blue_agent.model,
                            self.red_agent.model,
                            self.device,
                            self.total_episodes,
                            update,
                        )
                    )

        except KeyboardInterrupt:
            print("\nTraining interrupted — saving latest checkpoints and finalizing GIF...")
            self._save_checkpoints(last_update, archive=False)

        finally:
            if cfg.record_gifs:
                stitch_progress_gif(cfg, clips_meta)

        print(f"Finished in {(time.time() - start_time) / 60:.1f} min.")
        print(f"Checkpoints: {os.path.abspath(cfg.save_dir)}")
        if cfg.record_gifs:
            print(f"GIFs: {os.path.abspath(cfg.gif_dir)}")
