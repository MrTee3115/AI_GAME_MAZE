import torch
import torch.nn as nn

from maze_rl.config import TrainConfig
from maze_rl.env import ACTIONS
from maze_rl.model import MazeActorCritic


class TeamPPO:
    def __init__(self, cfg: TrainConfig, num_agents: int, device: torch.device):
        self.cfg = cfg
        self.num_agents = num_agents
        self.device = device
        self.model = MazeActorCritic(grid_size=cfg.grid_size, num_actions=len(ACTIONS)).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, eps=1e-5)

        t = cfg.rollout_steps
        n = cfg.num_envs * num_agents
        s = cfg.grid_size

        self.obs = torch.zeros((t, n, 5, s, s), dtype=torch.float32, device=device)
        self.actions = torch.zeros((t, n), dtype=torch.long, device=device)
        self.logprobs = torch.zeros((t, n), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((t, n), dtype=torch.float32, device=device)
        self.terminated = torch.zeros((t, n), dtype=torch.float32, device=device)
        self.values = torch.zeros((t, n), dtype=torch.float32, device=device)

    def set_lr(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def store(
        self,
        step: int,
        obs: torch.Tensor,
        actions: torch.Tensor,
        logprobs: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        self.obs[step] = obs
        self.actions[step] = actions
        self.logprobs[step] = logprobs
        self.rewards[step] = rewards
        self.terminated[step] = terminated
        self.values[step] = values

    def update(self, next_obs: torch.Tensor, ent_coef: float) -> float:
        cfg = self.cfg
        with torch.no_grad():
            last_values = self.model.get_value(next_obs)
            advantages = torch.zeros_like(self.rewards)
            gae = torch.zeros_like(last_values)

            for t in reversed(range(cfg.rollout_steps)):
                next_val = last_values if t == cfg.rollout_steps - 1 else self.values[t + 1]
                mask = 1.0 - self.terminated[t]
                delta = self.rewards[t] + cfg.gamma * next_val * mask - self.values[t]
                gae = delta + cfg.gamma * cfg.gae_lambda * mask * gae
                advantages[t] = gae

            returns = advantages + self.values

        b_obs = self.obs.reshape(-1, 5, cfg.grid_size, cfg.grid_size)
        b_actions = self.actions.reshape(-1)
        b_logprobs = self.logprobs.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        batch_size = b_obs.shape[0]
        total_entropy = 0.0
        n_batches = 0

        for _ in range(cfg.update_epochs):
            inds = torch.randperm(batch_size, device=self.device)
            for start in range(0, batch_size, cfg.minibatch_size):
                mb = inds[start : start + cfg.minibatch_size]

                _, new_logprob, entropy, new_value = self.model.get_action_and_value(
                    b_obs[mb], b_actions[mb]
                )
                ratio = (new_logprob - b_logprobs[mb]).exp()

                pg_loss1 = -b_advantages[mb] * ratio
                pg_loss2 = -b_advantages[mb] * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * (new_value - b_returns[mb]).pow(2).mean()
                ent_loss = entropy.mean()
                loss = pg_loss + cfg.vf_coef * v_loss - ent_coef * ent_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                total_entropy += ent_loss.item()
                n_batches += 1

        return total_entropy / max(1, n_batches)

    def save(self, path: str, update: int) -> None:
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "grid_size": self.cfg.grid_size,
                "braid_prob": self.cfg.braid_prob,
                "num_blue": self.cfg.num_blue,
                "num_red": self.cfg.num_red,
                "num_coins": self.cfg.num_coins,
                "coin_ttl": self.cfg.coin_ttl,
                "red_sees_coin": False,
                "num_actions": len(ACTIONS),
                "update": update,
            },
            path,
        )
