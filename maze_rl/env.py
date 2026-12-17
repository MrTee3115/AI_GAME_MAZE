import random
from collections import deque

import numpy as np

ACTIONS = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


class MazeTagEnv:
    def __init__(
        self,
        grid_size: int = 15,
        braid_prob: float = 0.42,
        num_blue: int = 3,
        num_red: int = 2,
        num_coins: int = 2,
        coin_ttl: int = 30,
        max_steps: int = 250,
    ):
        if grid_size % 2 != 1 or grid_size < 7:
            raise ValueError("grid_size must be an odd integer >= 7")

        self.size = grid_size
        self.braid_prob = braid_prob
        self.num_blue = num_blue
        self.num_red = num_red
        self.num_coins = num_coins
        self.coin_ttl = coin_ttl
        self.max_steps = max_steps

        self.grid: np.ndarray = np.empty((0, 0), dtype=np.uint8)
        self.grid_list: list[list[int]] = []
        self.walkable: list[tuple[int, int]] = []
        self.open_cells: list[tuple[int, int]] = []
        self.exits_map: list[list[int]] = []
        self.pos_to_idx: list[list[int]] = []
        self.dist_matrix: list[list[int]] = []

        self.blue_pos: list[tuple[int, int]] = []
        self.red_pos: list[tuple[int, int]] = []
        self.coins: list[tuple[int, int] | None] = []
        self.coin_timers: list[int] = []
        self.steps = 0
        self.episode_coins = 0
        self.episode_tags = 0

        self.reset()

    def _generate_maze(self) -> np.ndarray:
        size = self.size
        grid = np.ones((size, size), dtype=np.uint8)

        start = (1, 1)
        grid[start] = 0
        stack = [start]
        dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]

        while stack:
            r, c = stack[-1]
            random.shuffle(dirs)
            carved = False
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 1 <= nr < size - 1 and 1 <= nc < size - 1 and grid[nr, nc] == 1:
                    grid[r + dr // 2, c + dc // 2] = 0
                    grid[nr, nc] = 0
                    stack.append((nr, nc))
                    carved = True
                    break
            if not carved:
                stack.pop()

        for r in range(1, size - 1):
            for c in range(1, size - 1):
                if grid[r, c] == 1:
                    vertical_bridge = (
                        grid[r - 1, c] == 0
                        and grid[r + 1, c] == 0
                        and grid[r, c - 1] == 1
                        and grid[r, c + 1] == 1
                    )
                    horizontal_bridge = (
                        grid[r, c - 1] == 0
                        and grid[r, c + 1] == 0
                        and grid[r - 1, c] == 1
                        and grid[r + 1, c] == 1
                    )
                    if (vertical_bridge or horizontal_bridge) and random.random() < self.braid_prob:
                        grid[r, c] = 0

        return grid

    def _compute_all_pairs_dist(self) -> None:
        size = self.size
        gl = self.grid_list

        self.walkable = []
        self.open_cells = []
        self.exits_map = [[0] * size for _ in range(size)]
        pos_to_idx = [[-1] * size for _ in range(size)]

        for r in range(1, size - 1):
            row = gl[r]
            for c in range(1, size - 1):
                if row[c] == 0:
                    idx = len(self.walkable)
                    self.walkable.append((r, c))
                    pos_to_idx[r][c] = idx
                    exits = (
                        (gl[r - 1][c] == 0)
                        + (gl[r + 1][c] == 0)
                        + (gl[r][c - 1] == 0)
                        + (gl[r][c + 1] == 0)
                    )
                    self.exits_map[r][c] = exits
                    if exits >= 2:
                        self.open_cells.append((r, c))

        n = len(self.walkable)
        self.pos_to_idx = pos_to_idx

        neighbors: list[list[int]] = [[] for _ in range(n)]
        for idx, (r, c) in enumerate(self.walkable):
            if pos_to_idx[r - 1][c] != -1:
                neighbors[idx].append(pos_to_idx[r - 1][c])
            if pos_to_idx[r + 1][c] != -1:
                neighbors[idx].append(pos_to_idx[r + 1][c])
            if pos_to_idx[r][c - 1] != -1:
                neighbors[idx].append(pos_to_idx[r][c - 1])
            if pos_to_idx[r][c + 1] != -1:
                neighbors[idx].append(pos_to_idx[r][c + 1])

        dist_matrix: list[list[int]] = []
        for start in range(n):
            d = [999] * n
            d[start] = 0
            q = deque([start])
            while q:
                u = q.popleft()
                du = d[u] + 1
                for v in neighbors[u]:
                    if d[v] == 999:
                        d[v] = du
                        q.append(v)
            dist_matrix.append(d)

        self.dist_matrix = dist_matrix

    def _get_dist(self, p1: tuple[int, int], p2: tuple[int, int]) -> int:
        i1 = self.pos_to_idx[p1[0]][p1[1]]
        i2 = self.pos_to_idx[p2[0]][p2[1]]
        return self.dist_matrix[i1][i2]

    def _spawn_coin(self, ci: int) -> None:
        prev_coin = self.coins[ci]
        other_coins = {c for j, c in enumerate(self.coins) if j != ci and c is not None}
        blues_set = set(self.blue_pos)

        candidates = [
            p for p in self.walkable
            if p not in blues_set and p not in other_coins and p != prev_coin
        ]
        if other_coins and candidates:
            spread = [
                p for p in candidates
                if min(self._get_dist(p, oc) for oc in other_coins) >= 5
            ]
            if spread:
                candidates = spread

        if not candidates:
            candidates = [p for p in self.walkable if p not in other_coins] or self.walkable

        self.coins[ci] = random.choice(candidates)
        self.coin_timers[ci] = 0

    def _respawn_blue(self, bi: int) -> None:
        other_blues = {p for j, p in enumerate(self.blue_pos) if j != bi}
        red_set = set(self.red_pos)
        coin_set = set(self.coins)

        pool = [
            p for p in self.open_cells
            if p not in red_set and p not in other_blues and p not in coin_set
        ]
        if not pool:
            pool = [p for p in self.walkable if p not in red_set and p not in other_blues] or self.walkable

        scored = sorted(
            pool,
            key=lambda p: min(self._get_dist(p, rp) for rp in self.red_pos)
            + (2 if self.exits_map[p[0]][p[1]] >= 3 else 0),
            reverse=True,
        )
        top_k = scored[: min(10, len(scored))]
        self.blue_pos[bi] = random.choice(top_k)

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self.grid = self._generate_maze()
        self.grid_list = self.grid.tolist()
        self._compute_all_pairs_dist()

        blue_pool = self.open_cells if len(self.open_cells) >= self.num_blue else self.walkable
        self.blue_pos = []
        for _ in range(self.num_blue):
            if not self.blue_pos:
                self.blue_pos.append(random.choice(blue_pool))
            else:
                spaced = [
                    p for p in blue_pool
                    if p not in self.blue_pos
                    and min(self._get_dist(p, bp) for bp in self.blue_pos) >= 3
                ]
                if spaced:
                    self.blue_pos.append(random.choice(spaced))
                else:
                    rem = [p for p in blue_pool if p not in self.blue_pos]
                    self.blue_pos.append(random.choice(rem if rem else self.walkable))

        remaining = [p for p in self.walkable if p not in self.blue_pos]
        far_cells = [
            p for p in remaining
            if min(self._get_dist(p, bp) for bp in self.blue_pos) >= 6
        ]
        if len(far_cells) >= self.num_red:
            self.red_pos = random.sample(far_cells, self.num_red)
        else:
            remaining.sort(
                key=lambda p: min(self._get_dist(p, bp) for bp in self.blue_pos),
                reverse=True,
            )
            self.red_pos = random.sample(remaining[: min(8, len(remaining))], self.num_red)

        self.coins = [None] * self.num_coins
        self.coin_timers = [0] * self.num_coins
        for ci in range(self.num_coins):
            self._spawn_coin(ci)

        self.steps = 0
        self.episode_coins = 0
        self.episode_tags = 0

        return self._get_observations()

    def _get_observations(self) -> tuple[np.ndarray, np.ndarray]:
        s = self.size

        blue_obs = np.zeros((self.num_blue, 5, s, s), dtype=np.float32)
        blue_obs[:, 0] = self.grid
        for bi in range(self.num_blue):
            sr, sc = self.blue_pos[bi]
            blue_obs[bi, 1, sr, sc] = 1.0
            for aj in range(self.num_blue):
                if aj != bi:
                    ar, ac = self.blue_pos[aj]
                    blue_obs[bi, 2, ar, ac] = 1.0
            for rr, rc in self.red_pos:
                blue_obs[bi, 3, rr, rc] = 1.0
            for coin in self.coins:
                if coin is not None:
                    blue_obs[bi, 4, coin[0], coin[1]] = 1.0

        # Channel 4 remains zeroed so red agents cannot observe coin locations.
        red_obs = np.zeros((self.num_red, 5, s, s), dtype=np.float32)
        red_obs[:, 0] = self.grid
        for ri in range(self.num_red):
            sr, sc = self.red_pos[ri]
            red_obs[ri, 1, sr, sc] = 1.0
            for aj in range(self.num_red):
                if aj != ri:
                    ar, ac = self.red_pos[aj]
                    red_obs[ri, 2, ar, ac] = 1.0
            for br, bc in self.blue_pos:
                red_obs[ri, 3, br, bc] = 1.0

        return blue_obs, red_obs

    def step(
        self, blue_actions: np.ndarray, red_actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, dict[str, int]]:
        gl = self.grid_list
        prev_blue_pos = list(self.blue_pos)
        prev_red_pos = list(self.red_pos)

        prev_coin_dists = [
            min(self._get_dist(bp, c) for c in self.coins if c is not None)
            for bp in prev_blue_pos
        ]
        prev_blue_red_dists = [
            min(self._get_dist(bp, rp) for rp in prev_red_pos)
            for bp in prev_blue_pos
        ]
        prev_red_dists = [
            min(self._get_dist(rp, bp) for bp in prev_blue_pos)
            for rp in prev_red_pos
        ]

        blue_rewards = np.zeros(self.num_blue, dtype=np.float32)
        red_rewards = np.zeros(self.num_red, dtype=np.float32)

        for bi in range(self.num_blue):
            act = int(blue_actions[bi])
            if act == 0:
                blue_rewards[bi] -= 0.01
            else:
                dr, dc = ACTIONS[act]
                nr, nc = self.blue_pos[bi][0] + dr, self.blue_pos[bi][1] + dc
                if gl[nr][nc] == 0:
                    self.blue_pos[bi] = (nr, nc)
                else:
                    blue_rewards[bi] -= 0.02

        for ri in range(self.num_red):
            act = int(red_actions[ri])
            if act == 0:
                red_rewards[ri] -= 0.01
            else:
                dr, dc = ACTIONS[act]
                nr, nc = self.red_pos[ri][0] + dr, self.red_pos[ri][1] + dc
                if gl[nr][nc] == 0:
                    self.red_pos[ri] = (nr, nc)
                else:
                    red_rewards[ri] -= 0.02

        caught_flags = [False] * self.num_blue
        for bi in range(self.num_blue):
            catchers = []
            bp = self.blue_pos[bi]
            pbp = prev_blue_pos[bi]
            for ri in range(self.num_red):
                rp = self.red_pos[ri]
                if bp == rp or (bp == prev_red_pos[ri] and rp == pbp):
                    catchers.append(ri)

            if catchers:
                caught_flags[bi] = True
                self.episode_tags += 1
                blue_rewards[bi] -= 5.0
                for ri in catchers:
                    red_rewards[ri] += 6.0
                    for rj in range(self.num_red):
                        if rj != ri:
                            red_rewards[rj] += 1.5
                self._respawn_blue(bi)

        coins_changed = False
        for ci in range(self.num_coins):
            cpos = self.coins[ci]
            collected = False
            for bi in range(self.num_blue):
                if not caught_flags[bi] and self.blue_pos[bi] == cpos:
                    blue_rewards[bi] += 6.0
                    for bj in range(self.num_blue):
                        if bj != bi:
                            blue_rewards[bj] += 1.5
                    self.episode_coins += 1
                    self._spawn_coin(ci)
                    collected = True
                    coins_changed = True
                    break

            if not collected:
                self.coin_timers[ci] += 1
                if self.coin_timers[ci] >= self.coin_ttl:
                    self._spawn_coin(ci)
                    coins_changed = True

        for bi in range(self.num_blue):
            if not caught_flags[bi]:
                curr_red_d = min(self._get_dist(self.blue_pos[bi], rp) for rp in self.red_pos)
                if prev_blue_red_dists[bi] <= 3 or curr_red_d <= 3:
                    blue_rewards[bi] += 0.12 * (curr_red_d - prev_blue_red_dists[bi])
                elif not coins_changed:
                    curr_coin_d = min(
                        self._get_dist(self.blue_pos[bi], c) for c in self.coins if c is not None
                    )
                    blue_rewards[bi] += 0.10 * (prev_coin_dists[bi] - curr_coin_d)

        any_caught = any(caught_flags)
        for ri in range(self.num_red):
            red_rewards[ri] -= 0.01
            if not any_caught:
                curr_blue_d = min(self._get_dist(self.red_pos[ri], bp) for bp in self.blue_pos)
                red_rewards[ri] += 0.08 * (prev_red_dists[ri] - curr_blue_d)

        self.steps += 1
        done = self.steps >= self.max_steps
        info = {"coins": self.episode_coins, "tags": self.episode_tags}

        obs_blue, obs_red = self._get_observations()
        return obs_blue, obs_red, blue_rewards, red_rewards, done, info
