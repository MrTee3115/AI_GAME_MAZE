const ACTIONS = [
    [0, 0],
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
];

const samePos = (a, b) => a[0] === b[0] && a[1] === b[1];
const randInt = (n) => Math.floor(Math.random() * n);
const randChoice = (arr) => arr[randInt(arr.length)];

function shuffle(arr) {
    for (let i = arr.length - 1; i > 0; i--) {
        const j = randInt(i + 1);
        [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
}

function sampleUnique(arr, k) {
    return shuffle(arr.slice()).slice(0, k);
}

export class MazeEnv {
    constructor({
        gridSize = 15,
        braidProb = 0.42,
        numBlue = 3,
        numRed = 2,
        numCoins = 2,
        coinTTL = 30,
        maxSteps = 250,
    } = {}) {
        this.size = gridSize;
        this.braidProb = braidProb;
        this.numBlue = numBlue;
        this.numRed = numRed;
        this.numCoins = numCoins;
        this.coinTTL = coinTTL;
        this.maxSteps = maxSteps;
        this.reset();
    }

    _generateMaze() {
        const s = this.size;
        const grid = Array.from({ length: s }, () => new Uint8Array(s).fill(1));
        grid[1][1] = 0;
        const stack = [[1, 1]];
        const dirs = [[-2, 0], [2, 0], [0, -2], [0, 2]];

        while (stack.length > 0) {
            const [r, c] = stack[stack.length - 1];
            shuffle(dirs);
            let carved = false;
            for (const [dr, dc] of dirs) {
                const nr = r + dr;
                const nc = c + dc;
                if (nr >= 1 && nr < s - 1 && nc >= 1 && nc < s - 1 && grid[nr][nc] === 1) {
                    grid[r + (dr >> 1)][c + (dc >> 1)] = 0;
                    grid[nr][nc] = 0;
                    stack.push([nr, nc]);
                    carved = true;
                    break;
                }
            }
            if (!carved) stack.pop();
        }

        for (let r = 1; r < s - 1; r++) {
            for (let c = 1; c < s - 1; c++) {
                if (grid[r][c] === 1) {
                    const vBridge = grid[r - 1][c] === 0 && grid[r + 1][c] === 0 && grid[r][c - 1] === 1 && grid[r][c + 1] === 1;
                    const hBridge = grid[r][c - 1] === 0 && grid[r][c + 1] === 0 && grid[r - 1][c] === 1 && grid[r + 1][c] === 1;
                    if ((vBridge || hBridge) && Math.random() < this.braidProb) {
                        grid[r][c] = 0;
                    }
                }
            }
        }
        return grid;
    }

    _computeDistances() {
        const s = this.size;
        const g = this.grid;
        this.walkable = [];
        this.openCells = [];
        this.exitsMap = Array.from({ length: s }, () => new Uint8Array(s));
        this.posToIdx = Array.from({ length: s }, () => new Int32Array(s).fill(-1));

        for (let r = 1; r < s - 1; r++) {
            for (let c = 1; c < s - 1; c++) {
                if (g[r][c] === 0) {
                    const idx = this.walkable.length;
                    this.walkable.push([r, c]);
                    this.posToIdx[r][c] = idx;
                    const exits =
                        (g[r - 1][c] === 0 ? 1 : 0) +
                        (g[r + 1][c] === 0 ? 1 : 0) +
                        (g[r][c - 1] === 0 ? 1 : 0) +
                        (g[r][c + 1] === 0 ? 1 : 0);
                    this.exitsMap[r][c] = exits;
                    if (exits >= 2) this.openCells.push([r, c]);
                }
            }
        }

        const n = this.walkable.length;
        const neighbors = Array.from({ length: n }, () => []);
        for (let i = 0; i < n; i++) {
            const [r, c] = this.walkable[i];
            for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
                const nb = this.posToIdx[r + dr][c + dc];
                if (nb !== -1) neighbors[i].push(nb);
            }
        }

        this.distMatrix = Array.from({ length: n }, (_, start) => {
            const d = new Int16Array(n).fill(999);
            d[start] = 0;
            const q = [start];
            for (let head = 0; head < q.length; head++) {
                const u = q[head];
                const du = d[u] + 1;
                for (const v of neighbors[u]) {
                    if (d[v] === 999) {
                        d[v] = du;
                        q.push(v);
                    }
                }
            }
            return d;
        });
    }

    _dist(p1, p2) {
        return this.distMatrix[this.posToIdx[p1[0]][p1[1]]][this.posToIdx[p2[0]][p2[1]]];
    }

    _spawnCoin(ci) {
        const prev = this.coins[ci];
        const others = this.coins.filter((c, j) => j !== ci && c !== null);

        let candidates = this.walkable.filter(
            (p) =>
                !this.bluePos.some((b) => samePos(b, p)) &&
                !others.some((o) => samePos(o, p)) &&
                (!prev || !samePos(prev, p))
        );

        if (others.length > 0 && candidates.length > 0) {
            const spread = candidates.filter((p) => Math.min(...others.map((o) => this._dist(p, o))) >= 5);
            if (spread.length > 0) candidates = spread;
        }

        if (candidates.length === 0) {
            candidates = this.walkable.filter((p) => !others.some((o) => samePos(o, p)));
        }
        this.coins[ci] = randChoice(candidates.length > 0 ? candidates : this.walkable).slice();
        this.coinTimers[ci] = 0;
    }

    _respawnBlue(bi) {
        const otherBlues = this.bluePos.filter((_, j) => j !== bi);
        let pool = this.openCells.filter(
            (p) =>
                !this.redPos.some((r) => samePos(r, p)) &&
                !otherBlues.some((b) => samePos(b, p)) &&
                !this.coins.some((c) => c && samePos(c, p))
        );
        if (pool.length === 0) {
            pool = this.walkable.filter(
                (p) => !this.redPos.some((r) => samePos(r, p)) && !otherBlues.some((b) => samePos(b, p))
            );
        }
        if (pool.length === 0) pool = this.walkable;

        const scored = pool
            .map((p) => ({
                p,
                score: Math.min(...this.redPos.map((r) => this._dist(p, r))) + (this.exitsMap[p[0]][p[1]] >= 3 ? 2 : 0),
            }))
            .sort((a, b) => b.score - a.score);

        this.bluePos[bi] = randChoice(scored.slice(0, Math.min(10, scored.length))).p.slice();
    }

    reset() {
        this.grid = this._generateMaze();
        this._computeDistances();

        const bluePool = this.openCells.length >= this.numBlue ? this.openCells : this.walkable;
        this.bluePos = [];
        for (let i = 0; i < this.numBlue; i++) {
            if (this.bluePos.length === 0) {
                this.bluePos.push(randChoice(bluePool).slice());
            } else {
                const spaced = bluePool.filter(
                    (p) =>
                        !this.bluePos.some((b) => samePos(b, p)) &&
                        Math.min(...this.bluePos.map((b) => this._dist(p, b))) >= 3
                );
                const fallback = bluePool.filter((p) => !this.bluePos.some((b) => samePos(b, p)));
                this.bluePos.push(randChoice(spaced.length ? spaced : fallback.length ? fallback : this.walkable).slice());
            }
        }

        const remaining = this.walkable.filter((p) => !this.bluePos.some((b) => samePos(b, p)));
        const farCells = remaining.filter((p) => Math.min(...this.bluePos.map((b) => this._dist(p, b))) >= 6);
        if (farCells.length >= this.numRed) {
            this.redPos = sampleUnique(farCells, this.numRed).map((p) => p.slice());
        } else {
            const sorted = remaining
                .slice()
                .sort((a, b) => Math.min(...this.bluePos.map((x) => this._dist(b, x))) - Math.min(...this.bluePos.map((x) => this._dist(a, x))));
            this.redPos = sampleUnique(sorted.slice(0, Math.min(8, sorted.length)), this.numRed).map((p) => p.slice());
        }

        this.coins = Array(this.numCoins).fill(null);
        this.coinTimers = Array(this.numCoins).fill(0);
        for (let ci = 0; ci < this.numCoins; ci++) this._spawnCoin(ci);

        this.steps = 0;
        this.episodeCoins = 0;
        this.episodeTags = 0;
    }

    getObservations() {
        const s = this.size;
        const plane = s * s;

        const buildTeam = (teamPos, enemyPos, showCoins) => {
            const n = teamPos.length;
            const data = new Float32Array(n * 5 * plane);
            for (let i = 0; i < n; i++) {
                const base = i * 5 * plane;
                for (let r = 0; r < s; r++) {
                    for (let c = 0; c < s; c++) {
                        data[base + r * s + c] = this.grid[r][c];
                    }
                }
                data[base + plane + teamPos[i][0] * s + teamPos[i][1]] = 1.0;
                for (let j = 0; j < n; j++) {
                    if (j !== i) data[base + 2 * plane + teamPos[j][0] * s + teamPos[j][1]] = 1.0;
                }
                for (const [er, ec] of enemyPos) {
                    data[base + 3 * plane + er * s + ec] = 1.0;
                }
                if (showCoins) {
                    for (const coin of this.coins) {
                        if (coin) data[base + 4 * plane + coin[0] * s + coin[1]] = 1.0;
                    }
                }
            }
            return data;
        };

        return {
            blue: buildTeam(this.bluePos, this.redPos, true),
            red: buildTeam(this.redPos, this.bluePos, false),
        };
    }

    step(blueActions, redActions) {
        const prevBlue = this.bluePos.map((p) => p.slice());
        const prevRed = this.redPos.map((p) => p.slice());

        for (let bi = 0; bi < this.numBlue; bi++) {
            const [dr, dc] = ACTIONS[blueActions[bi]];
            const nr = this.bluePos[bi][0] + dr;
            const nc = this.bluePos[bi][1] + dc;
            if (this.grid[nr][nc] === 0) this.bluePos[bi] = [nr, nc];
        }

        for (let ri = 0; ri < this.numRed; ri++) {
            const [dr, dc] = ACTIONS[redActions[ri]];
            const nr = this.redPos[ri][0] + dr;
            const nc = this.redPos[ri][1] + dc;
            if (this.grid[nr][nc] === 0) this.redPos[ri] = [nr, nc];
        }

        const caught = Array(this.numBlue).fill(false);
        for (let bi = 0; bi < this.numBlue; bi++) {
            const bp = this.bluePos[bi];
            const pbp = prevBlue[bi];
            for (let ri = 0; ri < this.numRed; ri++) {
                const rp = this.redPos[ri];
                if (samePos(bp, rp) || (samePos(bp, prevRed[ri]) && samePos(rp, pbp))) {
                    caught[bi] = true;
                    break;
                }
            }
            if (caught[bi]) {
                this.episodeTags++;
                this._respawnBlue(bi);
            }
        }

        for (let ci = 0; ci < this.numCoins; ci++) {
            let collected = false;
            for (let bi = 0; bi < this.numBlue; bi++) {
                if (!caught[bi] && samePos(this.bluePos[bi], this.coins[ci])) {
                    this.episodeCoins++;
                    this._spawnCoin(ci);
                    collected = true;
                    break;
                }
            }
            if (!collected) {
                this.coinTimers[ci]++;
                if (this.coinTimers[ci] >= this.coinTTL) this._spawnCoin(ci);
            }
        }

        this.steps++;
        return this.steps >= this.maxSteps;
    }
}