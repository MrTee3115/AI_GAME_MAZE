import { MazeEnv } from "./maze.js";

const CELL = 34;
const env = new MazeEnv();

const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const coinsEl = document.getElementById("coins");
const tagsEl = document.getElementById("tags");
const stepEl = document.getElementById("step");
const toggleBtn = document.getElementById("toggle");
const resetBtn = document.getElementById("reset");
const speedInput = document.getElementById("speed");
const speedValEl = document.getElementById("speed-val");

canvas.width = env.size * CELL;
canvas.height = env.size * CELL + 6;

let blueSession = null;
let redSession = null;
let running = true;
let busy = false;
let fps = Number(speedInput.value);
let lastTick = 0;

function sampleActions(logits, count, numActions = 5) {
    const actions = new Array(count);
    for (let i = 0; i < count; i++) {
        const offset = i * numActions;
        let maxVal = -Infinity;
        for (let a = 0; a < numActions; a++) {
            if (logits[offset + a] > maxVal) maxVal = logits[offset + a];
        }
        let sum = 0;
        const probs = new Float32Array(numActions);
        for (let a = 0; a < numActions; a++) {
            probs[a] = Math.exp(logits[offset + a] - maxVal);
            sum += probs[a];
        }
        let r = Math.random() * sum;
        let chosen = numActions - 1;
        for (let a = 0; a < numActions; a++) {
            r -= probs[a];
            if (r <= 0) {
                chosen = a;
                break;
            }
        }
        actions[i] = chosen;
    }
    return actions;
}

function draw() {
    const barH = 6;
    ctx.fillStyle = "#11111b";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const gap = 6;
    const segW = (canvas.width - gap * (env.numCoins - 1)) / env.numCoins;
    for (let ci = 0; ci < env.numCoins; ci++) {
        const x = ci * (segW + gap);
        const frac = Math.max(0, 1 - env.coinTimers[ci] / env.coinTTL);
        ctx.fillStyle = "#262938";
        ctx.fillRect(x, 1, segW, 3);
        ctx.fillStyle = "#facc15";
        ctx.fillRect(x, 1, segW * frac, 3);
    }

    for (let r = 0; r < env.size; r++) {
        for (let c = 0; c < env.size; c++) {
            const x = c * CELL;
            const y = barH + r * CELL;
            if (env.grid[r][c] === 1) {
                ctx.fillStyle = "#40445a";
                ctx.fillRect(x, y, CELL, CELL);
                ctx.fillStyle = "#4c516a";
                ctx.fillRect(x + 2, y + 2, CELL - 4, CELL - 4);
            } else {
                ctx.fillStyle = "#181a24";
                ctx.fillRect(x, y, CELL, CELL);
                ctx.strokeStyle = "#202330";
                ctx.strokeRect(x + 0.5, y + 0.5, CELL - 1, CELL - 1);
            }
        }
    }

    for (const [cr, cc] of env.coins) {
        ctx.beginPath();
        ctx.arc(cc * CELL + CELL / 2, barH + cr * CELL + CELL / 2, CELL / 4, 0, Math.PI * 2);
        ctx.fillStyle = "#facc15";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#ca8a04";
        ctx.stroke();
    }

    const drawTeam = (positions, fill, stroke) => {
        const grouped = new Map();
        for (const pos of positions) {
            const key = `${pos[0]},${pos[1]}`;
            if (!grouped.has(key)) grouped.set(key, []);
            grouped.get(key).push(pos);
        }
        for (const group of grouped.values()) {
            const [r, c] = group[0];
            const offsets =
                group.length === 1 ? [[0, 0]] : group.length === 2 ? [[-5, -4], [5, 4]] : [[0, -5], [-5, 4], [5, 4]];
            const rad = group.length === 1 ? CELL / 3 : CELL / 4;
            for (let i = 0; i < group.length; i++) {
                const [ox, oy] = offsets[i];
                ctx.beginPath();
                ctx.arc(c * CELL + CELL / 2 + ox, barH + r * CELL + CELL / 2 + oy, rad, 0, Math.PI * 2);
                ctx.fillStyle = fill;
                ctx.fill();
                ctx.lineWidth = 2;
                ctx.strokeStyle = stroke;
                ctx.stroke();
            }
        }
    };

    drawTeam(env.bluePos, "#3b82f6", "#bfdbfe");
    drawTeam(env.redPos, "#ef4444", "#fecaca");

    coinsEl.textContent = env.episodeCoins;
    tagsEl.textContent = env.episodeTags;
    stepEl.textContent = `${env.steps}/${env.maxSteps}`;
}

async function stepSimulation() {
    if (busy) return;
    busy = true;
    try {
        const obs = env.getObservations();
        const blueTensor = new ort.Tensor("float32", obs.blue, [env.numBlue, 5, env.size, env.size]);
        const redTensor = new ort.Tensor("float32", obs.red, [env.numRed, 5, env.size, env.size]);

        const [blueOut, redOut] = await Promise.all([
            blueSession.run({ obs: blueTensor }),
            redSession.run({ obs: redTensor }),
        ]);

        const blueActions = sampleActions(blueOut.logits.data, env.numBlue);
        const redActions = sampleActions(redOut.logits.data, env.numRed);

        const done = env.step(blueActions, redActions);
        if (done) env.reset();
        draw();
    } finally {
        busy = false;
    }
}

function loop(ts) {
    if (running && ts - lastTick >= 1000 / fps) {
        lastTick = ts;
        stepSimulation();
    }
    requestAnimationFrame(loop);
}

toggleBtn.addEventListener("click", () => {
    running = !running;
    toggleBtn.textContent = running ? "Pause" : "Resume";
});

resetBtn.addEventListener("click", () => {
    env.reset();
    draw();
});

speedInput.addEventListener("input", () => {
    fps = Number(speedInput.value);
    speedValEl.textContent = `${fps} FPS`;
});

async function init() {
    draw();
    try {
        ort.env.wasm.numThreads = 1;
        [blueSession, redSession] = await Promise.all([
            ort.InferenceSession.create("./models/blue.onnx", { executionProviders: ["wasm"] }),
            ort.InferenceSession.create("./models/red.onnx", { executionProviders: ["wasm"] }),
        ]);
        statusEl.textContent = "MAPPO ONNX Ready";
        requestAnimationFrame(loop);
    } catch (err) {
        statusEl.textContent = "Failed to load ONNX models";
        console.error(err);
    }
}

init();