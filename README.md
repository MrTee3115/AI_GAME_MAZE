# Maze Tag MARL — Live Demo

Browser-based inference demo of autonomous agents trained via multi-agent PPO (MAPPO) self-play in PyTorch and exported to ONNX.

- **Live Demo:** https://mrtee3115.github.io/AI_GAME_MAZE/
- **Setup:** `15x15` procedural braided maze, `3` Blue agents (coin collectors) vs `2` Red agents (chasers without coin vision), `2` respawning coins (`TTL = 30`).
- **Runtime:** Client-side neural network inference via `onnxruntime-web` (WebAssembly) + HTML5 Canvas.

## Run Locally

No external Python packages required:
```bash
python main.py