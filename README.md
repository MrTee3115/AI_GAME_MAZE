# Maze Tag MARL

Competitive multi-agent reinforcement learning environment trained via parameter-sharing **MAPPO** self-play in PyTorch.

## Environment Overview
- **Map:** Procedurally generated `15x15` braided maze (DFS + loop carving).
- **Teams:** `3` Blue agents (coin collectors) vs `2` Red agents (chasers).
- **Objective:** Blue collects spawning coins (`2` active at once, TTL `30` steps) while evading Red; Red hunts Blue without observing coin positions.
- **Architecture:** Shared CNN + 2x Residual Block Actor-Critic (~1.29M parameters per team).

## Installation

Install PyTorch with CUDA support matching your driver (example for CUDA 13.2):
```bash
pip install torch --index-url [https://download.pytorch.org/whl/cu132](https://download.pytorch.org/whl/cu132)
pip install -r requirements.txt