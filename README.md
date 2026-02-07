# Adaptive RL Agent for CartPole

**Group 17 - Artificial Intelligence**
**Term Project: Reinforcement Learning for Adaptive Game Agents**

## 🌐 Live Demo

- **Interactive Dashboard:** [Launch Streamlit App](https://adaptive-rl-cartpole.streamlit.app) *(Deploy following DEPLOYMENT.md)*
- **Academic Paper:** [View Documentation](https://patrickadegbesan.github.io/adaptive-rl-cartpole/paper.html) *(Enable GitHub Pages)*

## Project Overview
This project implements an adaptive Reinforcement Learning (RL) agent capable of balancing the CartPole system under varying physical conditions (gravity, mass, pole length). It utilizes an enhanced Deep Q-Network (DQN) with Double Q-learning, Dueling Architecture, and Prioritized Experience Replay (PER).

## Project Structure
- `configs/`: Configuration files (YAML).
- `src/`: Source code.
  - `environments/`: Adaptive environment wrapper.
  - `agents/`: RL agent implementation.
  - `adaptation/`: Transfer and fine-tuning modules.
  - `experiments/`: Training and experiment scripts.
  - `evaluation/`: Visualization and reporting tools.
- `data/`: Models, logs, and experiment results.
- `docs/`: Project documentation and academic paper.

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd project_group17
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Train Baseline Agent
Train the enhanced DQN on the standard CartPole environment.
```bash
python src/experiments/train_baseline.py
```

This produces:
- `data/models/baseline_model_best.pth` – best performing agent
- `data/models/baseline_model_final.pth` – final weights after training
- `data/results/training_scores.npy` – per‑episode rewards (∼1,122 episodes)

### 2. Run Adaptation Experiments

#### a) Zero‑shot adaptation (gravity + physics variations)
```bash
python run_complete_adaptation_tests.py
```
Outputs:
- `data/results/adaptation_results_complete.json` – Moon, Mars, Jupiter, Long Pole, Heavy Cart, Fast Physics

To visualize these results:
```bash
python scripts/plot_training.py
python scripts/plot_adaptation_complete.py
```
Plots are saved to `docs/assets/`:
- `training_graph.png`
- `adaptation_comparison.png`
- `adaptation_heatmap.png`
- `gravity_relationship.png`

#### b) Fine‑tuning vs. training from scratch (legacy experiment)
```bash
python -m src.experiments.run_adaptation
```
Outputs:
- `data/results/adaptation_results.json` – fine‑tune and scratch recovery statistics

You can visualize this with:
```bash
python src/evaluation/visualizer.py
```

### 3. Record Demo Video
Record a video of the agent adapting to parameter changes.
```bash
python src/evaluation/record_demo.py
```

### 4. Interactive UI (optional)
Launch the Streamlit dashboard to inspect the agent live:
```bash
streamlit run ui/enhanced_app.py
```

## Results
Canonical result files live in `data/results/`:
- `training_scores.npy` – baseline training curve
- `adaptation_results_complete.json` – zero‑shot adaptation suite (7 scenarios)
- `adaptation_results.json` – fine‑tuning vs. scratch recovery (legacy, but up to date)

Graphs for the report are in `docs/assets/`.

## Paper
The full academic paper is available in [docs/paper.md](docs/paper.md).
