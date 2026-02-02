# Adaptive RL Agent for CartPole

**Group 17 - Artificial Intelligence**
**Term Project: Reinforcement Learning for Adaptive Game Agents**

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
Train the enhanced DQN on the standard environment.
```bash
python src/experiments/train_baseline.py
```

### 2. Run Adaptation Experiments
Execute zero-shot transfer and fine-tuning experiments.
```bash
python src/experiments/run_adaptation.py
```

### 3. Record Demo Video
Record a video of the agent adapting to parameter changes.
```bash
python src/evaluation/record_demo.py
```

### 4. Generate Visualizations
Create learning curves and comparison plots.
```bash
python src/evaluation/visualizer.py
```

## Results
Results are saved in `data/results/`.
- `training_scores.npy`: Baseline training scores.
- `adaptation_results.json`: Metrics from adaptation experiments.
- `*.png`: Visualization plots.

## Paper
The full academic paper is available in [docs/paper.md](docs/paper.md).
