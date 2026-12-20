# Multi-agent reinforcement learning in Overcooked-AI

Two agents learn to cooperate in [Overcooked-AI](https://github.com/HumanCompatibleAI/overcooked_ai), a benchmark for fully cooperative coordination based on the game *Overcooked*. Two chefs share one kitchen and one reward: each soup needs ingredients placed in a pot, cooking time, and a delivery, so the agents have to split the work between them.

A team project (3 students) for the Autonomous Agents and Multi-Agent Systems course at Instituto Superior Técnico, 2023. The full write-up is in [`group16.pdf`](group16.pdf).

## Approach

- Tabular reinforcement learning for both agents, with a shared reward, in the `cramped_room` kitchen.
- Two algorithms compared:
  - **Q-learning** (off-policy)
  - **SARSA** with a random behaviour policy (on-policy), as the baseline
- ε-greedy exploration with decaying ε. Evaluation episodes (no learning) every 5,000 training steps.
- Configuration with [Hydra](https://hydra.cc) ([`config/train.yaml`](config/train.yaml)); agents in [`model/`](model); plots from [`graphs/creates_graphs.py`](graphs/creates_graphs.py).

## Results

- **Q-learning learned to cooperate:** the reward trend rose steadily, and from about step 20,000 the two agents delivered a soup consistently.
- **SARSA did not:** its rewards stayed flat. Learning the values of a random policy amounts to random exploration.
- **Limits:** the training budget (40,000 steps on our hardware) was too short for Q-learning to converge to multiple soups per episode. Longer runs and a slower ε decay are the next step.


## How to Run
### Create and activate virtual environment
We first need to create a virtual environment.
```bash
python3 -m venv venv
```

Now we activate the virtual environment.
```bash
source venv/bin/activate
```

### Give permissions to the script
```bash
chmod +x run_train.sh
```

### Run the bash script
#### For Q-Learning Agents
```bash
./run_train.sh qlearning
```
#### For SARSA Agents
```bash
./run_train.sh sarsa
```

### More configurations
If you want to run with other parameters run the following python command with the flags of those parameters.
Example:
```bash
python train.py episode_length=100 eval_frequency=100 num_eval_episodes=1 num_train_steps=200 agent=sarsa
```
The configurable parameters are in the train.yaml file.

## Acknowledgement
- [Overcooked Environment](https://github.com/HumanCompatibleAI/overcooked_ai)






