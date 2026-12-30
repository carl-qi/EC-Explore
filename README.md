# EC-Explore

Train pixel-based policies with PPO, RND, ε-greedy exploration, or ECLAIR. ECLAIR trains an action-conditioned world model during warmup and uses its particle predictions to reward exploration.

## Install

From the repository root on Linux with Python 3.11 and Git installed, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python install.py
```

## Train

Set `method` to `ppo`, `rnd`, `eps-greedy`, or `eclair`, then run the command for your task. Each command starts one process with 32 environments. ECLAIR distributes world-model training across the visible GPUs.

### MiniHack

```bash
method=eclair
python train.py --env keyroom --method "$method" --seed 1
python train.py --env MiniHack-KeyRoom-Fixed-S5-v0 --method "$method" --seed 1
python train.py --env MiniHack-MultiRoom-N2-v0 --method "$method" --seed 1
python train.py --env MiniHack-MultiRoom-N4-v0 --method "$method" --seed 1
python train.py --env MiniHack-MultiRoom-N6-v0 --method "$method" --seed 1
python train.py --env MiniHack-River-Premapped-v0 --method "$method" --seed 1
```

`keyroom` selects `MiniHack-KeyRoom-S5-v0`, which randomizes the room layout.

### OGBench

These tasks use the HECRL environments. In Scene task 2, press the two buttons to unlock and open the drawer and window while keeping the cube at its target. The task uses step rewards, a control gain of 4, and a 400-step episode limit. Both Scene tasks use a 50,000-transition ECLAIR warmup on Scene task 1.

```bash
export MUJOCO_GL=egl
method=eclair
python train.py --env manip-obj --method "$method" --seed 10
python train.py --env scene-t1 --method "$method" --seed 10
python train.py --env scene-t2 --method "$method" --seed 10
```

For CPU rendering, install the system OSMesa library and set `MUJOCO_GL=osmesa`.

## Evaluate

Pass the policy path printed at the end of training to evaluate it over 100 episodes.

```bash
python evaluate.py path/to/policy.pt
```
