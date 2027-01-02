# ECLAIR: Entity-Centric Exploration through Latent Dynamics for Visual Reinforcement Learning

This is the official codebase for ECLAIR, accepted at **ICLR 2027**.

> **Entity-Centric Exploration through Latent Dynamics for Visual Reinforcement Learning**\
> *Carl Qi, Tal Daniel, Caleb Chuck, and Amy Zhang*\
> [Project page](https://sites.google.com/view/eclair-rl) • [Paper (arXiv)](https://arxiv.org/abs/2612.47771) • [BibTeX](#citation)

## Install

Use Python 3.8 or 3.11 on Linux. From the repository root, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Train

Set `method` to `ppo`, `rnd`, `eps-greedy`, or `eclair`, then run the command for your task. Each command starts one process with 32 environments. The standard ECLAIR setup uses four visible GPUs. World-model warmup uses 8 sequences per GPU on MiniHack and 4 on HECRL.

Training reports `success_rate` over the last 32 completed episodes. An episode counts as successful when the task goal is satisfied at its final step.

### MiniHack

```bash
method=eclair
python train.py --env keyroom --method "$method" --seed 3
python train.py --env MiniHack-KeyRoom-Fixed-S5-v0 --method "$method" --seed 2
python train.py --env MiniHack-MultiRoom-N2-v0 --method "$method" --seed 0
python train.py --env MiniHack-MultiRoom-N4-v0 --method "$method" --seed 0
python train.py --env MiniHack-MultiRoom-N6-v0 --method "$method" --seed 1
```

`keyroom` selects `MiniHack-KeyRoom-S5-v0`, which randomizes the room layout.

### OGBench manipulation

These are adaptations of the OGBench tasks from [HECRL](https://github.com/DanHrmti/HECRL).
```bash
export MUJOCO_GL=egl
method=eclair
python train.py --env manip-obj --method "$method" --seed 0
python train.py --env scene-t1 --method "$method" --seed 0
python train.py --env scene-t2 --method "$method" --seed 0
```

Both scene tasks give a reward of `0` when all five goal conditions hold and `-1` otherwise. The `success_frac` metric reports the fraction of conditions met.

For CPU rendering, install the system OSMesa library and set `MUJOCO_GL=osmesa`.

## Evaluate

Pass the policy path printed at the end of training to measure `success_rate` over 100 fresh episodes.

```bash
python evaluate.py path/to/policy.pt
```

## Citation

```bibtex
@misc{qi2026entitycentricexplorationlatentdynamics,
  title = {Entity-Centric Exploration through Latent Dynamics for Visual Reinforcement Learning},
  author = {Carl Qi and Tal Daniel and Caleb Chuck and Amy Zhang},
  year = {2026},
  eprint = {2612.47771},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2612.47771},
}
```
