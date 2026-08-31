# Mario RL: World 1-1 with PPO

A from-scratch, deterministic recreation of a Super Mario Bros.-style World
1-1 and a convolutional agent that learns to finish it from pixels alone.
The repository includes the platformer engine, a lightweight raster
observation pipeline, a PPO trainer, trained checkpoints, and a live dashboard
that shows both gameplay and the network's internal activations.

No game ROM, emulator, sprites, or other external game assets are used. The
level, physics, entities, observations, and rendering are implemented in
Python with NumPy, Pygame, and PyTorch.

![Mario PPO dashboard showing gameplay and CNN activations](docs/dashboard.png)

> This is an independent educational project and is not affiliated with or
> endorsed by Nintendo.

## Quick start

Requirements: Python 3.10 or newer and a platform supported by PyTorch and
Pygame. A CUDA-capable GPU speeds up training but is not needed to play or
watch the trained agent.

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux instead
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch's CPU package works everywhere. For a CUDA-specific build, follow the
installer selector at <https://pytorch.org/get-started/locally/> before
installing the remaining requirements.

### Play the level

```bash
python play.py
```

Use `--scale 2` or another integer to change the window scale.

### Watch the trained agent

The repository includes a trained checkpoint in `runs/mario/`. The dashboard
loads it automatically:

```bash
python dashboard.py --deterministic
```

Omit `--deterministic` to sample from the policy instead of always choosing
its most likely action. Press `D` at any time to switch between the two modes.

### Train or continue training

```bash
# New run with the command-line defaults
python train.py --fresh --run runs/experiment

# Continue the included run to a larger absolute step budget
python train.py --run runs/mario --steps 12000000 --envs 32 --workers 6

# Watch while a separate trainer process runs
python dashboard.py --train --steps 12000000 --envs 32 --workers 6
```

`--steps` is the total target, not a number of extra steps. The included run
has already passed 10 million environment steps, so continuing it requires a
higher value. Use a new `--run` directory for experiments if you want to leave
the supplied checkpoints untouched.

## The from-scratch World 1-1 engine

`mario/` is a self-contained, deterministic 60 Hz platformer. Game logic has
no Pygame dependency; Pygame is only used for the human-facing renderer and
keyboard input. During training the environment renders observations directly
with NumPy, so thousands of steps can run per second without opening a window.

The 212 x 15-tile level includes:

- four pits, pipes of increasing height, staircases, bricks, and question
  blocks;
- Goombas and Koopa Troopas, including stomp, shell, kick, and shell-collision
  behavior;
- coins, mushrooms, fire flowers, stars, power-state transitions, fireballs,
  damage, and invincibility frames;
- variable-height jumps, running acceleration, coyote time, and a jump buffer;
- score, coins, a 400-unit clock, a flagpole at tile 198, and win/death states.

Everything visible is drawn from geometric primitives rather than image
assets. The same game state drives the pretty renderer used by people and the
small grayscale raster used by the policy.

## What the agent sees

The policy never receives Mario's position, velocity, collision flags, enemy
coordinates, score, or any other internal state. Its observation is built as:

```text
game state -> 256 x 240 grayscale camera -> 84 x 84 uint8 frame
           -> stack the latest 4 frames -> 4 x 84 x 84 tensor
```

`mario/raster.py` assigns distinct grayscale values to terrain, blocks,
enemies, items, Mario, and the flag, then downsamples the camera view with
nearest-neighbor sampling. Four frames make motion, direction, and jump phase
observable. Pixel values remain `uint8` until the network scales them to
`[0, 1]`.

One policy decision is held for four 60 Hz game frames. This action repeat
reduces the decision rate while preserving smooth full-speed rendering in the
dashboard.

### Action space

The discrete policy has seven actions, matching the classic simple-movement
set:

| Index | Action | Buttons held |
|---:|---|---|
| 0 | `NOOP` | none |
| 1 | `RIGHT` | right |
| 2 | `RIGHT+A` | right + jump |
| 3 | `RIGHT+B` | right + run/fire |
| 4 | `RIGHT+A+B` | right + jump + run/fire |
| 5 | `A` | jump |
| 6 | `LEFT` | left |

### Human controls

`play.py` controls the game directly:

| Input | Effect |
|---|---|
| Arrow keys or `WASD` | Move; Up/`W` also jumps |
| `Space` or `Z` | Jump; hold for extra height |
| `Shift` or `X` | Run and throw fireballs when powered up |
| `R` | Restart the level |
| `Esc` | Quit |

The dashboard has its own controls:

| Key | Effect |
|---|---|
| `T` | Start or stop the separate training process |
| `S` | Save a timestamped checkpoint snapshot |
| `R` | Reset the current episode |
| `D` | Toggle greedy and sampled actions |
| `H` | Toggle human takeover; movement uses the `play.py` controls |
| `F` | Cycle display speed through 1x, 2x, and 4x |
| `Space` | Pause or resume |
| `Esc` | Quit |

## Reward shaping

The reward in `rl/env.py` encourages useful progress while preserving a large,
unambiguous objective for finishing the level:

| Event | Reward |
|---|---:|
| Forward movement | `+0.12` per pixel |
| Every agent step | `-0.05` |
| Reach the flag | `+150` |
| Death by enemy, pit, or timer | `-25` |
| Stomp an enemy | `+3` |
| Collect a coin | `+1` |
| Collect a power-up | `+8` |
| No forward progress for 350 agent steps | `-10` and truncate the episode |

Per-step rewards are clipped to `[-30, 200]`. Episodes also stop after 2,500
agent steps by default. The progress term supplies a dense learning signal,
the time and stuck penalties discourage waiting, and the terminal bonus keeps
the flagpole as the real goal.

## CNN actor-critic

`rl/model.py` uses the convolutional trunk popularized by Nature DQN, followed
by separate policy and value heads. All convolutional and linear layers use
orthogonal initialization.

| Layer | Output | Parameters |
|---|---:|---:|
| Input | `4 x 84 x 84` | 0 |
| Conv1: 32 filters, `8 x 8`, stride 4 | `32 x 20 x 20` | 8,224 |
| Conv2: 64 filters, `4 x 4`, stride 2 | `64 x 9 x 9` | 32,832 |
| Conv3: 64 filters, `3 x 3`, stride 1 | `64 x 7 x 7` | 36,928 |
| Fully connected: 3,136 -> 512 | `512` | 1,606,144 |
| Policy head: 512 -> 7 | 7 action logits | 3,591 |
| Value head: 512 -> 1 | scalar value | 513 |
| **Total** | | **1,688,232** |

ReLU follows each trunk layer. The policy head defines a categorical action
distribution, while the value head estimates `V(s)` for advantage estimation.
The dashboard calls the same model's activation-aware forward pass; it does
not use a separate visualization network.

## PPO + GAE training

`rl/ppo.py` implements clipped Proximal Policy Optimization with generalized
advantage estimation. A rollout is collected from vectorized copies of the
environment, advantages are computed backward through time, and the flattened
batch is shuffled across PPO epochs and minibatches.

| Setting | Default |
|---|---:|
| Parallel environments | 16 |
| Worker processes | 0 (in-process) |
| Rollout length per environment | 128 agent steps |
| Samples per update | 2,048 |
| Total step budget | 6,000,000 |
| Discount, gamma | 0.99 |
| GAE lambda | 0.95 |
| PPO clip range | 0.10 |
| PPO epochs per batch | 4 |
| Minibatches per epoch | 4 |
| Adam learning rate | `2.5e-4` |
| Entropy coefficient | 0.01 |
| Value-loss coefficient | 0.5 |
| Gradient-norm limit | 0.5 |
| Checkpoint interval | 20 updates |

The learning rate anneals linearly with global progress, with a floor at 5%
of the initial rate. Advantages are normalized independently in each
minibatch. `--envs` controls the number of simultaneous environments, while
`--workers` can distribute them across subprocesses. For example, the
included trained run used 32 environments, six workers, and 4,096 samples per
update.

Useful training flags:

```text
--steps N          absolute environment-step target
--envs N           number of parallel environments
--workers N        worker processes; 0 keeps stepping in-process
--rollout N        steps per environment in each update
--lr FLOAT         initial Adam learning rate
--entropy FLOAT    entropy-bonus coefficient
--device MODE      auto, cuda, or cpu
--run PATH         checkpoint and metrics directory
--save-every N     updates between periodic checkpoints
--seed N           random seed
--fresh            ignore an existing checkpoint and start randomly initialized
```

## Resume, checkpoints, and included weights

Unless `--fresh` is passed, `train.py` automatically loads
`<run>/checkpoint.pt`. A checkpoint contains:

- model weights and Adam optimizer state;
- global step, update, episode, win, best-progress, and best-reward counters;
- reward, progress, policy loss, value loss, entropy, and learning-rate
  histories used by the dashboard;
- recent episode statistics, the saved configuration, and PyTorch/NumPy RNG
  states.

The current command-line configuration supplies the new target budget, so a
run can be extended by increasing `--steps`. Environment episodes themselves
restart when a new trainer process launches; optimization and metric state are
restored.

Training writes `checkpoint.pt` periodically and again on shutdown, including
Ctrl+C. It writes `best.pt` when best progress improves materially. The
dashboard's `S` key copies the current checkpoint into `snapshots/`.

```text
runs/mario/
|-- checkpoint.pt          resumable training state
|-- best.pt                best-progress checkpoint
|-- status.json            live metrics read by the dashboard
`-- snapshots/             retained milestone and manual snapshots
```

These trained artifacts are intentionally tracked in Git. Each weight file is
well below GitHub's 100 MB per-file limit, allowing the repository to work
immediately after cloning without a separate model download.

## Two-screen dashboard

`dashboard.py` presents two coordinated screens in one live window:

1. **Game screen.** The rendered level, HUD, current action, policy mode,
   episode result, progress, score, coins, power state, episodes, and flags.
2. **Network screen.** All four input frames; the 32 Conv1, 64 Conv2, and 64
   Conv3 feature maps; the 512-unit hidden layer; the seven action
   probabilities; the value estimate; and live reward/progress curves.

A navigator underneath traces the active pipeline from environment step and
rasterization through inference, GAE, PPO loss, optimizer update, and
checkpointing. It labels tensor shapes, source locations, parameter counts,
training throughput, learning rate, entropy, update count, and total steps.

The display advances the game at 60 Hz. The policy still chooses only once
every fourth frame, and the held action animates on the intervening frames.
Pressing `T` launches `train.py` in a separate process; the dashboard polls the
status file and hot-reloads newer checkpoint weights. Run only one trainer for
each run directory to avoid competing checkpoint writers.

## Project layout

```text
mario/
  constants.py       tiles, physics, grayscale values, and actions
  level.py           World 1-1 geometry, blocks, items, and enemies
  entities.py        Mario, enemies, power-ups, shells, and fireballs
  game.py            deterministic frame-by-frame engine
  raster.py          84 x 84 NumPy observation renderer
  render.py          Pygame presentation renderer
rl/
  env.py             frame stack, rewards, and vectorized environments
  model.py           CNN actor-critic
  ppo.py             PPO, GAE, metrics, and checkpointing
runs/mario/           included trained weights, status, and snapshots
docs/dashboard.png   dashboard screenshot from a live run
tools/                small project utilities
play.py               human-play entry point
train.py              headless training entry point
dashboard.py          gameplay and network-visualization dashboard
requirements.txt     Python dependencies
```

## Tuning ideas

| Goal | Example |
|---|---|
| Use the trained run longer | `python train.py --steps 12000000 --envs 32 --workers 6` |
| Train on CPU | `python train.py --device cpu --run runs/cpu-test` |
| Increase exploration | `python train.py --entropy 0.02 --run runs/explore` |
| Change the level | Edit the level definitions in `mario/level.py` |
| Change reward shaping | Edit the `R_*` constants in `rl/env.py` |
| Compare a fresh policy | `python train.py --fresh --run runs/fresh` |

On the machine used for the included checkpoint, 32 environments across six
workers ran at roughly 6,000-6,500 environment steps per second. Throughput
will vary with CPU, GPU, operating system, and process count.
