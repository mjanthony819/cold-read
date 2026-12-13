# Cold Read

A browser game where the city's pursuit AI runs a small neural network trained to predict which way you will turn at the next junction. It does not chase where you are. It waits where you will be.

Play: https://mjanthony819.github.io/cold-read/

Built for the Ultimate AI Game Hackathon (Starfield Labs). Everything here is invented for the game: the city, the drivers, the pursuit, the data. No asset, map, character or piece of code comes from another game.

## The game

You are a night courier in a synthetic grid city. Pick up the amber ring, drop at the amber block. One pursuit car is on you at the start, and every two deliveries adds another, up to three.

The pursuit does not follow your tail. At every junction, a neural network reads the junction, your speed, your last three turns and the distance to your pursuers, and predicts which way you will turn. When it is confident enough, the pursuit vehicles stop chasing your current position and drive to the exit it expects, cutting you off. The red dashed line on screen is that prediction. Break your pattern and its confidence drops and the pursuit falls back to plain chasing.

The end screen is the model's report card on you: how many of your turns it called, at what confidence, and how predictable your turn distribution was.

Controls: WASD or arrow keys. Brake into corners, the car turns less at low speed.

## The model

Two parts, both small enough to run in a browser tab with no key and no server.

1. **Turn net** (`model.js`, weights in `turn-net.json`). A 22-feature input, two hidden layers of 48, four-way softmax over left / straight / right / U-turn, masked to the exits that actually exist at that junction. Trained offline in numpy (`train.py`) on junction decisions recorded from the real simulation (`gen-data.mjs`), by scripted drivers with different habits.

2. **Online adapter** (`AdaptivePredictor` in `model.js`). The net is frozen at runtime. On top of it, a small Dirichlet count per (previous turn, junction type) learns the person actually driving, and its weight grows with the number of junctions seen. Early in a run the net dominates; later the adapter does.

### Measured results

Held-out numbers, whole runs held out of training, so no junction from a run in the test set appears in training. Source: `metrics.json`.

| Predictor | Next-turn accuracy on held-out runs |
| --- | --- |
| Uniform over available exits | 27.4% |
| Global turn frequency | 37.7% |
| Junction-type frequency | 37.7% |
| Markov: previous turn only | 39.8% |
| **Turn net (this project)** | **42.4%** |

The net is well calibrated: turns it predicted at 34% confidence came true 34% of the time, and the 85% confidence bin was right 83% of the time. That calibration is why the game can gate the pursuit on confidence instead of always acting on the top guess.

Per driver type in the test split: commuter 56.6%, left-habit 44.3%, right-habit 44.7%, target-chasing 27.3%, random 26.8%. The random driver sits at chance, which is the honest sanity check: the model learns habits, not magic.

Adaptation (`eval-sim.json`). Both drivers below were held out of training entirely. 60 seeded runs per condition, one pursuit car, same seeds for every condition.

| Driver | Chaser policy | Runs captured | Prediction accuracy, first 10 junctions | after 10 junctions |
| --- | --- | --- | --- | --- |
| Habit by junction type | greedy (drives at you) | 100% | - | - |
| Habit by junction type | net only | 95% | 40% | 42% |
| Habit by junction type | net + online adapter | 95% | 41% | 48% |
| Habit, and runs when chased | greedy | 95% | - | - |
| Habit, and runs when chased | net only | 82% | 25% | 30% |
| Habit, and runs when chased | net + online adapter | 97% | 24% | 25% |

Read the accuracy columns, not the capture column. With one pursuit car and a driver who flees, capture rate is noisy: the adapted predictor caught more runs of the fleeing driver while predicting that driver less accurately, because catching comes from where the car is sent as much as from being right. The clean signal is the accuracy column, and it says two things. The adapter is what carries the late run: the frozen net sits at 42% after ten junctions while the adapted predictor reaches 48%, because the counts are learning the person actually driving. And a driver who deliberately runs costs the model most of its accuracy, down to about 25%. Evasion is an anti-prediction strategy, and the game is built around that.

### What the model does not do

- It is trained on scripted drivers, not on people. The accuracy above measures how well it learns habits; it is not a claim about human players.
- It predicts the next junction only. It does not predict routes, and it has no idea where you are going.
- Against a driver who deliberately runs, its accuracy falls to about 25% and the pursuit's edge shrinks (`eval-sim.json`, the fleeing driver). Random driving is a real defence, which is the point of the game.

## How AI was used

- The turn net was trained here, from data generated by this project's own simulation. No pretrained model is used at runtime.
- The code, tests and copy were written with an AI coding agent (Claude, via Instinct) working under my direction, and reviewed before publishing. The AI disclosure above covers the demo video as well: narration is synthesised, captions are burned in.
- No hosted model, API key or paid service is used by the game. It runs entirely in the browser.

## Run it locally

Static site, no build step, no dependencies.

```
python3 -m http.server 8080
# open http://localhost:8080
```

Regenerate the training data and retrain (needs Python 3 and numpy):

```
node gen-data.mjs 8000 samples.jsonl 5000
python3 train.py samples.jsonl turn-net.json metrics.json
node eval-sim.mjs
```

## Files

- `index.html`, `style.css` - the shell and the HUD
- `main.js` - boot, input, loop, HUD, run report
- `sim.js` - city generation, vehicle physics, junction detection, pursuit, the scripted drivers. Shared by the game and the headless tools.
- `model.js` - the net's forward pass and the online adapter
- `render.js` - canvas rendering
- `turn-net.json` - trained weights plus the model card in `meta`
- `gen-data.mjs`, `train.py`, `eval-sim.mjs` - data generation, training, evaluation
- `metrics.json`, `eval-sim.json` - the numbers quoted above
