# ShopLearn

Train a Q-learning agent to choose a daily order for a small shop. A checkpoint lets a new Python process pick up on the next simulated day. Evaluation reports the exact discounted return from the starting stock and the gap to the optimal policy, in tenge.

## Run from a fresh clone

```sh
git clone https://github.com/Daryn006/lab-08-AI-course-submission.git
cd lab-08-AI-course-submission
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Run the same install and test commands from the repository root.

## Train, continue and evaluate

```sh
python -m shoplearn train --fee 200 --days 100 --seed 7 --out shop.ckpt
python -m shoplearn evaluate shop.ckpt
python -m shoplearn train --fee 200 --days 2900 --seed 7 --resume shop.ckpt --out shop.ckpt
python -m shoplearn evaluate shop.ckpt
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Each training command adds the requested number of days. On resume, supply the same fee and seed. Training restores the saved learning rate, visit half-life and exploration probability. If you explicitly supply these options again, their values must match. Use `--half-life inf` for a constant learning rate.

Each evaluation prints one JSON object. Entry `policy[s]` is the number of units to order when the shelf holds `s` units. The SHA-256 digest identifies the complete Q table, so it can distinguish runs even when their greedy policies agree. Comparison reports mean regret and score spread for the order-up-to sweep, value iteration and Q-learning.
