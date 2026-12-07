import argparse
import hashlib
import json

import numpy as np

from lab08_core import ShopParams, compare_strategies, greedy_policy, run_value_iteration, score_policy
from .checkpoint import load, save
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import GAMMA, Session, Settings


def train(args):
    options = {name: getattr(args, name) for name in ("fee", "seed", "alpha", "half_life", "epsilon")
               if getattr(args, name) is not None}
    if args.resume is None:
        session = Session(Settings(**options))
    else:
        session = load(args.resume)
        for key, value in options.items():
            if value != getattr(session.settings, key):
                raise ValueError(f"{key.replace('_', '-')} differs from checkpoint")
    session.train(args.days)
    save(session, args.out)


def evaluate(args):
    session = load(args.file)
    params = session.env.params
    policy = greedy_policy(session.q, session.mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    table = np.ascontiguousarray(session.q, dtype="<f8")
    return dict(days_trained=session.days, fee=session.settings.fee, seed=session.settings.seed,
                score=score, optimum=optimum, regret=optimum - score,
                policy=policy.probs.argmax(axis=1).tolist(),
                q_sha256=hashlib.sha256(table.tobytes()).hexdigest())


def compare(args):
    if args.n_seeds < 2:
        raise ValueError("n-seeds must be at least 2")
    comparison = compare_strategies(ShopParams(order_fixed_cost=args.fee), GAMMA,
                                    backup=bellman_backup, choose_action=epsilon_greedy,
                                    update=q_update, q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    routes = [{key: row[key] for key in ("route", "runs", "regret_mean", "score_sd")}
              for row in comparison.rows()]
    return dict(fee=args.fee, days=args.days, n_seeds=args.n_seeds,
                optimum=comparison.optimum, routes=routes)


def main():
    parser = argparse.ArgumentParser(prog="python -m shoplearn")
    commands = parser.add_subparsers(required=True)
    training = commands.add_parser("train", help="train or continue a saved learner")
    training.set_defaults(run=train)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--out", required=True)
    training.add_argument("--resume")
    for option in ("--alpha", "--half-life", "--epsilon"):
        training.add_argument(option, type=float)
    evaluation = commands.add_parser("evaluate", help="score a saved policy")
    evaluation.add_argument("file")
    evaluation.set_defaults(run=evaluate)
    comparison = commands.add_parser("compare", help="compare three ordering strategies")
    comparison.set_defaults(run=compare)
    comparison.add_argument("--n-seeds", type=int, required=True)
    for command in (training, comparison):
        command.add_argument("--fee", type=int, required=True)
        command.add_argument("--days", type=int, required=True)
    args = parser.parse_args()
    try:
        if hasattr(args, "days") and args.days < 1:
            raise ValueError("days must be at least 1")
        if hasattr(args, "fee") and args.fee < 0:
            raise ValueError("fee must be non-negative")
        result = args.run(args)
        if result is not None:
            print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(2, f"shoplearn: {exc}\n")


if __name__ == "__main__":
    main()
