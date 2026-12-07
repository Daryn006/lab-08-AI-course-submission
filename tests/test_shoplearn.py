import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import lab08_core as core
from shoplearn.__main__ import main
from shoplearn.checkpoint import load, save
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, Session, Settings


class ShopTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "shop.ckpt"

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["shoplearn", *map(str, args)]), redirect_stdout(out), redirect_stderr(err):
            try:
                main()
                code = 0
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def check_error(self, *args):
        code, out, err = self.cli(*args)
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertTrue(err.strip())
        self.assertNotIn("Traceback", err)

    def test_supplied_checks(self):
        core.check_bellman_backup(bellman_backup)
        core.check_q_learning(epsilon_greedy, q_update)

    def test_reference_table_and_resume(self):
        settings = Settings(200, 17, 0.7, 13, 0.4)
        reference = None

        def capture(q, *args):
            nonlocal reference
            q_update(q, *args)
            reference = q

        core.run_q_learning(core.ShopParams(order_fixed_cost=settings.fee), GAMMA, 237,
                            settings.seed, epsilon_greedy, capture, settings.alpha,
                            settings.half_life, settings.epsilon)
        for split in (1, 99, 100, 101, 236):
            with self.subTest(split=split):
                first = Session(settings)
                first.train(split)
                save(first, self.file)
                with patch.object(core.InventoryEnv, "step", side_effect=AssertionError("replayed a day")):
                    resumed = load(self.file)
                resumed.train(237 - split)
                self.assertEqual(resumed.days, 237)
                self.assertEqual(reference.tobytes(), resumed.q.tobytes())

    def test_cli_across_processes(self):
        def run(*args):
            return subprocess.check_output([sys.executable, "-m", "shoplearn", *map(str, args)], text=True)

        base = ("train", "--fee", 0, "--seed", 4, "--out", self.file)
        run(*base, "--days", 75, "--half-life", "inf", "--epsilon", 1)
        run(*base, "--days", 82, "--resume", self.file)
        report = json.loads(run("evaluate", self.file))
        run(*base, "--days", 157, "--half-life", "inf", "--epsilon", 1)
        self.assertEqual(report, json.loads(run("evaluate", self.file)))
        saved = load(self.file)
        policy = core.greedy_policy(saved.q, saved.mask)
        self.assertEqual(report["policy"], policy.probs.argmax(axis=1).tolist())
        self.assertEqual(report["days_trained"], 157)
        self.assertEqual(report["q_sha256"], hashlib.sha256(saved.q.astype("<f8").tobytes()).hexdigest())
        self.assertEqual(report["score"], core.score_policy(saved.env.params, policy, GAMMA))
        self.assertEqual(report["regret"], report["optimum"] - report["score"])

    def test_invalid_arguments_and_mismatches(self):
        base = ("train", "--days", 5, "--fee", 1, "--seed", 2, "--out", self.file)
        self.assertEqual(self.cli(*base)[0], 0)
        original = self.file.read_bytes()
        for option, value in [("--fee", -1), ("--seed", -1), ("--days", 0),
                              ("--alpha", 0), ("--half-life", "nan"), ("--epsilon", 1.1)]:
            self.check_error(*base, option, value)
        for option, value in [("--fee", 2), ("--seed", 3), ("--alpha", 1),
                              ("--half-life", "inf"), ("--epsilon", 0)]:
            self.check_error(*base, "--resume", self.file, option, value)
        self.check_error("train", "--out", self.file)
        self.check_error("compare", "--days", 1, "--fee", 0, "--n-seeds", 1)
        self.assertEqual(original, self.file.read_bytes())

    def test_bad_checkpoints(self):
        output = self.file.with_suffix(".new")
        base = ("train", "--days", 1, "--fee", 0, "--seed", 1)
        self.check_error(*base, "--resume", self.file, "--out", output)
        self.assertEqual(self.cli(*base, "--out", self.file)[0], 0)
        good = self.file.read_bytes()
        for damaged in (b"", good[:-1], good.replace(b"shoplearn/1", b"shoplearn/2")):
            self.file.write_bytes(damaged)
            self.check_error(*base, "--resume", self.file, "--out", output)
            self.check_error("evaluate", self.file)
            self.assertFalse(output.exists())

    def test_compare(self):
        code, out, err = self.cli("compare", "--fee", 200, "--days", 10, "--n-seeds", 2)
        self.assertEqual((code, err), (0, ""))
        rows = json.loads(out)["routes"]
        self.assertEqual([(r["route"], r["runs"]) for r in rows],
                         [("order-up-to sweep", 2), ("value iteration", 1), ("Q-learning", 2)])
        self.assertEqual(rows[1]["regret_mean"], 0)
