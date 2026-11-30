# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests on the local node with a fake training script (no torch needed)."""
import contextlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from autonomousfrontier import source
from autonomousfrontier.cli import main

TRAIN = '''\
LR = 0.1
DEPTH = 4
NAME = "base"


def score(lr):
    return 1.0 + abs(lr - 0.3)


print("steps: 100")
print(f"val_bpb: {score(LR):.6f}")
'''


class SourceTests(unittest.TestCase):
    def test_settings_and_overrides(self):
        self.assertEqual(source.settings(TRAIN), {"LR": 0.1, "DEPTH": 4, "NAME": "base"})
        changed = source.apply_settings(TRAIN, {"LR": "3e-1", "NAME": "wide"})
        self.assertEqual(source.settings(changed), {"LR": 0.3, "DEPTH": 4, "NAME": "wide"})
        with self.assertRaises(KeyError):
            source.apply_settings(TRAIN, {"MISSING": "1"})

    def test_setting_change_is_not_a_code_change(self):
        self.assertEqual(source.code_changes(TRAIN, source.apply_settings(TRAIN, {"LR": "0.2"})), [])
        edited = TRAIN.replace("abs(lr - 0.3)", "abs(lr - 0.25)")
        self.assertEqual([c[:2] for c in source.code_changes(TRAIN, edited)], [("score", "changed")])

    def test_methods_are_their_own_blocks(self):
        a = "class M:\n    X = 1\n    def f(self):\n        return 1\n"
        b = a.replace("return 1", "return 2")
        self.assertEqual([c[:2] for c in source.code_changes(a, b)], [("M.f", "changed")])


class CliTests(unittest.TestCase):
    def test_no_function_is_defined_twice(self):
        # a second top-level def silently replaces the first (this broke `af metrics` once)
        import ast
        import autonomousfrontier
        for path in Path(autonomousfrontier.__file__).parent.glob("*.py"):
            names = [n.name for n in ast.parse(path.read_text()).body
                     if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
            self.assertEqual(sorted({n for n in names if names.count(n) > 1}), [], path.name)


class NodeTests(unittest.TestCase):
    def test_remote_push_resumes_and_retries_transport_failure(self):
        import subprocess
        from autonomousfrontier.nodes import Node
        with tempfile.TemporaryDirectory() as root:
            node = Node("remote", {"ssh": "host", "path": "/remote"}, Path(root), {"files": ["train.py"]})
            (Path(root) / "train.py").write_text("print('test')\n")
            results = [subprocess.CompletedProcess([], 255, "", "Connection closed"),
                       subprocess.CompletedProcess([], 0, "", "")]
            with mock.patch.object(node, "sh"), mock.patch("autonomousfrontier.nodes.time.sleep"), \
                    mock.patch("autonomousfrontier.nodes.subprocess.run", side_effect=results) as transfer:
                node.push()
            self.assertEqual(transfer.call_count, 2)
            command = transfer.call_args.args[0]
            self.assertIn("--partial", command)
            self.assertIn("ServerAliveInterval=15", command[command.index("-e") + 1])

    def test_push_reports_transfer_error_without_retrying_bad_files(self):
        import subprocess
        from autonomousfrontier.nodes import Node
        with tempfile.TemporaryDirectory() as root:
            node = Node("remote", {"ssh": "host", "path": "/remote"}, Path(root), {"files": ["train.py"]})
            (Path(root) / "train.py").write_text("print('test')\n")
            result = subprocess.CompletedProcess([], 23, "", "Permission denied for destination")
            with mock.patch.object(node, "sh"), \
                    mock.patch("autonomousfrontier.nodes.subprocess.run", return_value=result) as transfer:
                with self.assertRaisesRegex(RuntimeError, "Permission denied for destination"):
                    node.push()
            self.assertEqual(transfer.call_count, 1)

    def test_bare_activate_path_is_sourced(self):
        from autonomousfrontier.nodes import Node
        n = Node("x", {"ssh": "h", "path": "/p", "activate": "/v/bin/activate"}, Path("."), {})
        self.assertEqual(n.env, "source /v/bin/activate")
        n = Node("x", {"ssh": "h", "path": "/p", "activate": "conda activate ml"}, Path("."), {})
        self.assertEqual(n.env, "conda activate ml")


    def test_agent_finds_runs_from_any_workspace(self):
        # the node agent finds a live af job from its environment, with nothing registered anywhere
        import subprocess
        from autonomousfrontier.node_agent.agent import Agent
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / "some-workspace" / "runs" / "r042"
            run_dir.mkdir(parents=True)
            job = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                   env=dict(os.environ, AF_RUN_DIR=str(run_dir)))
            try:
                time.sleep(0.5)
                self.assertIn(run_dir, {Path(x).resolve() for x in Agent.running_run_dirs()}
                              | Agent.running_run_dirs())
            finally:
                job.kill()

    def test_busy_sees_training_programs_not_words(self):
        import subprocess
        from autonomousfrontier.nodes import Node
        node = Node("x", {"type": "cpu"}, Path("."), {})
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "torchrun"
            fake.write_text("import time; time.sleep(30)\n")
            words = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "torchrun neuronx-cc"])
            self.assertEqual(node.busy(), "")                      # the word in an argument is not training
            job = subprocess.Popen([sys.executable, str(fake)])
            try:
                self.assertIn(str(job.pid), node.busy())           # python running torchrun is
            finally:
                job.kill()
                words.kill()


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # a home of its own: runs register paths and default folders under $HOME; never touch the real one
        self.home = tempfile.TemporaryDirectory()
        self.home_patch = mock.patch.dict(os.environ, {"HOME": self.home.name})
        self.home_patch.start()
        self.cwd = os.getcwd()
        os.chdir(self.root)
        (self.root / "train.py").write_text(TRAIN)
        self.af("init")
        cfg = json.loads((self.root / "af.json").read_text())
        cfg["command"] = "python3 {script}"
        (self.root / "af.json").write_text(json.dumps(cfg))

    def tearDown(self):
        os.chdir(self.cwd)
        self.home_patch.stop()
        self.home.cleanup()
        self.tmp.cleanup()

    def af(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(list(args))
        return out.getvalue()

    def db(self):
        con = sqlite3.connect(self.root / "af.db")
        self.addCleanup(con.close)
        return con

    def test_loop(self):
        self.af("run", "--name", "base", "-m", "baseline", "--every", "0.1")
        self.af("run", "--name", "lr2", "--set", "LR=0.2", "--every", "0.1")
        self.af("run", "--name", "lr5", "--set", "LR=0.5", "--every", "0.1")
        con = self.db()
        self.assertEqual(con.execute("SELECT name, parent, status FROM runs ORDER BY name").fetchall(),
                         [("base", None, "done"), ("lr2", "base", "done"), ("lr5", "lr2", "done")])
        self.assertAlmostEqual(con.execute("SELECT metric FROM runs WHERE name='lr2'").fetchone()[0], 1.1)
        self.assertEqual(con.execute("SELECT value FROM metrics WHERE run='base' AND key='steps'").fetchone()[0], 100)
        tried = self.af("q", "tried", "LR")
        self.assertLess(tried.index("0.1"), tried.index("0.2"))
        self.assertIn("lr5", tried)
        self.assertIn("LR", self.af("q", "changes", "lr2"))
        self.assertIn("1 ", self.af("q", "untried").split("DEPTH")[1][:40])

        (self.root / "train.py").write_text(TRAIN.replace("abs(lr - 0.3)", "abs(lr - 0.2)"))
        self.af("run", "--name", "code", "--set", "LR=0.2", "-m", "move the optimum", "--every", "0.1")
        self.assertEqual(con.execute("SELECT block FROM code_changes WHERE run='code'").fetchall(), [("score",)])
        self.assertIn("code", self.af("q", "block", "score"))
        self.assertIn("code", self.af("q", "best", "-n", "1"))

    def test_failed_run_and_checkout(self):
        (self.root / "train.py").write_text(TRAIN + "raise SystemExit('diverged')\n")
        with self.assertRaises(SystemExit):
            self.af("run", "--name", "bad", "--every", "0.1")
        self.assertEqual(self.db().execute("SELECT status FROM runs").fetchone()[0], "failed")
        self.assertIn("diverged", self.af("q", "failed"))
        (self.root / "train.py").write_text("edited but never run\n")
        with self.assertRaises(SystemExit):
            self.af("checkout", "bad")
        self.af("checkout", "bad", "--force")
        self.assertIn("diverged", (self.root / "train.py").read_text())

    def test_script_can_import_project_files(self):
        (self.root / "helper.py").write_text("BONUS = 0.5\n")
        (self.root / "train.py").write_text("from helper import BONUS\nprint(f'val_bpb: {1 + BONUS}')\n")
        self.af("run", "--name", "imp", "--every", "0.1")
        self.assertEqual(self.db().execute("SELECT metric FROM runs").fetchone()[0], 1.5)

    def test_detach_then_sync(self):
        self.af("run", "--name", "bg", "--detach")
        import time
        for _ in range(100):
            if (self.root / "runs" / "bg" / "done").exists():
                break
            time.sleep(0.05)
        self.assertIn("bg done", self.af("sync"))

    def test_reused_run_folder_is_cleared(self):
        stale = self.root / "runs" / "again"
        stale.mkdir(parents=True)
        (stale / "done").write_text("0 1")
        (stale / "run.log").write_text("val_bpb: 9.0\n")
        self.af("run", "--name", "again", "--every", "0.1")
        self.assertAlmostEqual(self.db().execute("SELECT metric FROM runs").fetchone()[0], 1.2)

    def test_check_local_node(self):
        out = self.af("check")
        self.assertIn("local", out)
        self.assertIn("ready", out)

    def test_start_status_log_stop_restart(self):
        (self.root / "train.py").write_text(
            "import time\nprint('warming up', flush=True)\ntime.sleep(30)\nprint('val_bpb: 1.0')\n")
        self.af("start", "--name", "slow")
        import time
        for _ in range(50):
            if "warming up" in self.af("log", "slow"):
                break
            time.sleep(0.1)
        self.assertIn("warming up", self.af("log"))
        self.assertIn("warming up", self.af("view", "log", "local"))
        self.assertIn("warming up", self.af("log", "slow"))
        self.assertIn("slow", self.af("status"))
        self.assertIn("running", self.af("status"))
        self.af("stop", "slow")
        self.assertEqual(self.db().execute("SELECT status FROM runs WHERE name='slow'").fetchone()[0],
                         "failed")
        self.assertIn("slow-2 started", self.af("restart", "slow"))
        con = self.db()
        self.assertEqual(con.execute("SELECT source_sha FROM runs WHERE name='slow-2'").fetchone(),
                         con.execute("SELECT source_sha FROM runs WHERE name='slow'").fetchone())
        self.af("stop", "slow-2")
        self.assertIn("nothing is running", self.af("status"))

    def test_offline_node_does_not_block(self):
        cfg = json.loads((self.root / "af.json").read_text())
        cfg["execution_nodes"]["gone"] = {"ssh": "nobody@192.0.2.1", "path": "/x"}  # TEST-NET, unroutable
        (self.root / "af.json").write_text(json.dumps(cfg))
        with sqlite3.connect(self.root / "af.db") as con:
            con.execute("INSERT INTO runs (name, node, status) VALUES ('old', 'gone', 'running')")
        con.close()
        self.assertIn("waiting: node is offline", self.af("status"))
        self.assertIn("stopped (node offline)", self.af("stop", "old"))

    def test_settings_space_and_clean(self):
        (self.root / "train.py").write_text(
            "import os\nLR = 0.1\n"
            "path = os.path.join(os.environ['AF_RUN_DIR'], 'final.pt')\n"
            "open(path, 'wb').write(b'x' * 2_000_000)\n"
            "print(f'checkpoint_path: {path}')\nprint(f'val_bpb: {1 + abs(LR - 0.3)}')\n")
        cfg = json.loads((self.root / "af.json").read_text())
        cfg["settings"] = {"LR": 0.25}               # applies to every run
        (self.root / "af.json").write_text(json.dumps(cfg))
        self.assertIn("model:", self.af("run", "--name", "a", "--every", "0.1"))
        self.af("run", "--name", "b", "--set", "LR=0.1", "--every", "0.1")   # --set wins over settings
        self.af("run", "--name", "c", "--set", "LR=0.9", "--every", "0.1")
        con = self.db()
        self.assertEqual(con.execute("SELECT value FROM params WHERE run='a' AND key='LR'").fetchone()[0], "0.25")
        self.assertEqual(con.execute("SELECT value FROM params WHERE run='b' AND key='LR'").fetchone()[0], "0.1")
        space = self.af("space")
        self.assertIn("3 with a model", space)
        out = self.af("clean", "--keep", "1", "--yes")
        self.assertIn("runs/b/final.pt", out)
        self.assertIn("runs/c/final.pt", out)
        self.assertNotIn("runs/a/final.pt", out)    # the best run keeps its model
        self.assertTrue((self.root / "runs/a/final.pt").exists())
        self.assertFalse((self.root / "runs/c/final.pt").exists())
        self.assertTrue((self.root / "runs/c/run.log").exists())
        self.assertEqual(con.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 3)

    def test_plain_words(self):
        (self.root / "train.py").write_text("TIME_BUDGET = 120\nprint(f'val_bpb: {1 + TIME_BUDGET / 1000}')\n")
        self.af("run", "training", "5min", "--name", "w", "--every", "0.1")
        self.assertEqual(self.db().execute("SELECT value FROM params WHERE run='w' AND key='TIME_BUDGET'")
                         .fetchone()[0], "300")
        self.af("run", "90s", "local", "--name", "w2", "--every", "0.1")
        self.assertEqual(self.db().execute("SELECT value FROM params WHERE run='w2' AND key='TIME_BUDGET'")
                         .fetchone()[0], "90")
        with self.assertRaises(SystemExit):
            self.af("run", "5 minutes please")

    def test_headless_study_budget_blocks_before_launch(self):
        (self.root / "train.py").write_text("TIME_BUDGET = 1800\nprint('val_bpb: 1.0')\n")
        with mock.patch.dict(os.environ, {"AF_SESSION": "1", "AF_RUN_LIMIT": "3", "AF_FULL_RUN_LIMIT": "1"}):
            self.af("run", "--name", "full", "--every", "0.1")
            with self.assertRaisesRegex(SystemExit, "full-run budget"):
                self.af("run", "--name", "extra", "--every", "0.1")
            self.af("run", "3min", "--name", "check1", "--every", "0.1")
            self.af("run", "3min", "--name", "check2", "--every", "0.1")
            with self.assertRaisesRegex(SystemExit, "session run budget"):
                self.af("run", "3min", "--name", "extra", "--every", "0.1")
        self.assertEqual(self.db().execute("SELECT COUNT(*) FROM runs").fetchone()[0], 3)

    def test_headless_deadline_blocks_before_launch(self):
        with mock.patch.dict(os.environ, {"AF_SESSION": "1", "AF_RUN_DEADLINE": "1"}):
            with self.assertRaisesRegex(SystemExit, "launch deadline"):
                self.af("run", "--name", "late")
        self.assertEqual(self.db().execute("SELECT COUNT(*) FROM runs").fetchone()[0], 0)

    def test_missing_nodes_are_explained(self):
        def error(*args):
            with self.assertRaises(SystemExit) as e:
                self.af(*args)
            return str(e.exception.code)
        self.assertIn("af.json.example.trn2", error("start", "trn2"))
        self.assertIn("af.json.example.gb10", error("start", "5min", "dgx"))
        self.assertIn("af.json.example.mps", error("start", "mac"))
        self.assertIn("is not defined in af.json", error("check", "dgx-gb10"))
        self.assertIn("ready", self.af("check", "cpu"))      # short name: the node's type
        self.assertIn("is not defined in af.json", error("start", "--node", "dgx-gb10"))
        self.assertIn("don't understand", error("start", "banana"))
        (self.root / "af.json").write_text('{"execution_nodes": {')
        self.assertIn("not valid JSON", error("nodes"))
        (self.root / "af.json").write_text('{"metric": "val_bpb"}')
        self.assertIn("no execution nodes", error("nodes"))

    def test_node_first_grammar(self):
        (self.root / "train.py").write_text(
            "import os\nTIME_BUDGET = 1\n"
            "open(os.path.join(os.environ['AF_RUN_DIR'], 'final.pt'), 'wb').write(b'w' * 1000)\n"
            "print('val_bpb: 1.5')\n")
        self.af("local", "run", "2min", "--every", "0.1")         # af <node> <action> <words>
        con = self.db()
        self.assertEqual(con.execute("SELECT node, status FROM runs").fetchone(), ("local", "done"))
        self.assertEqual(con.execute("SELECT value FROM params WHERE key='TIME_BUDGET'").fetchone()[0], "120")
        self.assertIn("(best)", self.af("local", "models"))
        self.assertIn("final.pt", self.af("local", "model", "best"))
        self.assertIn("models/r001/final.pt", self.af("local", "get", "model", "best"))
        self.assertTrue((self.root / "models/r001/train.py").exists())
        self.assertIn("val_bpb: 1.5", self.af("local", "log"))
        from autonomousfrontier.cli import node_first
        self.assertEqual(node_first(["local", "model", "latest", "inference", "Hi there"]),
                         ["generate", "Hi there", "--node", "local", "--run", "latest"])
        self.assertEqual(node_first(["local", "generate", "latest", "Hi"]),
                         ["generate", "Hi", "--node", "local", "--run", "latest"])
        self.assertEqual(node_first(["local", "generate", "Hi"]), ["generate", "Hi", "--node", "local"])
        self.assertEqual(node_first(["local", "model", "latest", "get"]), ["get", "local", "latest"])
        self.assertIn("model latest inference", self.af("local", "model", "latest"))
        from autonomousfrontier.cli import read_command_line as resolve   # what the Control Center terminal checks
        self.assertEqual(resolve(["--profile", "p", "local", "agent", "uninstall"]),
                         (["agent", "uninstall", "local"], "p"))
        self.assertEqual(resolve(["cleanup", "local"])[0][0], "cleanup")
        self.assertEqual(resolve(["rm", "-rf", "/"])[0][0], "rm")
        with self.assertRaises(SystemExit) as e:
            self.af("local", "fly")
        self.assertIn("unknown action", str(e.exception.code))

    def test_results_are_collected_automatically(self):
        (self.root / "train.py").write_text("print('val_bpb: 1.25')\n")
        self.af("start", "--name", "bg")
        import time
        for _ in range(100):
            if (self.root / "runs" / "bg" / "done").exists():
                break
            time.sleep(0.05)
        # no `status` or `sync`: asking for results records the finished run first
        self.assertIn("bg", self.af("q", "best"))
        self.assertEqual(self.db().execute("SELECT status FROM runs WHERE name='bg'").fetchone()[0], "done")

    def test_include_compile_time_flag(self):
        (self.root / "train.py").write_text("SKIP_COMPILE_TIME = True\nprint('val_bpb: 1.0')\n")
        self.af("run", "--name", "a", "--every", "0.1")
        self.af("run", "--name", "b", "--include-compile-time", "--every", "0.1")
        con = self.db()
        q = "SELECT value FROM params WHERE run=? AND key='SKIP_COMPILE_TIME'"
        self.assertEqual(con.execute(q, ("a",)).fetchone()[0], "True")
        self.assertEqual(con.execute(q, ("b",)).fetchone()[0], "False")

    def test_runs_on_another_metric_never_compete(self):
        (self.root / "train.py").write_text("print('old_score: 0.5')\nprint('val_bpb: 1.4')\n")
        cfg = json.loads((self.root / "af.json").read_text())
        cfg["metric"] = "old_score"
        (self.root / "af.json").write_text(json.dumps(cfg))
        self.af("run", "--name", "old", "--every", "0.1")         # scored 0.5 on another metric
        cfg["metric"] = "val_bpb"
        (self.root / "af.json").write_text(json.dumps(cfg))
        self.af("run", "--name", "new", "--every", "0.1")         # scored 1.4 on val_bpb
        best = self.af("q", "best")
        self.assertIn("new", best)
        self.assertNotIn("old ", best)
        self.assertEqual(self.db().execute("SELECT parent FROM runs WHERE name='new'").fetchone()[0], None)

    def test_training_profiles(self):
        # two profiles, each with its own baseline script and helper file; runs on a separate node path
        for name, score in (("a", "abs(LR - 0.3) + helper.base()"), ("b", "2.0")):
            d = self.root / "profiles" / name
            d.mkdir(parents=True)
            (d / "train.py").write_text(f"import helper\nLR = 0.1\nprint(f'val_bpb: {{{score}:.4f}}')\n"
                                        .replace("import helper\n", "import helper\n" if name == "a" else ""))
            (d / "helper.py").write_text("def base():\n    return 1.0\n")
            (d / "profile.json").write_text(json.dumps({"metric": "val_bpb", "settings": {"LR": 0.2}}))
        cfg = json.loads((self.root / "af.json").read_text())
        cfg["profile"] = "a"
        cfg["execution_nodes"]["local"]["path"] = str(self.root / "node")
        (self.root / "af.json").write_text(json.dumps(cfg))
        self.af("run", "--name", "pa", "--every", "0.1")                  # profile a, LR 0.2 from its settings
        self.af("run", "--name", "pb", "--profile", "b", "--every", "0.1")
        con = self.db()
        self.assertEqual(con.execute("SELECT profile, metric FROM runs WHERE name='pa'").fetchone(), ("a", 1.1))
        self.assertEqual(con.execute("SELECT profile, parent FROM runs WHERE name='pb'").fetchone(), ("b", None))
        self.assertTrue((self.root / "node/profiles/a/helper.py").exists())   # the profile's own files
        self.assertTrue((self.root / "node/profiles/a/task.json").exists())
        self.assertTrue((self.root / "node/runs/pa/train.py").exists())       # runs share one folder
        self.assertNotIn("pb", self.af("q", "best"))
        self.assertIn("pb", self.af("q", "best", "--profile", "b"))
        self.assertIn("b ", self.af("profile", "list"))
        with self.assertRaises(SystemExit) as e:
            self.af("q", "best", "--profile", "nope")
        self.assertIn("no training profile", str(e.exception.code))

    def test_unexpected_error_is_explained(self):
        from unittest import mock
        with mock.patch("autonomousfrontier.cli.cmd_nodes", side_effect=RuntimeError("boom")), \
                mock.patch.dict(os.environ, {"AF_DEBUG": ""}):
            import autonomousfrontier.cli as cli
            ap = cli.build_parser()
            ap._subparsers._group_actions[0].choices["nodes"].set_defaults(fn=cli.cmd_nodes)
            with self.assertRaises(SystemExit) as e:
                self.af("nodes")
        message = str(e.exception.code)
        self.assertIn("failed unexpectedly: RuntimeError: boom", message)
        self.assertIn("--help", message)
        self.assertNotIn("Traceback", message)
        self.assertIn("boom", (self.root / "logs" / "af-errors.log").read_text())

    def test_every_run_becomes_knowledge(self):
        self.af("run", "--name", "base", "--every", "0.1")                 # LR 0.1: 1.2
        self.af("run", "--name", "lr2", "--set", "LR=0.2", "--every", "0.1")  # 1.1, helped
        self.af("run", "--name", "lr9", "--set", "LR=0.9", "--every", "0.1")  # 1.6, hurt
        rows = json.loads(self.af("knowledge", "setting", "LR", "--json"))
        self.assertEqual([(r["from"], r["to"], r["times"]) for r in rows], [("0.1", "0.2", 1), ("0.2", "0.9", 1)])
        self.assertAlmostEqual(rows[0]["mean_effect"], -0.1)
        summary = json.loads(self.af("knowledge", "settings", "cpu", "--json"))
        self.assertEqual((summary[0]["key"], summary[0]["helped"], summary[0]["hurt"]), ("LR", 1, 1))
        self.assertIn("knowledge setting LR", self.af("trace"))       # the read is logged

    def test_busy_node_refuses_a_second_run(self):
        (self.root / "train.py").write_text("import time\ntime.sleep(30)\nprint('val_bpb: 1.0')\n")
        self.af("start", "--name", "long")
        try:
            with self.assertRaises(SystemExit) as e:
                self.af("start", "--name", "second")
            self.assertIn("busy with long", str(e.exception.code))
        finally:
            self.af("stop", "long")

    def test_failed_run_keeps_its_cause(self):
        (self.root / "train.py").write_text("print('step 1')\nimport no_such_package_here\n")
        with self.assertRaises(SystemExit):   # a failed run exits non-zero
            self.af("run", "--name", "bad", "--every", "0.1")
        tail = self.db().execute("SELECT log_tail FROM runs WHERE name='bad'").fetchone()[0]
        self.assertIn("CAUSE: ModuleNotFoundError", tail)
        self.assertIn("HINT: a Python package is missing", tail)

    def test_feedback_active_and_inactive(self):
        self.af("feedback", "add", "keep", "the", "batch", "fixed")
        self.af("feedback", "add", "try FP8", "--node", "local")
        self.af("feedback", "off", "1")
        self.assertNotIn("batch", self.af("feedback", "active"))
        self.assertIn("try FP8", self.af("feedback", "active"))
        rows = json.loads(self.af("feedback", "--json"))
        self.assertEqual([(r["id"], r["active"], r["node"]) for r in rows], [(2, 1, "local"), (1, 0, None)])

    def test_sql_is_read_only(self):
        with self.assertRaises(SystemExit) as e:
            self.af("sql", "DELETE FROM runs")
        self.assertIn("read-only", str(e.exception.code))

    def test_agent_session_is_recorded(self):
        # a fake `claude`: keeps the briefing it was given, reads memory, and runs one experiment
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        fake = bin_dir / "claude"
        fake.write_text(FAKE_AGENT.replace("PYTHON", sys.executable))
        fake.chmod(0o755)
        self.af("feedback", "add", "Keep DEPTH at 4")
        package_root = str(Path(__file__).resolve().parents[1])
        env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "PYTHONPATH": package_root}
        with mock.patch.dict(os.environ, env), self.assertRaises(SystemExit) as e:
            self.af("claude", "--goal", "Get val_bpb below 1.2")     # `af claude` is `af research claude`
        self.assertEqual(e.exception.code, 0)
        con = self.db()
        self.assertEqual(con.execute("SELECT agent, agent_version, goal, exit_code FROM sessions").fetchone(),
                         ("claude-code", "9.9.9 (fake)", "Get val_bpb below 1.2", 0))
        self.assertEqual(con.execute("SELECT session, author FROM runs WHERE name='s1'").fetchone(),
                         (1, "claude-code"))
        self.assertEqual(con.execute("SELECT who, command FROM memory_log WHERE session=1").fetchall(),
                         [("claude-code", "q best")])
        briefing = (self.root / "briefing.txt").read_text()
        self.assertIn("Get val_bpb below 1.2", briefing)
        self.assertIn("Keep DEPTH at 4", briefing)                   # active human feedback reaches the agent
        self.assertIn("claude-code", self.af("sessions"))

    def test_compare_runs_side_by_side(self):
        self.af("run", "--name", "a", "--every", "0.1")
        self.af("run", "--name", "b", "--set", "LR=0.3", "--every", "0.1")
        out = self.af("compare", "a", "b")
        self.assertIn("a ", out.splitlines()[0])
        self.assertRegex(out, r"val_bpb \*\s+1\.200000\s+1\b")     # the score row: a 1.2, b 1.0
        self.assertRegex(out, r"steps\s+100\s+100")

    def test_migrate_start_ports_a_copy_with_an_agent(self):
        d = self.root / "profiles" / "gpu"
        d.mkdir(parents=True)
        (d / "train.py").write_text("LR = 0.1\ndevice = 'cuda' if False else 'cpu'\nprint('val_bpb: 1.5')\n")
        (d / "profile.json").write_text(json.dumps({"metric": "val_bpb", "platforms": ["cuda"]}))
        cfg = json.loads((self.root / "af.json").read_text())
        cfg["profile"] = "gpu"
        cfg["execution_nodes"]["local"]["type"] = "neuron"
        (self.root / "af.json").write_text(json.dumps(cfg))
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "codex").write_text(FAKE_AGENT.replace("PYTHON", sys.executable))
        (bin_dir / "codex").chmod(0o755)
        env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
               "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
        with mock.patch.dict(os.environ, env), self.assertRaises(SystemExit) as e:
            self.af("migrate", "start", "codex")
        self.assertEqual(e.exception.code, 0)
        self.assertTrue((self.root / "profiles/gpu-neuron/train.py").exists())     # the original is untouched
        con = self.db()
        self.assertEqual(con.execute("SELECT agent, profile FROM sessions").fetchone(), ("codex", "gpu-neuron"))
        self.assertEqual(con.execute("SELECT profile, session FROM runs WHERE name='s1'").fetchone(),
                         ("gpu-neuron", 1))
        briefing = (self.root / "briefing.txt").read_text()
        self.assertIn("Port the training profile gpu-neuron", briefing)
        self.assertIn("hard-coded CUDA device: device = 'cuda' if False else 'cpu'", briefing)

    def test_wait_rides_out_a_lost_connection(self):
        from autonomousfrontier import cli
        from autonomousfrontier.nodes import ConnectionLost
        self.af("run", "--name", "a", "--detach")
        real, calls = cli.collect, {"n": 0}

        def flaky(p, con, run):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionLost("client_loop: send disconnect: Broken pipe")
            return real(p, con, run)
        err = io.StringIO()
        with mock.patch.object(cli, "collect", flaky), contextlib.redirect_stderr(err):
            self.af("wait", "a", "--every", "0.1")
        self.assertIn("keeps running there", err.getvalue())
        self.assertEqual(self.db().execute("SELECT status FROM runs WHERE name='a'").fetchone()[0], "done")

    def test_table_of_knowledge(self):
        self.af("run", "--name", "a", "--every", "0.1")                          # LR 0.1: 1.2
        self.af("run", "--name", "b", "--set", "LR=0.3", "--every", "0.1")       # parent a: 1.0, helped
        self.af("run", "--name", "c", "--set", "LR=0.5", "--every", "0.1")       # parent b: 1.2, hurt
        self.af("knowledge", "distill", "mine", "--noise", "0.01")
        table = json.loads((self.root / "knowledge/mine/table.json").read_text())
        lr = next(e for e in table["settings"] if e["subject"] == "LR")
        self.assertEqual((lr["n"], lr["helped"], lr["hurt"], lr["raised"]["n"]), (2, 1, 1, 2))
        self.assertNotIn("train", json.dumps(table))                             # no source code, no run names
        self.assertIn("setting LR", self.af("knowledge", "table", "--all"))
        # a table travels without the history: another workspace imports it from knowledge/
        con = self.db()
        con.execute("DELETE FROM lessons")
        con.commit()
        self.assertIn("Table of Knowledge mine", self.af("knowledge", "import", "mine"))
        self.assertEqual(self.db().execute("SELECT COUNT(*) FROM lessons WHERE subject='LR'").fetchone()[0], 1)

    def test_seed_reruns_calibrate_the_table(self):
        from autonomousfrontier import db as afdb, distill
        db_path = self.root / "h.db"
        con = sqlite3.connect(db_path)
        con.executescript(afdb.SCHEMA)
        runs = [("best", None, 1.000), ("s1", "best", 1.004), ("s2", "best", 1.004), ("s3", "best", 1.005),
                ("up", "best", 1.002)]   # within a rerun of the lucky best: not "hurt"
        for name, parent, m in runs:
            con.execute("INSERT INTO runs (name, parent, node_type, status, metric, metric_name) VALUES "
                        "(?,?,'neuron','done',?,'bpb')", (name, parent, m))
        params = {"best": {"SEED": 42, "LR": 1.0}, "s1": {"SEED": 43, "LR": 1.0}, "s2": {"SEED": 44, "LR": 1.0},
                  "s3": {"SEED": 45, "LR": 1.0}, "up": {"SEED": 42, "LR": 2.0}}
        for run, kv in params.items():
            for k, v in kv.items():
                con.execute("INSERT INTO params VALUES (?,?,?,?)", (run, k, repr(v), v))
        con.commit()
        con.close()
        t = distill.distill(db_path, platform="neuron", profile=None, noise=0.0005)
        self.assertAlmostEqual(t["rerun_offset"], 0.004)
        lr = next(e for e in t["settings"] if e["subject"] == "LR")
        self.assertEqual((lr["helped"], lr["hurt"], lr["neutral"]), (0, 0, 1))
        self.assertNotIn("SEED", [e["subject"] for e in t["settings"]])

    def test_new_workspace_starts_with_knowledge_and_keeps_lessons(self):
        out = self.af("init", str(self.root / "fresh"))
        self.assertIn("neuron-trn2 (", out)                                 # shipped knowledge, loaded by init
        os.chdir(self.root / "fresh")
        self.assertIn("Learned from:", self.af("knowledge", "table", "neuron"))
        self.af("lesson", "add", "Keep the LR in a device tensor on Neuron", "--platform", "neuron")
        self.assertIn("device tensor", self.af("knowledge", "table", "neuron"))   # every agent sees it
        self.assertIn("device tensor", self.af("lesson"))
        bare = self.af("init", str(self.root / "bare"), "--no-knowledge")
        self.assertNotIn("knowledge:", bare)

    def test_run_warns_when_settings_drift_from_the_parent(self):
        self.af("run", "--name", "a", "--every", "0.1")
        (self.root / "train.py").write_text(TRAIN.replace("LR = 0.1", "LR = 0.5"))  # edited, not via --set
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.af("run", "--name", "b", "--parent", "a", "--set", "DEPTH=5", "--every", "0.1")
        self.assertIn("LR 0.1 -> 0.5", err.getvalue())
        self.assertNotIn("DEPTH", err.getvalue())                        # what was asked for is not a surprise

    def test_knowledge_server_pull_and_share(self):
        import threading
        import urllib.error
        import urllib.request
        from autonomousfrontier import knowledge_server
        self.af("run", "--name", "a", "--every", "0.1")
        self.af("run", "--name", "b", "--set", "LR=0.3", "--every", "0.1")
        self.af("knowledge", "distill", "mine", "--noise", "0.01")
        srv = knowledge_server.serve(self.root / "knowledge", "127.0.0.1", 0, "s3cret")
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            with self.assertRaises(urllib.error.HTTPError) as e:              # the token is required
                urllib.request.urlopen(f"{url}/tables")
            self.assertEqual(e.exception.code, 401)

            def rpc(method, params=None):
                body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode()
                req = urllib.request.Request(f"{url}/mcp", data=body, headers={
                    "Authorization": "Bearer s3cret", "Content-Type": "application/json"})
                return json.loads(urllib.request.urlopen(req).read())["result"]
            self.assertEqual(rpc("initialize")["serverInfo"]["name"], "autonomousfrontier-knowledge")
            listed = rpc("tools/call", {"name": "list_tables", "arguments": {}})["content"][0]["text"]
            self.assertIn('"mine"', listed)
            found = rpc("tools/call", {"name": "search", "arguments": {"query": "LR"}})["content"][0]["text"]
            self.assertIn("[mine] LR", found)
            con = self.db()
            con.execute("DELETE FROM lessons")
            con.commit()
            self.assertIn("pulled mine", self.af("knowledge", "pull", "mine", "--url", url, "--token", "s3cret"))
            self.assertEqual(self.db().execute("SELECT COUNT(*) FROM lessons WHERE subject='LR'").fetchone()[0], 1)
            self.assertIn("received mine for review",
                          self.af("knowledge", "share", "mine", "--to", url, "--token", "s3cret"))
            self.assertEqual(len(list((self.root / "knowledge" / "_submissions").glob("*-mine/table.json"))), 1)
            self.assertNotIn("_submissions", rpc("tools/call", {"name": "list_tables", "arguments": {}})["content"][0]["text"])
        finally:
            srv.shutdown()

    def test_mcp_server(self):
        # an MCP client (here: a test speaking JSON-RPC over stdio) starts a run and waits for it
        import subprocess
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
        proc = subprocess.Popen([sys.executable, "-m", "autonomousfrontier", "mcp", "--workspace", str(self.root)],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)

        def rpc(i, method, params=None):
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}}) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())["result"]

        init = rpc(1, "initialize", {"protocolVersion": "2025-06-18", "clientInfo": {"name": "claude-desktop"}})
        self.assertEqual(init["serverInfo"]["name"], "autonomousfrontier")
        names = [t["name"] for t in rpc(2, "tools/list")["tools"]]
        self.assertIn("start_run", names)
        self.assertIn("knowledge_table", names)
        started = rpc(3, "tools/call", {"name": "start_run", "arguments": {"message": "via MCP", "settings": ["LR=0.3"]}})
        self.assertIn("started", started["content"][0]["text"])
        run = started["content"][0]["text"].split()[0]
        done = rpc(4, "tools/call", {"name": "wait_run", "arguments": {"run": run, "max_minutes": 1}})
        self.assertNotIn("still running", done["content"][0]["text"])
        best = rpc(5, "tools/call", {"name": "ask_memory", "arguments": {"question": "best"}})
        self.assertIn(run, best["content"][0]["text"])
        proc.stdin.close()
        proc.wait(timeout=30)
        proc.stdout.close()
        con = self.db()
        self.assertEqual(con.execute("SELECT agent FROM sessions").fetchone()[0], "mcp:claude-desktop")
        self.assertEqual(con.execute("SELECT session, metric FROM runs WHERE name=?", (run,)).fetchone(), (1, 1.0))
        self.assertIsNotNone(con.execute("SELECT ended_at FROM sessions").fetchone()[0])


class MigrateTests(unittest.TestCase):
    def test_docstrings_are_not_code(self):
        from autonomousfrontier import migrate
        found = migrate.scan('"""Trains on device cuda with NCCL and a GradScaler.\n"""\nx = x.cuda()\n')
        self.assertEqual([f.line for f in found], [3])

    def test_baseline_needs_no_migration(self):
        from autonomousfrontier import migrate
        base = Path(migrate.__file__).parent / "templates/profiles/aws-baseline/train.py"
        found = migrate.scan(base.read_text())
        self.assertTrue(found)                                   # it does use CUDA ...
        self.assertTrue(all(f.guarded for f in found))           # ... always behind a device check

    def test_cuda_only_code_is_found(self):
        from autonomousfrontier import migrate
        found = migrate.scan("import torch, triton\nfrom flash_attn import f\nx = x.cuda()\n"
                             "if device.type == 'cuda':\n    torch.cuda.synchronize()\n"
                             "torch.backends.cudnn.benchmark = True  # comment .cuda()\n"
                             "m = torch.compile(m, mode='max-autotune-no-cudagraphs')\n"
                             "dtype = bf16 if torch.cuda.is_bf16_supported() else fp32\n"
                             "if device_type == 'neuron':\n    dist.init_process_group('neuron')\n"
                             "else:\n    dist.init_process_group('nccl')\n")
        self.assertEqual([(f.line, f.rule, f.severity, f.guarded) for f in found],
                         [(1, "triton", "blocker", False), (2, "flash-attn", "blocker", False),
                          (3, "device-cuda", "change", False), (5, "cuda-sync", "change", True),
                          (6, "cudnn", "check", False), (7, "inductor", "change", False),
                          (8, "cuda-device-api", "change", False), (12, "nccl", "change", True)])


FAKE_AGENT = '''#!PYTHON
import subprocess, sys
if sys.argv[1:] == ["--version"]:
    print("9.9.9 (fake)")
    sys.exit(0)
open("briefing.txt", "w").write(sys.argv[-1])
af = [sys.executable, "-m", "autonomousfrontier"]
subprocess.run(af + ["q", "best"], check=True, capture_output=True)
subprocess.run(af + ["run", "--name", "s1", "--every", "0.1", "-m", "agent's first run"], check=True,
               capture_output=True)
'''


if __name__ == "__main__":
    unittest.main()
