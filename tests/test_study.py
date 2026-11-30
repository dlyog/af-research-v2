# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Study safeguards: failed baselines, duration-based scoring, and launch budgets."""
import importlib.util
import ast
import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from autonomousfrontier import db
from study.session import agent_options, full_results, require_fresh, session_env
from study.full30.audit_sources import audit
from study.knowledge.build_reference import fix_startup_predictor
from study.full30.summarize_seeds import summarize
from study.full30.archive_sources import read_archive, write_archive


class StudyTests(unittest.TestCase):
    def test_source_archive_preserves_multiline_payload_and_detects_corruption(self):
        text = '# Original attribution\nmessage = "a,b and café"\n# Container-looking payload\n'
        sha = hashlib.sha256(text.encode()).hexdigest()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sources.csv"
            write_archive(path, {sha: text})
            self.assertEqual(read_archive(path), {sha: text})
            path.write_text(path.read_text().replace("café", "changed"))
            with self.assertRaisesRegex(ValueError, "payload hash mismatch"):
                read_archive(path)

    def test_seed_summary_excludes_unverified_and_different_version_runs(self):
        anchor = dict(workspace="source", full_run="r003", status="scored", full_score=1.0,
                      hypothesis="H3", node="dgx-gb10", profile="aws-baseline", agent="codex",
                      condition="knowledge (Codex)", evidence="single full run; no seed reruns")
        rerun = dict(anchor, workspace="rerun", full_score=1.2,
                     evidence="verified initialization-seed rerun of source/r003; "
                              "torch initialization seed 42->43; other RNG constants fixed")
        unverified = dict(rerun, workspace="edited", full_score=0.1,
                          evidence="requested initialization-seed rerun; source protocol not yet verified")
        different_version = dict(anchor, workspace="other-version", full_score=0.2)
        summary = summarize([anchor, rerun, unverified, different_version])
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["n"], 2)
        self.assertEqual(summary[0]["initialization_seeds"], "42;43")
        self.assertAlmostEqual(summary[0]["mean_bpb"], 1.1)
        self.assertAlmostEqual(summary[0]["sample_sd_bpb"], 0.2 / 2**0.5)
        with self.assertRaisesRegex(ValueError, "duplicate initialization"):
            summarize([anchor, rerun, dict(rerun, workspace="duplicate")])
        with self.assertRaisesRegex(ValueError, "incompatible seed anchor"):
            summarize([anchor, dict(rerun, node="aws-trn2")])

    def test_reference_predictors_ignore_cold_start_outliers(self):
        repo = Path(__file__).resolve().parents[1]
        for platform in ("neuron-trn2", "cuda-gb10"):
            text = (repo / f"autonomousfrontier/knowledge/{platform}/reference/train.py").read_text()
            self.assertEqual(fix_startup_predictor(text), text)
            main = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "main")
            guard = next(n for n in ast.walk(main) if isinstance(n, ast.If) and len(n.body) == 1
                         and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Call)
                         and isinstance(n.body[0].value.func, ast.Attribute)
                         and isinstance(n.body[0].value.func.value, ast.Name)
                         and n.body[0].value.func.value.id == "recent_step_times")
            estimate = next(n for n in ast.walk(main) if isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Name) and n.func.id == "max"
                            and isinstance(n.args[0], ast.Subscript)
                            and isinstance(n.args[0].value, ast.Name)
                            and n.args[0].value.id == "recent_step_times")
            update = compile(ast.fix_missing_locations(ast.Module(body=[guard], type_ignores=[])), "predictor", "exec")
            predict = compile(ast.fix_missing_locations(ast.Expression(body=estimate)), "predictor", "eval")
            state = {"recent_step_times": [], "TRAIN_STARTUP_STEPS_EXCLUDED": 5}
            self.assertEqual(eval(predict, state), 0)
            for step, seconds in enumerate([400, 80, 30, 70, 40, .4]):
                state.update(step=step, dt=seconds)
                exec(update, state)
            self.assertEqual(state["recent_step_times"], [.4])
            self.assertLess(eval(predict, state) + 10, 180)
        with self.assertRaisesRegex(ValueError, "predictor changed"):
            fix_startup_predictor("different reference")

    def test_seed_rerun_copies_only_a_matching_scored_full_script(self):
        path = Path(__file__).resolve().parents[1] / "study/full30/run.py"
        spec = importlib.util.spec_from_file_location("seed_driver_test", path)
        driver = importlib.util.module_from_spec(spec)
        with mock.patch.object(sys, "argv", [str(path)]):
            spec.loader.exec_module(driver)
        with tempfile.TemporaryDirectory() as root:
            original, fresh = Path(root) / "original", Path(root) / "fresh"
            original.mkdir()
            (fresh / "profiles/aws-baseline").mkdir(parents=True)
            text = "SEED = 42\nTIME_BUDGET = 1800\ntorch.manual_seed(SEED)\n"
            recorded = hashlib.sha256(text.encode()).hexdigest()[:16]
            con = db.connect(original / "af.db")
            with con:
                con.execute("INSERT INTO sources VALUES(?,?)", (recorded, text))
                con.execute("INSERT INTO runs(name,status,metric,profile,node,source_sha) "
                            "VALUES('r003','done',0.9,'aws-baseline','aws-trn2',?)", (recorded,))
                con.execute("INSERT INTO params VALUES('r003','TIME_BUDGET','1800',1800)")
            con.close()
            before = (original / "af.db").read_bytes()
            with mock.patch.object(driver, "WS", fresh), \
                    mock.patch.object(driver.ARGS, "seed_from", str(original)), \
                    mock.patch.object(driver.ARGS, "seed_run", "r003"), \
                    mock.patch.object(driver.ARGS, "seed", 43):
                driver.seed_script()
                self.assertEqual((fresh / "profiles/aws-baseline/train.py").read_text(), text)
                driver.write_goal()
                self.assertIn("--set SEED=43", (fresh / "goal.md").read_text())
                self.assertEqual((original / "af.db").read_bytes(), before)
                expected = driver.source.apply_settings(text, {"SEED": "43"})
                con = db.connect(fresh / "af.db")
                with con:
                    con.execute("INSERT INTO sources VALUES(?,?)", (driver.source.sha(expected), expected))
                    con.execute("INSERT INTO runs(name,status,metric,source_sha,session) "
                                "VALUES('r002','done',0.91,?,1)", (driver.source.sha(expected),))
                    con.execute("INSERT INTO params VALUES('r002','TIME_BUDGET','1800',1800)")
                con.close()
                self.assertTrue(driver.verify_seed_run())
                with sqlite3.connect(fresh / "af.db") as con:
                    con.execute("UPDATE sources SET text=text || '# extra model edit'")
                self.assertFalse(driver.verify_seed_run())
                with mock.patch.object(driver.ARGS, "seed", 42):
                    with self.assertRaisesRegex(SystemExit, "different"):
                        driver.seed_script()
                with mock.patch.object(driver, "NODE_NAME", "dgx-gb10"):
                    with self.assertRaisesRegex(SystemExit, "same profile and node"):
                        driver.seed_script()
                with sqlite3.connect(original / "af.db") as con:
                    con.execute("UPDATE sources SET text='SEED = 42\nTIME_BUDGET = 1800\n# corrupted'")
                with self.assertRaisesRegex(SystemExit, "recorded hash"):
                    driver.seed_script()

    def test_literal_control_seed_changes_only_the_initializer(self):
        path = Path(__file__).resolve().parents[1] / "study/full30/run.py"
        spec = importlib.util.spec_from_file_location("literal_seed_driver_test", path)
        driver = importlib.util.module_from_spec(spec)
        with mock.patch.object(sys, "argv", [str(path)]):
            spec.loader.exec_module(driver)
        text = "TIME_BUDGET = 1800\nWIDTH = 512\ndef init_weights():\n    torch.manual_seed(42)\n    make_weights()\n"
        prepared, expected, seed, binding = driver.seed_variant(text, 43)
        self.assertEqual(prepared, text.replace("manual_seed(42)", "manual_seed(43)"))
        self.assertEqual(prepared, expected)
        self.assertEqual((seed, binding), (42, "literal"))
        with self.assertRaisesRegex(SystemExit, "different"):
            driver.seed_variant(text, 42)
        with self.assertRaisesRegex(SystemExit, "initializer"):
            driver.seed_variant(text + "torch.manual_seed(99)\n", 43)

    def test_evidence_audit_detects_corruption_without_repairing_it(self):
        with tempfile.TemporaryDirectory() as root:
            ws = Path(root) / "af-codex-trn2-test"
            profile = ws / "profiles/aws-baseline"
            profile.mkdir(parents=True)
            trusted = Path(__file__).resolve().parents[1] / "autonomousfrontier/templates/profiles/aws-baseline/prepare.py"
            (profile / "prepare.py").write_bytes(trusted.read_bytes())
            (ws / "tokenizer.zip").write_bytes(b"fake tokenizer")
            token_hash = hashlib.sha256(b"fake tokenizer").hexdigest()
            (profile / "profile.json").write_text(json.dumps({
                "tokenizer": {"file": "tokenizer.zip", "sha256": {"file": token_hash}},
                "evaluation": {"tokens": 2097152}}))
            source = "pass\n"
            recorded = hashlib.sha256(source.encode()).hexdigest()[:16]
            con = db.connect(ws / "af.db")
            with con:
                con.execute("INSERT INTO sources VALUES(?,?)", (recorded, source))
                con.execute("INSERT INTO runs(name,status,profile,source_sha) VALUES('r001','done','aws-baseline',?)", (recorded,))
            con.close()
            before = (ws / "af.db").read_bytes()
            rows, errors = audit(Path(root))
            self.assertEqual(errors, [])
            self.assertEqual(len(rows), 1)
            self.assertEqual((ws / "af.db").read_bytes(), before)
            with sqlite3.connect(ws / "af.db") as con:
                con.execute("UPDATE sources SET text='altered script'")
            (profile / "prepare.py").write_text("changed evaluator")
            (ws / "tokenizer.zip").write_bytes(b"changed tokenizer")
            before = (ws / "af.db").read_bytes()
            _, errors = audit(Path(root))
            self.assertEqual(len(errors), 3)
            self.assertEqual((ws / "af.db").read_bytes(), before)
            self.assertEqual((profile / "prepare.py").read_text(), "changed evaluator")

    def test_nanogpt_logits_adapter_preserves_logits_and_input_ids(self):
        path = Path(__file__).resolve().parents[1] / "study/migrate30/run.py"
        spec = importlib.util.spec_from_file_location("migrate_eval_test", path)
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)
        class Index:
            dtype = "int32"
            def long(self):
                converted = Index()
                converted.dtype = "int64"
                return converted
        idx, logits = Index(), object()
        def gpt(inputs, targets):
            self.assertIs(inputs, idx)
            self.assertEqual(targets.dtype, "int64")
            return logits, "discarded internal loss"
        adapter = "def forward(self, idx):\n    logits, _ = self.gpt(idx, idx)\n    return logits\n"
        namespace = {}
        exec(driver.correct_evaluation_input(adapter), namespace)
        wrapper = type("Wrapper", (), {"gpt": staticmethod(gpt)})()
        self.assertIs(namespace["forward"](wrapper, idx), logits)
        self.assertEqual(idx.dtype, "int32")

    def test_manual_dgx_goal_targets_the_right_node_and_knowledge(self):
        path = Path(__file__).resolve().parents[1] / "study/full30/run.py"
        spec = importlib.util.spec_from_file_location("manual_driver_test", path)
        driver = importlib.util.module_from_spec(spec)
        with mock.patch.object(sys, "argv", [str(path), "dgx", "--agent", "codex", "--prepare-only"]):
            spec.loader.exec_module(driver)
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.object(driver, "WS", Path(root)):
                driver.write_goal()
            goal = (Path(root) / "goal.md").read_text()
        self.assertIn("dgx-gb10", goal)
        self.assertIn("af knowledge table cuda --all", goal)
        self.assertNotIn("aws-trn2", goal)
        self.assertIn("mostly on Trainium", goal)

    def test_nanogpt_prefetch_cannot_overwrite_saved_batch(self):
        path = Path(__file__).resolve().parents[1] / "study/migrate30/run.py"
        spec = importlib.util.spec_from_file_location("migrate_driver_test", path)
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)
        class Batch(list):
            def clone(self):
                return Batch(self)
        x, y = Batch([1]), Batch([2])
        def loader():
            yield x, y, {}
            x[0], y[0] = 3, 4
            yield x, y, {}
        adapter = "def get_batch():\n    x, y, _ = next(train_loader)\n    return x, y\n"
        namespace = {"train_loader": loader()}
        exec(driver.clone_training_batches(adapter), namespace)
        first_x, first_y = namespace["get_batch"]()
        second_x, second_y = namespace["get_batch"]()
        self.assertEqual((first_x, first_y), ([1], [2]))
        self.assertEqual((second_x, second_y), ([3], [4]))
        with self.assertRaisesRegex(ValueError, "adapter changed"):
            driver.clone_training_batches("different script")

    def test_codex_is_fresh_and_sandboxed(self):
        options = agent_options("codex")
        self.assertEqual(options[0], "exec")
        self.assertIn("--ephemeral", options)
        self.assertIn("--approve-for-me", options)
        self.assertNotIn("--sandbox", options)
        self.assertNotIn("--dangerously-bypass-approvals-and-sandbox", options)
        with mock.patch.dict("os.environ", {"AF_SESSION": "72", "AF_PROFILE": "stale", "AF_NO_MEMORY_LOG": "1"}):
            env = session_env(Path("/venv/bin"))
        self.assertNotIn("AF_SESSION", env)
        self.assertNotIn("AF_PROFILE", env)
        self.assertNotIn("AF_NO_MEMORY_LOG", env)

    def test_even_partial_workspaces_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(SystemExit, "new workspace"):
                require_fresh(Path(root))

    def test_scores_use_budget_not_check_word_in_reason(self):
        with tempfile.TemporaryDirectory() as root:
            ws = Path(root)
            con = db.connect(ws / "af.db")
            with con:
                con.execute("INSERT INTO runs(name,status,metric,session,why) VALUES('r001','done',1.3,NULL,'baseline')")
                con.execute("INSERT INTO runs(name,status,metric,session,why) VALUES('r002','done',0.1,1,'quick probe')")
                con.execute("INSERT INTO runs(name,status,metric,session,why) VALUES('r003','done',0.9,1,'check results in final evaluation')")
                con.execute("INSERT INTO params VALUES('r002','TIME_BUDGET','180',180)")
                con.execute("INSERT INTO params VALUES('r003','TIME_BUDGET','1800',1800)")
            rows, score = full_results(ws)
            self.assertEqual(len(rows), 3)
            self.assertEqual(score, 0.9)
            con.close()

    def test_missing_baseline_is_logged_without_launching_agent(self):
        path = Path(__file__).resolve().parents[1] / "study/full30/run.py"
        spec = importlib.util.spec_from_file_location("full30_driver_test", path)
        driver = importlib.util.module_from_spec(spec)
        with mock.patch.object(sys, "argv", [str(path)]):
            spec.loader.exec_module(driver)
        with tempfile.TemporaryDirectory() as root:
            ws = Path(root)
            con = db.connect(ws / "af.db")
            with con:
                con.execute("INSERT INTO runs(name,status,log_tail) VALUES('r001','failed','rsync failed')")
            con.close()
            with mock.patch.object(driver, "WS", ws), \
                    mock.patch.object(driver, "require_clean_start"), \
                    mock.patch.object(driver, "require_installed_matches_repo"), \
                    mock.patch.object(driver, "setup"), \
                    mock.patch.object(driver, "af_version", return_value="test-version"), \
                    mock.patch.object(driver, "check_clean_workspace"), \
                    mock.patch.object(driver, "wait_idle"), \
                    mock.patch.object(driver, "af"), \
                    mock.patch.object(driver, "record_result") as record, \
                    mock.patch.object(driver.subprocess, "Popen") as launch:
                self.assertEqual(driver.main(), 1)
            launch.assert_not_called()
            self.assertIsNone(record.call_args.args[1])
            self.assertIn("baseline failed", record.call_args.args[-1])


if __name__ == "__main__":
    unittest.main()
