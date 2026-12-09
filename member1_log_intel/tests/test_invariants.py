"""Cross-cutting invariants, run over several seeds and clustering methods (guards against future regressions)."""
import io
import os
import random
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from log_intel import cli, manifest as mf
from log_intel.config import config_from_dict
from log_intel.pipeline import read_jsonl, run_pipeline
from log_intel.redaction import Redactor
from log_intel.synthetic import generate

CLUSTERINGS = {
    "agglomerative": {"method": "agglomerative", "distance_threshold": 0.5},
    "dbscan": {"method": "dbscan", "eps": 0.3, "min_samples": 2},
    "kmeans": {"method": "kmeans", "n_clusters": 6},
}


class TestPipelineInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run(self, seed, name, out):
        fx = generate(os.path.join(self.tmp, f"syn{seed}"), n_normal=120, seed=seed)
        return run_pipeline(config_from_dict({
            "output_dir": os.path.join(self.tmp, out), "seed": seed,
            "input": {"paths": [fx["log"]], "format": "iso", "dataset": "inv"},
            "labels": {"path": fx["labels"]}, "clustering": CLUSTERINGS[name],
            "evaluation": {"tune_thresholds": [0.3, 0.5, 0.7]} if name == "agglomerative" else {},
            "splits": {"enabled": True, "mode": "group", "key": "time_window", "window_seconds": 90}}))

    def test_invariants(self):
        for seed in (1, 2, 3):
            for name in CLUSTERINGS:
                out = f"r_{seed}_{name}"
                man = self._run(seed, name, out)
                d = os.path.join(self.tmp, out)
                ctx = f"seed={seed} method={name}"
                events = read_jsonl(os.path.join(d, "events.jsonl"))
                ids = [e["event_id"] for e in events]
                self.assertEqual(len(ids), len(set(ids)), ctx)
                self.assertEqual(len(ids), man["counts"]["events"], ctx)
                full = read_jsonl(os.path.join(d, "cluster_assignments.jsonl"))
                self.assertEqual([r["event_id"] for r in full], ids, ctx)
                ho = read_jsonl(os.path.join(d, "heldout_assignments.jsonl"))
                self.assertEqual(sorted(r["event_id"] for r in ho), sorted(ids), ctx)
                # same template -> same group within each split-kind (assignment is a function of the template)
                by_tpl = {}
                for r in ho:
                    by_tpl.setdefault(r["template_id"], set()).add(str(r["group"]))
                self.assertTrue(all(len(v) == 1 for v in by_tpl.values()), ctx)
                # every non-train event's template group is either a train cluster id or 'novel:<tid>'
                for r in ho:
                    if r["assignment"] == "novel":
                        self.assertEqual(r["group"], "novel:" + r["template_id"], ctx)
                    self.assertTrue(r["split"] in ("train", "validation", "test"), ctx)
                # manifest integrity + redaction check + contract
                self.assertTrue(mf.verify_manifest(os.path.join(d, "manifest.json"))["ok"], ctx)
                self.assertTrue(man["redaction_check"]["passed"], ctx)
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertEqual(cli.main(["validate", os.path.join(d, "events.jsonl")]), 0, ctx)
                self.assertIn(man["status"], ("ok", "ok_with_warnings"), ctx)
                # held-out status is never 'ok' unless the test split really has metrics
                import json
                with open(os.path.join(d, "evaluation.json")) as fh:
                    ev = json.load(fh)
                if ev["status"] == "ok":
                    self.assertEqual(ev["test"]["status"], "ok", ctx)
                    self.assertIsNotNone(ev["test"]["semantic_clusters"]["adjusted_rand"], ctx)
                self.assertFalse(ev["labels_used_for_fitting"], ctx)

    def test_reruns_are_byte_identical(self):
        for name in CLUSTERINGS:
            a = self._run(4, name, f"det_a_{name}")
            b = self._run(4, name, f"det_b_{name}")
            self.assertEqual(a["artifacts"], b["artifacts"], name)


class TestRedactionProperties(unittest.TestCase):
    FRAGMENTS = ["password", "token", "=", ":", '"', "'", " ", "abc", "S3cr3t!", "{", "}", "[", "]", ",", "&", "\\",
                 "Bearer ", "BEGIN PRIVATE KEY", "-----", "@x.com", "user", "10.0.0.1", "\t", "-", "_", ".", "client_secret",
                 "eyJhbGciOiJI.eyJzdWIiOiIx.abcdefghij", "AKIAABCDEFGHIJKLMNOP", "[REDACTED:secret_kv]", "9", "é"]

    def test_idempotent_and_never_crashes_on_random_text(self):
        r = Redactor(redact_ips=True)
        rng = random.Random(7)
        for _ in range(3000):
            t = "".join(rng.choice(self.FRAGMENTS) for _ in range(rng.randint(1, 14)))
            once = r.redact(t)[0]
            self.assertEqual(r.redact(once)[0], once, repr(t))
            st = r.new_stream()
            for part in t.split("\n"):
                st.redact(part)

    def test_json_redaction_always_valid_json(self):
        import json
        r = Redactor()
        rng = random.Random(8)
        for _ in range(500):
            obj = {rng.choice(["password", "msg", "token", "n", "client_secret", "x"]):
                   rng.choice([1, 2.5, None, True, "a b c", "x=y", {"k": "v"}, ["s", 1], "password=abc d"])
                   for _ in range(rng.randint(1, 4))}
            out, _ = r.redact_json(obj)
            json.loads(json.dumps(out))


if __name__ == "__main__":
    unittest.main()
