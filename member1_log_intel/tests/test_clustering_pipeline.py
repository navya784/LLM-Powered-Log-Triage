import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import yaml

from log_intel import manifest as mf
from log_intel.clustering import ClusterConfig, cluster_embeddings, summarize_clusters
from log_intel.config import ConfigError, config_from_dict, load_config
from log_intel.embeddings import EmbeddingError, TfidfSvdEmbedder, make_embedder
from log_intel.evaluation import evaluate_grouping, grouping_metrics
from log_intel.parsers import ParseConfig, parse_lines
from log_intel.pipeline import read_jsonl, run_pipeline
from log_intel.schema import LogEvent
from log_intel.splits import split_events, verify_no_group_leakage
from log_intel.synthetic import generate

TEMPLATES = ["Connection refused to db-primary:<NUM>", "Unable to connect to database db-primary",
             "Cache hit for key user:<NUM>", "Cache miss for key sku:<NUM>", "Health check passed",
             "Disk I/O latency <DUR> exceeds threshold <DUR>"]


class TestEmbeddingsClustering(unittest.TestCase):
    def test_deterministic_embeddings(self):
        a = TfidfSvdEmbedder(n_components=4, seed=1).fit_encode(TEMPLATES)
        b = TfidfSvdEmbedder(n_components=4, seed=1).fit_encode(TEMPLATES)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0)

    def test_empty_and_single(self):
        e = TfidfSvdEmbedder()
        self.assertEqual(e.fit_encode([]).shape[0], 0)
        X = e.fit_encode(["only one template"])
        self.assertEqual(cluster_embeddings(X, ClusterConfig()).tolist(), [0])
        self.assertEqual(cluster_embeddings(np.zeros((0, 3)), ClusterConfig()).tolist(), [])

    def test_unembeddable_text_raises(self):
        with self.assertRaises(EmbeddingError):
            TfidfSvdEmbedder().fit_encode(["<NUM> <NUM>", "<ID>"])

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            cluster_embeddings(np.array([[1.0, 0.0], [np.nan, 1.0]]), ClusterConfig())

    def test_clustering_groups_similar_and_is_stable(self):
        X = TfidfSvdEmbedder(n_components=4, seed=3).fit_encode(TEMPLATES)
        cfg = ClusterConfig(method="agglomerative", distance_threshold=0.7)
        l1, l2 = cluster_embeddings(X, cfg), cluster_embeddings(X, cfg)
        self.assertEqual(l1.tolist(), l2.tolist())
        self.assertEqual(l1[0], 0)                       # relabelled by first appearance
        self.assertEqual(l1[2], l1[3])                   # the two cache templates

    def test_kmeans_and_dbscan_noise(self):
        X = np.array([[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [-1.0, -1.0]])
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        km = cluster_embeddings(X, ClusterConfig(method="kmeans", n_clusters=2))
        self.assertEqual(len(set(km.tolist())), 2)
        db = cluster_embeddings(X, ClusterConfig(method="dbscan", eps=0.05, min_samples=2))
        self.assertEqual(db.tolist(), [0, 0, -1, -1])

    def test_bad_cluster_config(self):
        with self.assertRaises(ValueError):
            ClusterConfig(method="kmeans").validate()
        with self.assertRaises(ValueError):
            ClusterConfig(method="magic").validate()

    def test_summary_flags(self):
        X = np.eye(3)
        rows = [{"template_id": f"t{i}", "template": f"T{i}", "count": i + 1} for i in range(3)]
        s = summarize_clusters(rows, np.array([0, 0, -1]), X)
        by = {c["cluster_id"]: c for c in s}
        self.assertTrue(by[-1]["is_noise"])
        self.assertEqual(by[0]["n_events"], 3)

    def test_unknown_embedder(self):
        with self.assertRaises(ValueError):
            make_embedder("nope")


class TestEvaluation(unittest.TestCase):
    def test_perfect_and_degenerate(self):
        m = grouping_metrics([0, 0, 1, 1], ["a", "a", "b", "b"])
        self.assertAlmostEqual(m["adjusted_rand"], 1.0)
        self.assertEqual(m["purity"], 1.0)
        self.assertIsNone(grouping_metrics([0], ["a"])["adjusted_rand"])

    def test_no_labels(self):
        lines = ["2024-03-01T10:00:00Z INFO a: x 1"]
        evs = parse_lines(lines, "f", ParseConfig(fmt="iso")).events
        r = evaluate_grouping(evs, {evs[0].event_id: 0}, {})
        self.assertEqual(r["status"], "no_labeled_events")


class TestSplits(unittest.TestCase):
    def _events(self):
        lines = [f"2024-03-01T10:{m:02d}:{s:02d}Z INFO a: m{m} [trace=t{m // 3}]" for m in range(40) for s in (0, 30)]
        return parse_lines(lines, "f", ParseConfig(fmt="iso")).events

    def test_group_split_no_leakage_and_deterministic(self):
        evs = self._events()
        a = split_events(evs, "group", "time_window", seed=5, window_seconds=120)
        b = split_events(evs, "group", "time_window", seed=5, window_seconds=120)
        self.assertEqual(a, b)
        self.assertEqual(verify_no_group_leakage(evs, a, "time_window", 120), [])
        self.assertEqual(sum(a["counts"].values()), len(evs))

    def test_chronological(self):
        evs = self._events()
        s = split_events(evs, "chronological", ratios=(0.5, 0.25, 0.25))
        order = [s["assignments"][e.event_id] for e in sorted(evs, key=lambda e: e.timestamp_iso)]
        self.assertEqual(order, sorted(order, key=["train", "validation", "test"].index))

    def test_bad_ratios(self):
        with self.assertRaises(ValueError):
            split_events(self._events(), ratios=(0.5, 0.5, 0.5))

    def test_events_without_timestamps_unassigned_in_chronological(self):
        evs = parse_lines(['{"message":"a"}', '{"message":"b"}'], "f", ParseConfig(fmt="jsonl")).events
        self.assertEqual(split_events(evs, "chronological")["counts"], {"unassigned": 2})


class TestConfig(unittest.TestCase):
    def test_validation_errors(self):
        for bad in ({}, {"input": {"paths": ["x"]}, "bogus": 1},
                    {"input": {"paths": ["x"]}, "parsing": {"naive_timestamp_policy": "maybe"}},
                    {"input": {"paths": ["x"]}, "parsing": {"default_timezone": "Mars/Base"}},
                    {"input": {"paths": ["x"]}, "dedupe": {"policy": "x"}},
                    {"input": {"paths": ["x"]}, "clustering": {"method": "kmeans"}}):
            with self.assertRaises(ConfigError, msg=str(bad)):
                config_from_dict(bad)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.fx = generate(os.path.join(cls.tmp, "syn"), n_normal=150, seed=3)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _cfg(self, out, **over):
        d = {"output_dir": os.path.join(self.tmp, out), "input": {"paths": [self.fx["log"]], "format": "iso", "dataset": "syn"},
             "labels": {"path": self.fx["labels"], "label_column": "EventId"},
             "splits": {"enabled": True, "mode": "group", "key": "trace_id"},
             "embedding": {"type": "tfidf_svd", "params": {"n_components": 16}}}
        d.update(over)
        return config_from_dict(d)

    def test_end_to_end_artifacts_and_contract(self):
        man = run_pipeline(self._cfg("r1"))
        out = os.path.join(self.tmp, "r1")
        for f in ("events.jsonl", "parse_failures.jsonl", "parse_report.json", "templates.json", "clusters.json",
                  "cluster_assignments.jsonl", "template_embeddings.npy", "embedding_meta.json",
                  "evaluation.json", "splits.json", "dataset_card.md", "manifest.json"):
            self.assertTrue(os.path.isfile(os.path.join(out, f)), f)
        events = [LogEvent.from_record(r) for r in read_jsonl(os.path.join(out, "events.jsonl"))]
        self.assertEqual(len(events), man["counts"]["events"])
        self.assertEqual(len({e.event_id for e in events}), len(events))
        assigns = read_jsonl(os.path.join(out, "cluster_assignments.jsonl"))
        self.assertEqual({a["event_id"] for a in assigns}, {e.event_id for e in events})
        fails = read_jsonl(os.path.join(out, "parse_failures.jsonl"))
        self.assertEqual(sorted(f["code"] for f in fails), ["missing_message", "no_match"])
        with open(os.path.join(out, "evaluation.json")) as fh:
            ev = json.load(fh)
        self.assertEqual((ev["status"], ev["protocol"]), ("ok", "split_first_heldout"))
        self.assertFalse(ev["labels_used_for_fitting"])
        self.assertEqual(ev["exploratory_full_corpus_in_sample"]["protocol"], "full_corpus_in_sample")
        self.assertIn("test", ev)
        # sanity bound only (regression guard), NOT a quality claim: lexical TF-IDF merges some paraphrased families
        full = ev["exploratory_full_corpus_in_sample"]
        self.assertGreater(full["semantic_clusters"]["homogeneity"], 0.7)
        self.assertLess(full["semantic_clusters"]["n_predicted_groups"], full["template_identity_baseline"]["n_predicted_groups"])
        self.assertEqual(man["exit_code"], 0)

    def test_deterministic_rerun(self):
        a = run_pipeline(self._cfg("ra"))
        b = run_pipeline(self._cfg("rb"))
        self.assertEqual(a["artifacts"], b["artifacts"])
        self.assertEqual(a["run_id"], b["run_id"])

    def test_manifest_verify_and_tamper(self):
        run_pipeline(self._cfg("rv"))
        mpath = os.path.join(self.tmp, "rv", "manifest.json")
        self.assertTrue(mf.verify_manifest(mpath)["ok"])
        with open(os.path.join(self.tmp, "rv", "events.jsonl"), "a") as fh:
            fh.write("tamper\n")
        res = mf.verify_manifest(mpath)
        self.assertFalse(res["ok"])
        self.assertTrue(any("hash mismatch" in e for e in res["errors"]))

    def test_manifest_path_escape_and_malformed(self):
        d = os.path.join(self.tmp, "esc"); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "manifest.json")
        json.dump({"artifacts": {"../../etc/passwd": "0", "/etc/passwd": "0"}}, open(p, "w"))
        res = mf.verify_manifest(p)
        self.assertFalse(res["ok"])
        self.assertEqual(sum("escapes" in e for e in res["errors"]), 2)
        open(p, "w").write("{not json")
        self.assertFalse(mf.verify_manifest(p)["ok"])
        json.dump([1], open(p, "w"))
        self.assertFalse(mf.verify_manifest(p)["ok"])

    def test_empty_input(self):
        empty = os.path.join(self.tmp, "empty.log"); open(empty, "w").close()
        cfg = config_from_dict({"output_dir": os.path.join(self.tmp, "re"), "input": {"paths": [empty], "format": "iso"}})
        man = run_pipeline(cfg)
        self.assertEqual((man["status"], man["exit_code"], man["counts"]["events"]), ("empty_input", 2, 0))

    def test_all_garbage_input_reports_failures(self):
        g = os.path.join(self.tmp, "garbage.log")
        open(g, "w").write("nonsense\nmore nonsense\n")
        cfg = config_from_dict({"output_dir": os.path.join(self.tmp, "rg"), "input": {"paths": [g], "format": "iso"}})
        man = run_pipeline(cfg)
        self.assertEqual((man["status"], man["counts"]["parse_failures"]), ("empty_input", 2))

    def test_missing_input_file(self):
        with self.assertRaises(ConfigError):
            run_pipeline(self._cfg("rx", input={"paths": [os.path.join(self.tmp, "nope.log")]}))

    def test_embedding_failure_falls_back_and_is_recorded(self):
        cfg = self._cfg("rf", embedding={"type": "sentence_transformer",
                                         "params": {"model_name": "/nonexistent/model"}, "fallback": "tfidf_svd"})
        man = run_pipeline(cfg)
        self.assertTrue(man["embedding"]["fallback_used"])
        self.assertTrue(any("fell back" in w for w in man["warnings"]))

    def test_embedding_failure_without_fallback_raises(self):
        cfg = self._cfg("rn", embedding={"type": "sentence_transformer",
                                         "params": {"model_name": "/nonexistent/model"}, "fallback": None})
        with self.assertRaises(EmbeddingError):
            run_pipeline(cfg)

    def test_naive_timestamps_flagged_in_warnings(self):
        h = os.path.join(self.tmp, "h.log")
        open(h, "w").write("081109 203615 148 INFO dfs.X: Received block blk_1 of size 5\n"
                           "081109 203616 148 INFO dfs.X: Received block blk_2 of size 6\n")
        cfg = config_from_dict({"output_dir": os.path.join(self.tmp, "rh"), "input": {"paths": [h], "format": "auto", "dataset": "h"}})
        man = run_pipeline(cfg)
        self.assertEqual(man["counts"]["templates"], 1)
        self.assertTrue(any("naive timestamps" in w for w in man["warnings"]))

    def test_cli_config_file_roundtrip(self):
        p = os.path.join(self.tmp, "c.yaml")
        yaml.safe_dump({"output_dir": os.path.join(self.tmp, "rc"), "input": {"paths": [self.fx["log"]]}}, open(p, "w"))
        cfg = load_config(p, {"seed": 11})
        self.assertEqual(cfg.seed, 11)


if __name__ == "__main__":
    unittest.main()
