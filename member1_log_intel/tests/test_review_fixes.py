"""Regression tests for the code-review findings B01-B06 and R01-R04."""
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

from log_intel import cli
from log_intel.config import ConfigError, config_from_dict
from log_intel.embeddings import TfidfSvdEmbedder
from log_intel.evaluation import LabelError, attach_labels, grouping_metrics, load_labels
from log_intel.heldout import evaluate_split_first
from log_intel.clustering import ClusterConfig
from log_intel.parsers import ParseConfig, parse_file, parse_lines
from log_intel.pipeline import KNOWN_ARTIFACTS, read_jsonl, run_pipeline
from log_intel.redaction import Redactor
from log_intel.schema import LogEvent, SchemaError
from log_intel.splits import split_events
from log_intel.synthetic import generate


def W(path, text, mode="w"):
    with open(path, mode, encoding="utf-8", newline="") as fh:
        fh.write(text)


def line(ts, svc, msg, lvl="INFO"):
    return f"{ts} {lvl} {svc}: {msg}"


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def p(self, *parts):
        return os.path.join(self.tmp, *parts)

    def cfg(self, **kw):
        d = {"input": {"format": "iso", "dataset": "t"}}
        d.update(kw)
        return config_from_dict(d)


# ------------------------------------------------------------------ B01
class TestB01LabelJoin(Base):
    def _two_files(self):
        a, b = self.p("a.log"), self.p("b.log")
        W(a, line("2024-03-01T10:00:00Z", "s", "alpha 1") + "\n" + line("2024-03-01T10:00:01Z", "s", "alpha 2") + "\n")
        W(b, line("2024-03-01T11:00:00Z", "s", "beta 1") + "\n")
        return a, b

    def test_line_only_labels_rejected_for_multiple_files(self):
        a, b = self._two_files()
        W(self.p("l.csv"), "LineId,EventId\n1,X\n")
        evs = parse_lines(open(a).read().splitlines(), "a.log", ParseConfig(fmt="iso")).events + \
            parse_lines(open(b).read().splitlines(), "b.log", ParseConfig(fmt="iso")).events
        with self.assertRaises(LabelError):
            attach_labels(evs, load_labels(self.p("l.csv"), "EventId"), "line")

    def test_file_line_join_labels_only_own_file(self):
        a, b = self._two_files()
        W(self.p("l2.csv"), "File,LineId,EventId\na.log,1,X\n")
        evs = parse_lines(open(a).read().splitlines(), "a.log", ParseConfig(fmt="iso")).events + \
            parse_lines(open(b).read().splitlines(), "b.log", ParseConfig(fmt="iso")).events
        got = attach_labels(evs, load_labels(self.p("l2.csv"), "EventId", "LineId", None, "File"), "file_line")
        self.assertEqual(len(got), 1)                         # NOT 2 (the pre-fix bug)
        self.assertEqual([e.source_file for e in evs if e.event_id in got], ["a.log"])

    def test_event_id_join(self):
        a, _ = self._two_files()
        evs = parse_lines(open(a).read().splitlines(), "a.log", ParseConfig(fmt="iso")).events
        W(self.p("l3.csv"), f"event_id,EventId\n{evs[1].event_id},Y\n")
        got = attach_labels(evs, load_labels(self.p("l3.csv"), "EventId", None, "event_id"), "event_id")
        self.assertEqual(got, {evs[1].event_id: "Y"})

    def test_config_rejects_ambiguous_multi_file_labels(self):
        a, b = self._two_files()
        with self.assertRaises(ConfigError):
            self.cfg(output_dir=self.p("o"), input={"paths": [a, b], "format": "iso"}, labels={"path": self.p("l.csv")})
        self.cfg(output_dir=self.p("o"), input={"paths": [a, b], "format": "iso"},
                 labels={"path": self.p("l2.csv"), "file_column": "File"})

    def test_pipeline_multi_file_label_coverage(self):
        a, b = self._two_files()
        W(self.p("l2.csv"), "File,LineId,EventId\na.log,1,X\n")
        man = run_pipeline(self.cfg(output_dir=self.p("o_b01"), input={"paths": [a, b], "format": "iso", "dataset": "t"},
                                    labels={"path": self.p("l2.csv"), "file_column": "File"}))
        with open(self.p("o_b01", "evaluation.json")) as fh:
            ev = json.load(fh)
        self.assertEqual(ev["n_events_labeled"], 1)
        self.assertEqual(ev["label_join"], "file_line")
        self.assertEqual(man["counts"]["events"], 3)

    def test_conflicting_duplicate_labels_rejected(self):
        W(self.p("dup.csv"), "LineId,EventId\n1,X\n1,Y\n")
        with self.assertRaises(LabelError):
            load_labels(self.p("dup.csv"), "EventId")
        W(self.p("bad.csv"), "LineId,EventId\nabc,X\n")
        with self.assertRaises(LabelError):
            load_labels(self.p("bad.csv"), "EventId")


# ------------------------------------------------------------------ B02
class TestB02HeldOut(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.fx = generate(os.path.join(cls.tmp, "syn"), n_normal=300, seed=5)

    def _run(self, out, **kw):
        d = {"output_dir": self.p(out), "input": {"paths": [self.fx["log"]], "format": "iso", "dataset": "syn"},
             "labels": {"path": self.fx["labels"]}, "embedding": {"params": {"n_components": 16}},
             "splits": {"enabled": True, "mode": "group", "key": "time_window", "window_seconds": 120}}
        d.update(kw)
        man = run_pipeline(config_from_dict(d))
        with open(self.p(out, "evaluation.json")) as fh:
            return man, json.load(fh)

    def test_report_is_split_first_and_in_sample_block_is_labelled(self):
        _, ev = self._run("h1")
        self.assertEqual(ev["protocol"], "split_first_heldout")
        self.assertEqual(ev["embedding"]["fitted_on"], "train templates only")
        for k in ("train_in_sample", "validation", "test"):
            self.assertIn(k, ev)
        self.assertTrue(ev["train_in_sample"]["in_sample"])
        self.assertFalse(ev["test"]["in_sample"])
        self.assertIn("NOT a held-out", ev["exploratory_full_corpus_in_sample"]["warning"])
        self.assertIn("seen_template_event_fraction", ev["test"])

    def test_no_split_means_in_sample_protocol_and_warning(self):
        man, ev = self._run("h2", splits={"enabled": False})
        self.assertEqual(ev["protocol"], "full_corpus_in_sample")
        self.assertTrue(any("IN-SAMPLE" in w for w in man["warnings"]))
        self.assertEqual(man["status"], "ok_with_warnings")

    def test_tuning_uses_validation_and_reports_candidates(self):
        _, ev = self._run("h3", evaluation={"tune_thresholds": [0.3, 0.5, 0.7]})
        t = ev["tuning"]
        self.assertEqual(t["criterion"], "validation_adjusted_rand")
        self.assertIn(t["selected_distance_threshold"], (0.3, 0.5, 0.7))
        self.assertEqual(ev["clustering"]["distance_threshold"], t["selected_distance_threshold"])

    def test_tuning_requires_splits(self):
        with self.assertRaises(ConfigError):
            config_from_dict({"input": {"paths": ["x"]}, "evaluation": {"tune_thresholds": [0.5]}})

    def test_unseen_vocabulary_is_novel_not_fitted_on_test(self):
        lines = ([line(f"2024-03-01T10:00:{i:02d}Z", "a", "Connection refused to database") for i in range(10)] +
                 [line(f"2024-03-01T11:00:{i:02d}Z", "b", "Quantum flux capacitor overload") for i in range(10)])
        evs = parse_lines(lines, "f.log", ParseConfig(fmt="iso")).events
        split = {"mode": "chronological", "key": None, "seed": 1, "counts": {},
                 "assignments": {e.event_id: ("train" if i < 10 else "test") for i, e in enumerate(evs)}}
        labels = {e.event_id: ("db" if i < 10 else "alien") for i, e in enumerate(evs)}
        rep, rows = evaluate_split_first(evs, labels, split, "tfidf_svd", {}, "tfidf_svd", {},
                                         ClusterConfig(distance_threshold=0.6), 1)
        self.assertEqual({r["assignment"] for r in rows if r["split"] == "test"}, {"novel"})
        self.assertEqual(rep["test"]["novel_template_event_fraction"], 1.0)
        self.assertEqual(rep["test"]["seen_template_event_fraction"], 0.0)
        self.assertEqual(rep["validation"]["status"], "empty_split")

    def test_embedder_transform_does_not_learn_from_new_text(self):
        e = TfidfSvdEmbedder(n_components=2, seed=1).fit(["connection refused", "disk latency high", "cache hit miss"])
        z = e.transform(["zzzz qqqq"])
        np.testing.assert_array_equal(z, np.zeros_like(z))

    def test_split_counts_cover_all_events(self):
        man, _ = self._run("h4")
        with open(self.p("h4", "splits.json")) as fh:
            sp = json.load(fh)
        self.assertEqual(sum(sp["counts"].values()), man["counts"]["events"])


# ------------------------------------------------------------------ B03
class TestB03StaleArtifacts(Base):
    def test_labelled_then_unlabelled_run_leaves_no_stale_evaluation(self):
        fx = generate(self.p("syn_b03"), n_normal=80, seed=2)
        out = self.p("reuse")
        base = {"output_dir": out, "input": {"paths": [fx["log"]], "format": "iso", "dataset": "s"}}
        run_pipeline(config_from_dict({**base, "labels": {"path": fx["labels"]}}))
        self.assertTrue(os.path.isfile(os.path.join(out, "evaluation.json")))
        W(os.path.join(out, "notes.txt"), "user file")
        man = run_pipeline(config_from_dict(base))
        self.assertFalse(os.path.exists(os.path.join(out, "evaluation.json")))
        self.assertNotIn("evaluation.json", man["artifacts"])
        self.assertTrue(os.path.exists(os.path.join(out, "notes.txt")))       # only known artifacts are removed
        on_disk = {f for f in os.listdir(out) if f in KNOWN_ARTIFACTS} - {"manifest.json"}
        self.assertEqual(on_disk, set(man["artifacts"]))

    def test_empty_rerun_removes_old_cluster_files(self):
        fx = generate(self.p("syn_b03b"), n_normal=40, seed=2)
        out = self.p("reuse2")
        run_pipeline(config_from_dict({"output_dir": out, "input": {"paths": [fx["log"]], "format": "iso"}}))
        self.assertTrue(os.path.exists(os.path.join(out, "template_embeddings.npy")))
        empty = self.p("empty.log"); W(empty, "")
        run_pipeline(config_from_dict({"output_dir": out, "input": {"paths": [empty], "format": "iso"}}))
        self.assertFalse(os.path.exists(os.path.join(out, "template_embeddings.npy")))


# ------------------------------------------------------------------ B04
class TestB04Status(Base):
    def test_clean_run_is_ok(self):
        f = self.p("clean.log")
        W(f, "\n".join(line(f"2024-03-01T10:00:0{i}Z", "svc", f"request {i} done") for i in range(5)) + "\n")
        man = run_pipeline(config_from_dict({"output_dir": self.p("ok1"), "input": {"paths": [f], "format": "iso"}}))
        self.assertEqual((man["status"], man["warnings"]), ("ok", []))

    def test_embedding_fallback_sets_warning_status(self):
        f = self.p("clean2.log")
        W(f, "\n".join(line(f"2024-03-01T10:00:0{i}Z", "svc", f"request {i} done") for i in range(5)) + "\n")
        man = run_pipeline(config_from_dict({
            "output_dir": self.p("fb1"), "input": {"paths": [f], "format": "iso"},
            "embedding": {"type": "sentence_transformer", "params": {"model_name": "/nope"}, "fallback": "tfidf_svd"}}))
        self.assertTrue(man["embedding"]["fallback_used"])
        self.assertEqual(man["status"], "ok_with_warnings")

    def test_unassigned_split_events_set_warning_status(self):
        f = self.p("nots.jsonl")
        W(f, '{"message":"a 1"}\n{"message":"b 2"}\n{"message":"c 3"}\n')
        man = run_pipeline(config_from_dict({
            "output_dir": self.p("un1"), "input": {"paths": [f], "format": "jsonl"},
            "splits": {"enabled": True, "mode": "chronological"}}))
        self.assertTrue(any("could not be split" in w for w in man["warnings"]))
        self.assertEqual(man["status"], "ok_with_warnings")

    def test_empty_input_status(self):
        f = self.p("e2.log"); W(f, "")
        man = run_pipeline(config_from_dict({"output_dir": self.p("em1"), "input": {"paths": [f], "format": "iso"}}))
        self.assertEqual((man["status"], man["exit_code"]), ("empty_input", 2))


# ------------------------------------------------------------------ B05
class TestB05NumericValidation(Base):
    def _bad(self, **splits):
        with self.assertRaises(ConfigError, msg=str(splits)):
            config_from_dict({"input": {"paths": ["x"]}, "splits": {"enabled": True, **splits}})

    def test_config_rejects_bad_split_values(self):
        nan, inf = float("nan"), float("inf")
        self._bad(ratios=[nan, 0.5, 0.5])
        self._bad(ratios=[inf, 0, 0])
        self._bad(ratios=[1.5, -0.25, -0.25])
        self._bad(ratios=[0.5, 0.5])
        self._bad(ratios=[0.5, 0.25, 0.15, 0.1])
        self._bad(ratios=[True, 0, 0])
        self._bad(window_seconds=0)
        self._bad(window_seconds=-5)
        self._bad(window_seconds=True)
        self._bad(window_seconds=2.5)
        self._bad(line_block=0)
        self._bad(mode="random")
        self._bad(key="nonsense")

    def test_validated_even_when_disabled(self):
        with self.assertRaises(ConfigError):
            config_from_dict({"input": {"paths": ["x"]}, "splits": {"enabled": False, "window_seconds": 0}})

    def test_split_function_itself_rejects(self):
        evs = parse_lines([line("2024-03-01T10:00:00Z", "s", "x 1")], "f", ParseConfig(fmt="iso")).events
        for kw in ({"window_seconds": 0}, {"ratios": (float("nan"), 0.5, 0.5)}, {"line_block": 0}):
            with self.assertRaises(ValueError):
                split_events(evs, **kw)

    def test_other_numeric_config(self):
        for bad in ({"clustering": {"distance_threshold": float("nan")}},
                    {"clustering": {"method": "dbscan", "eps": float("inf")}},
                    {"parsing": {"max_failure_rate": float("nan")}},
                    {"seed": True}):
            with self.assertRaises(ConfigError, msg=str(bad)):
                config_from_dict({"input": {"paths": ["x"]}, **bad})


# ------------------------------------------------------------------ B06
def good_record():
    evs = parse_lines([line("2024-03-01T10:00:00Z", "svc", "hello 5")], "f.log", ParseConfig(fmt="iso", dataset="d")).events
    return evs[0].to_record()


class TestB06SchemaTypes(unittest.TestCase):
    def test_every_field_rejects_wrong_types_with_schemaerror(self):
        bad_values = {
            "event_id": [5, None, "evt_xyz"], "dataset": [5, None, ""], "source_file": [None, 3, ""],
            "line_number": ["1", True, 1.5, 0, None], "end_line": ["x", True, 1.5, -1],
            "timestamp_iso": [5, "2024-03-01T10:00:00+05:30", "2024-03-01T10:00:00Z", "2024-13-01T10:00:00.000000Z"],
            "timestamp_status": [None, 5, "weird"], "level": [5, None, "WARN"],
            "service": [5, None, " "], "message": [5, None, ""], "template": [5, None, ""],
            "template_id": [5, None, "tpl_zz"], "trace_id": [5, "", ["a"]], "request_id": [5, "", {}],
            "duplicate_of": [5, "evt_bad"], "raw": [5, None, ["x"]],
            "extra": ["x", [1], {1: 2}], "schema_version": [1, "abc", None, "2.0", "1"],
        }
        for field, values in bad_values.items():
            for v in values:
                rec = good_record()
                rec[field] = v
                with self.assertRaises(SchemaError, msg=f"{field}={v!r}"):
                    LogEvent.from_record(rec)

    def test_non_object_records(self):
        for rec in ([1, 2], "text", 5, None):
            with self.assertRaises(SchemaError):
                LogEvent.from_record(rec)

    def test_good_record_and_canonical_timestamp(self):
        rec = good_record()
        self.assertRegex(rec["timestamp_iso"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")
        LogEvent.from_record(rec)

    def test_cli_validate_handles_bad_json_and_unreadable_files(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "e.jsonl")
            W(p, json.dumps(good_record()) + "\n{not json\n[1,2]\n\n")
            err, out = io.StringIO(), io.StringIO()
            with redirect_stderr(err), redirect_stdout(out):
                code = cli.main(["validate", p])
            self.assertEqual(code, 1)
            self.assertIn("line 2: invalid JSON", err.getvalue())
            self.assertIn("line 3", err.getvalue())
            self.assertIn("validated 1 events, 2 invalid", out.getvalue())
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["validate", os.path.join(d, "missing.jsonl")]), 1)
            W(os.path.join(d, "bin.jsonl"), b"\xff\xfe\x00bad".decode("latin-1"))
            with open(os.path.join(d, "bin2.jsonl"), "wb") as fh:
                fh.write(b"\xff\xfe\x00\x01")
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["validate", os.path.join(d, "bin2.jsonl")]), 1)
            W(p, json.dumps(good_record()) + "\n")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["validate", p]), 0)
        finally:
            shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------ R01
class TestR01FixtureTraceIds(Base):
    def test_incident_chain_shares_one_trace_id(self):
        fx = generate(self.p("syn_r01"), n_normal=120, seed=4)
        with open(fx["incident"]) as fh:
            inc = json.load(fh)
        evs = parse_file(fx["log"], "synthetic_microservice.log", ParseConfig(fmt="iso")).events
        by_line = {e.line_number: e for e in evs}
        chain = [by_line[i["line_number"]] for i in inc["incident_events"]]
        self.assertGreaterEqual(len(chain), 10)
        self.assertEqual({e.trace_id for e in chain}, {inc["incident_trace_id"]})
        self.assertGreaterEqual(len({e.service for e in chain}), 3)        # db, payment, gateway
        normal = {e.trace_id for e in evs if e.line_number not in {i["line_number"] for i in inc["incident_events"]}}
        self.assertNotIn(inc["incident_trace_id"], normal)


# ------------------------------------------------------------------ R02
class TestR02FallbackParams(Base):
    def test_fallback_params_honoured_and_recorded(self):
        f = self.p("fbp.log")
        W(f, "\n".join(line(f"2024-03-01T10:00:0{i}Z", "svc", w) for i, w in enumerate(
            ["disk latency high", "cache miss for key", "connection refused db", "health check passed"])) + "\n")
        man = run_pipeline(config_from_dict({
            "output_dir": self.p("fbp"), "input": {"paths": [f], "format": "iso"},
            "embedding": {"type": "sentence_transformer", "params": {"model_name": "/nope"},
                          "fallback": "tfidf_svd", "fallback_params": {"n_components": 3, "ngram_max": 1}}}))
        cfgd = man["embedding"]["config"]
        self.assertEqual((man["embedding"]["fallback_used"], cfgd["n_components"], cfgd["ngram_max"]), (True, 3, 1))
        with open(self.p("fbp", "embedding_meta.json")) as fh:
            self.assertEqual(json.load(fh)["config"]["n_components"], 3)


# ------------------------------------------------------------------ R03
SECRETS = ["alice@example.com", "s3cr3tP@ss", "AKIAABCDEFGHIJKLMNOP", "abc123tokenvalueXYZ",
           "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U", "hunter2"]


class TestR03Redaction(Base):
    LINES = [
        "2024-03-01T10:00:00Z INFO auth: login ok for alice@example.com from client",
        "2024-03-01T10:00:01Z ERROR auth: failed password=s3cr3tP@ss for user bob",
        "2024-03-01T10:00:02Z INFO api: call with Authorization: Bearer abc123tokenvalueXYZ done",
        "2024-03-01T10:00:03Z WARN cloud: key AKIAABCDEFGHIJKLMNOP leaked",
        "2024-03-01T10:00:04Z INFO api: jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U ok",
        "2024-03-01T10:00:05Z INFO db: connect postgres://admin:hunter2@db-primary:5432/app",
    ]

    def test_secrets_never_reach_events(self):
        res = parse_lines(self.LINES, "f.log", ParseConfig(fmt="iso", redactor=Redactor()))
        blob = json.dumps([e.to_record() for e in res.events] + [f.to_record() for f in res.failures])
        for s in SECRETS:
            self.assertNotIn(s, blob, s)
        self.assertIn("[REDACTED:email]", res.events[0].message)
        self.assertEqual(res.stats["redacted_lines"], 6)
        self.assertGreaterEqual(res.stats["redaction:secret_kv"], 1)

    def test_event_ids_stable_and_depend_on_redacted_text(self):
        a = parse_lines(self.LINES, "f.log", ParseConfig(fmt="iso", redactor=Redactor())).events
        b = parse_lines(self.LINES, "f.log", ParseConfig(fmt="iso", redactor=Redactor())).events
        self.assertEqual([e.event_id for e in a], [e.event_id for e in b])

    def test_pipeline_artifacts_contain_no_secrets(self):
        f = self.p("sec.log"); W(f, "\n".join(self.LINES) + "\n")
        man = run_pipeline(config_from_dict({"output_dir": self.p("sec"), "input": {"paths": [f], "format": "iso"}}))
        self.assertTrue(any("redacted" in w for w in man["warnings"]))
        for name in man["artifacts"]:
            if name.endswith((".json", ".jsonl", ".md")):
                with open(self.p("sec", name), encoding="utf-8") as fh:
                    text = fh.read()
                for s in SECRETS:
                    self.assertNotIn(s, text, f"{s} leaked into {name}")

    def test_disabled_redaction_warns(self):
        f = self.p("sec2.log"); W(f, self.LINES[0] + "\n")
        man = run_pipeline(config_from_dict({"output_dir": self.p("sec2"), "input": {"paths": [f], "format": "iso"},
                                             "redaction": {"enabled": False}}))
        self.assertTrue(any("DISABLED" in w for w in man["warnings"]))
        self.assertIn("alice@example.com", open(self.p("sec2", "events.jsonl")).read())

    def test_custom_pattern_ip_option_and_bad_regex(self):
        r = Redactor(redact_ips=True, extra_patterns=[{"name": "ticket", "regex": r"TCK-\d+"}])
        out, c = r.redact("user at 10.1.2.3 opened TCK-9981")
        self.assertEqual(out, "user at [REDACTED:ip_address] opened [REDACTED:ticket]")
        with self.assertRaises(ConfigError):
            config_from_dict({"input": {"paths": ["x"]}, "redaction": {"extra_patterns": [{"name": "x", "regex": "("}]}})

    def test_json_lines_stay_valid_json_after_redaction(self):
        rec = '{"timestamp":"2024-03-01T10:00:00Z","service":"a","message":"login alice@example.com","password":"hunter2"}'
        res = parse_lines([rec], "f", ParseConfig(fmt="jsonl", redactor=Redactor()))
        self.assertEqual(len(res.events), 1)
        self.assertNotIn("hunter2", json.dumps(res.events[0].to_record()))

    def test_ordinary_hdfs_text_unchanged(self):
        hd = "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating"
        res = parse_lines([hd], "h", ParseConfig(fmt="hdfs", redactor=Redactor()))
        self.assertEqual(res.stats.get("redacted_lines", 0), 0)


# ------------------------------------------------------------------ R04
class TestR04Streaming(Base):
    def test_generator_input_and_file_match(self):
        lines = [line(f"2024-03-01T10:00:{i:02d}Z", "svc", f"event {i}") for i in range(30)]
        f = self.p("st.log"); W(f, "\r\n".join(lines) + "\r\n")
        gen = (l for l in lines)                                   # one-shot iterator, not a list
        a = parse_lines(gen, "st.log", ParseConfig(fmt="auto"))
        b = parse_file(f, "st.log", ParseConfig(fmt="auto"))
        self.assertEqual([e.event_id for e in a.events], [e.event_id for e in b.events])
        self.assertEqual(len(a.events), 30)

    def test_autodetect_buffers_only_a_sample(self):
        pulled = []

        def gen():
            for i in range(1000):
                pulled.append(i)
                yield line(f"2024-03-01T10:{i // 60:02d}:{i % 60:02d}Z", "s", f"m {i}")
        it = gen()
        from log_intel.parsers import _peek_sample
        buf, _ = _peek_sample(it, sample=50)
        self.assertEqual(len(buf), 50)
        self.assertEqual(len(pulled), 50)                         # did not slurp the whole input

    def test_decoding_replacement_counted(self):
        f = self.p("enc.log")
        with open(f, "wb") as fh:
            fh.write(b"2024-03-01T10:00:00Z INFO a: ok \xff bad byte\n")
        r = parse_file(f, "enc.log", ParseConfig(fmt="iso"))
        self.assertEqual((len(r.events), r.stats["lines_with_decoding_replacement"]), (1, 1))


# ------------------------------------------------------------------ extra metrics
class TestFalseMergeSplit(unittest.TestCase):
    def test_pair_errors(self):
        m = grouping_metrics([0, 0, 1, 1], ["a", "b", "a", "b"])
        self.assertEqual((m["false_merge_pairs"], m["false_split_pairs"]), (2, 2))
        m = grouping_metrics([0, 0, 1, 1], ["a", "a", "b", "b"])
        self.assertEqual((m["false_merge_pairs"], m["false_split_pairs"]), (0, 0))


if __name__ == "__main__":
    unittest.main()


class TestZeroVectorRobustness(unittest.TestCase):
    def test_zero_embeddings_become_singletons_not_crash(self):
        X = np.array([[1.0, 0.0], [0.99, 0.1], [0.0, 0.0], [0.0, 0.0]])
        lab = __import__("log_intel.clustering", fromlist=["x"]).cluster_embeddings(X, ClusterConfig(distance_threshold=0.5))
        self.assertEqual(lab[0], lab[1])
        self.assertEqual(len(set(lab.tolist())), 3)
        db = __import__("log_intel.clustering", fromlist=["x"]).cluster_embeddings(X, ClusterConfig(method="dbscan", eps=0.1, min_samples=2))
        self.assertEqual(db.tolist()[2:], [-1, -1])
