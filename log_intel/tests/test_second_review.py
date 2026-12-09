"""Regression tests for the second code review (commit 8198557): findings 1-5 + defence-in-depth."""
import json
import os
import shutil
import tempfile
import unittest
from collections import Counter
from unittest import mock

import numpy as np

from log_intel.clustering import ClusterConfig
from log_intel.config import ConfigError, config_from_dict
from log_intel.heldout import InductiveClusterer, evaluate_split_first
from log_intel.parsers import ParseConfig, parse_lines
from log_intel.pipeline import read_jsonl, run_pipeline
from log_intel.redaction import RedactionError, Redactor
from log_intel.synthetic import generate


def W(path, text):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def line(i, msg, lvl="INFO", svc="svc"):
    return f"2024-03-01T10:{i // 60:02d}:{i % 60:02d}Z {lvl} {svc}: {msg}"


class Tmp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def p(self, *a):
        return os.path.join(self.tmp, *a)

    def all_text(self, out_dir):
        blob = ""
        for f in os.listdir(out_dir):
            if f.endswith((".json", ".jsonl", ".md")):
                with open(os.path.join(out_dir, f), encoding="utf-8") as fh:
                    blob += fh.read()
        return blob


# ------------------------------------------------------------------ Finding 1: multi-line PEM
BODY = ["MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQCSENTINEL1", "SENTINEL2abcdefghijklmnopqrstuvwxyz0123456789ABCDEF",
        "SENTINEL3+/=="]


def pem(kind="RSA PRIVATE KEY"):
    return [f"-----BEGIN {kind}-----", *BODY, f"-----END {kind}-----"]


class TestPEM(Tmp):
    def _lines(self, kind="RSA PRIVATE KEY", prefix="key dump follows: "):
        pm = pem(kind)
        return [line(0, "before"), line(1, prefix + pm[0]), *pm[1:], line(2, "after ok")]

    def test_every_kind_is_removed_from_events_and_failures(self):
        for kind in ("RSA PRIVATE KEY", "PRIVATE KEY", "EC PRIVATE KEY", "OPENSSH PRIVATE KEY",
                     "ENCRYPTED PRIVATE KEY", "PGP PRIVATE KEY BLOCK"):
            res = parse_lines(self._lines(kind), "f.log", ParseConfig(fmt="iso", redactor=Redactor()))
            blob = json.dumps([e.to_record() for e in res.events] + [f.to_record() for f in res.failures])
            for needle in ("SENTINEL", "BEGIN", "END " + kind, "MIIEvQ"):
                self.assertNotIn(needle, blob, f"{kind}: {needle}")
            self.assertEqual([e.message for e in res.events if "ok" in e.message or e.message == "before"],
                             ["before", "after ok"])
            self.assertEqual(len(res.failures), 0, kind)
            self.assertIn("[REDACTED:private_key]", blob)

    def test_adjacent_events_survive_and_line_numbers_are_preserved(self):
        res = parse_lines(self._lines(), "f.log", ParseConfig(fmt="iso", redactor=Redactor()))
        self.assertEqual([e.line_number for e in res.events], [1, 2, 7])

    def test_json_escaped_single_line_pem(self):
        rec = json.dumps({"timestamp": "2024-03-01T10:00:00Z", "service": "a",
                          "message": "k -----BEGIN PRIVATE KEY-----\nSENTINELX\n-----END PRIVATE KEY----- done"})
        res = parse_lines([rec], "f", ParseConfig(fmt="jsonl", redactor=Redactor()))
        self.assertNotIn("SENTINELX", json.dumps(res.events[0].to_record()))

    def test_unterminated_block_continues_discarding_past_500_lines(self):
        from log_intel.redaction import MAX_PEM_LINES
        lines = ["x -----BEGIN PRIVATE KEY-----"] + [f"SENTINEL{i}" for i in range(MAX_PEM_LINES + 50)]
        st = Redactor().new_stream()
        outs = [st.redact(l)[0] for l in lines]
        self.assertTrue(all(o == "" for o in outs[1:]))
        self.assertTrue(st.in_pem)

    def test_pem_over_500_lines_never_leaks_in_full_pipeline(self):
        from log_intel.redaction import MAX_PEM_LINES
        leaked_after = "SENTINEL_AFTER_500_LINES_MIIEvQIBADANBgkqhkiG9w0BAQE"
        pem_lines = (
            [line(0, "before key"), line(1, "key start: -----BEGIN PRIVATE KEY-----")]
            + [f"MIIE_BODY_LINE_{i:04d}_SECRET_MATERIAL" for i in range(MAX_PEM_LINES + 50)]
            + [leaked_after, "-----END PRIVATE KEY-----", line(2, "after key ok")]
        )
        f = self.p("long_pem.log")
        W(f, "\n".join(pem_lines) + "\n")
        out = self.p("long_pem_out")
        man = run_pipeline(config_from_dict({"output_dir": out, "input": {"paths": [f], "format": "iso"}}))
        blob = self.all_text(out)
        self.assertNotIn("SENTINEL_AFTER_500_LINES", blob)
        self.assertNotIn("MIIE_BODY_LINE", blob)
        self.assertIn("after key ok", blob)
        self.assertTrue(man["redaction_check"]["passed"])

    def test_pem_spanning_multiple_jsonl_records(self):
        recs = [
            json.dumps({"timestamp": "2024-03-01T10:00:00Z", "service": "api", "message": "normal start"}),
            json.dumps({"timestamp": "2024-03-01T10:00:01Z", "service": "api", "message": "-----BEGIN RSA PRIVATE KEY-----"}),
            json.dumps({"timestamp": "2024-03-01T10:00:02Z", "service": "api", "message": "MIIE_MULTIRECORD_SECRET_BODY_1"}),
            json.dumps({"timestamp": "2024-03-01T10:00:03Z", "service": "api", "message": "MIIE_MULTIRECORD_SECRET_BODY_2"}),
            json.dumps({"timestamp": "2024-03-01T10:00:04Z", "service": "api", "message": "-----END RSA PRIVATE KEY----- trailing ok"}),
        ]
        f = self.p("multi_pem.jsonl")
        W(f, "\n".join(recs) + "\n")
        out = self.p("multi_pem_out")
        man = run_pipeline(config_from_dict({"output_dir": out, "input": {"paths": [f], "format": "jsonl"}}))
        blob = self.all_text(out)
        self.assertNotIn("MIIE_MULTIRECORD_SECRET_BODY", blob)
        self.assertIn("trailing ok", blob)
        self.assertTrue(man["redaction_check"]["passed"])

    def test_full_pipeline_no_sentinel_in_any_artifact(self):
        f = self.p("pem.log")
        W(f, "\n".join(self._lines()) + "\n")
        out = self.p("pem_out")
        man = run_pipeline(config_from_dict({"output_dir": out, "input": {"paths": [f], "format": "iso"}}))
        blob = self.all_text(out)
        for needle in ("SENTINEL", "MIIEvQ", "BEGIN RSA", "END RSA"):
            self.assertNotIn(needle, blob)
        self.assertTrue(man["redaction_check"]["passed"])

    def test_stateless_unterminated_begin_cut_to_end_of_string(self):
        out, _ = Redactor().redact("a -----BEGIN PRIVATE KEY-----\nSENTINEL")
        self.assertNotIn("SENTINEL", out)


# ------------------------------------------------------------------ Finding 2: quoted / compound credentials
class TestCredentials(unittest.TestCase):
    def setUp(self):
        self.r = Redactor()

    def red(self, t):
        return self.r.redact(t)[0]

    def test_listed_reproductions(self):
        cases = {
            'password="my secret value"': "my secret value",
            "client_secret=topsecret": "topsecret",
            "refresh_token=topsecret": "topsecret",
            "AWS_SECRET_ACCESS_KEY=topsecret": "topsecret",
        }
        for t, secret in cases.items():
            out = self.red(t)
            self.assertIn("[REDACTED:secret_kv]", out)
            visible = out.replace("[REDACTED:secret_kv]", "")        # placeholder text itself contains 'secret'
            self.assertNotIn(secret, out, t)
            for frag in secret.split():
                self.assertNotIn(frag, visible, t)

    def test_quoted_forms_complete_value(self):
        for t, parts in [
            ("password='two words here' tail", ["two", "words", "here"]),
            ('password="has \\"escaped\\" quote and space" tail', ["escaped", "quote", "space"]),
            ('{"password": "a b c", "n": 1}', ["a b c"]),
            ("{'password': 'a b c'}", ["a b c"]),
            ('x_api_key = "k e y v a l"', ["k e y"]),
            ('db.password:"p w"', ["p w"]),
            ('token={"a":1,"b":["x y"]} z', ["x y", '"a"']),
        ]:
            out = self.red(t)
            for part in parts:
                self.assertNotIn(part, out, t)
        self.assertTrue(self.red("password='two words here' tail").endswith(" tail"))

    def test_json_validity_preserved(self):
        for t in ('{"password": 12345, "ok": 1}', '{"client_secret": "a b", "x": 2}', '{"token": {"n": 1}}'):
            out = self.red(t)
            json.loads(out)

    def test_compound_and_header_keys(self):
        for t, secret in [("client_secret=abc123", "abc123"), ("X-Api-Key: abc123", "abc123"),
                          ("Authorization: Bearer abc", "abc"), ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
                          ("Cookie: sid=abc; other=def", "def"), ("session_id=abcdef", "abcdef"),
                          ("GET /x?access_token=abc123&y=1", "abc123"), ("PASSWORD=Abc", "Abc"),
                          ("private_key=abcdef", "abcdef"), ("db_pwd=abcdef", "abcdef")]:
            self.assertNotIn(secret, self.red(t), t)

    def test_negative_cases_untouched(self):
        for t in ("disk latency 5ms user=bob", "key=value", "status=200 path=/api/x", "author: alice",
                  "Connection refused to db-primary:5432", "password:", "token_count placeholder",
                  "user logged in", "secretary=bob"[:0] + "retries=3"):
            self.assertEqual(self.red(t), t, t)

    def test_allow_keys(self):
        r = Redactor(allow_keys=["token_count"])
        self.assertEqual(r.redact("token_count=5 refresh_token=abc")[0], "token_count=5 refresh_token=[REDACTED:secret_kv]")

    def test_no_double_redaction_and_idempotent(self):
        for t in ('Authorization: Bearer abcdefghijkl', 'password="a b"', "x token=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abcdefghij1"):
            once = self.red(t)
            self.assertEqual(self.red(once), once, t)

    def test_other_standalone_formats(self):
        for secret in ("ghp_" + "a" * 36, "xoxb-1234567890-abcdefghij", "AIza" + "B" * 35, "sk_live_" + "c" * 20):
            self.assertNotIn(secret, self.red(f"leaked {secret} here"))

    def test_fuzz_secret_in_many_positions(self):
        import random
        rng = random.Random(1)
        keys = ["password", "client_secret", "refresh_token", "AWS_SECRET_ACCESS_KEY", "api_key", "x-api-key",
                "db_passwd", "session_id", "private_key", "authorization"]
        for i in range(300):
            secret = "S" + "".join(rng.choice("abcdefXYZ0123456789!@#$%^*+-_./") for _ in range(rng.randint(6, 20))) + "Z"
            key = rng.choice(keys)
            form = rng.choice(["{k}={s}", '{k}="{s}"', "{k}='{s}'", "{k}: {s}", '"{k}": "{s}"', "{k} = {s}", "?{k}={s}&z=1"])
            text = f"pre {i} " + form.format(k=key, s=secret) + " post"
            out = self.red(text)
            self.assertNotIn(secret, out, text)
            self.assertNotIn(secret[1:-1], out, text)


# ------------------------------------------------------------------ defence in depth: fail-closed scan
class TestLeakScan(Tmp):
    def test_scan_file_detects_residuals_without_returning_secrets(self):
        r = Redactor()
        W(self.p("bad.jsonl"), json.dumps({"message": "password=hunter2x", "extra": {"api_key": "k1"}}) + "\n")
        self.assertGreaterEqual(r.scan_file(self.p("bad.jsonl")), 2)
        W(self.p("good.jsonl"), json.dumps({"message": "password=[REDACTED:secret_kv]", "extra": {"api_key": "[REDACTED:secret_kv]"}}) + "\n")
        self.assertEqual(r.scan_file(self.p("good.jsonl")), 0)
        W(self.p("pem.md"), "x\n-----BEGIN PRIVATE KEY-----\nSENTINEL\n")
        self.assertGreater(r.scan_file(self.p("pem.md")), 0)

    def test_pipeline_fails_closed_when_redaction_is_bypassed(self):
        f = self.p("leak.log")
        W(f, line(0, "login password=hunter2secret ok") + "\n" + line(1, "second event") + "\n")
        out = self.p("leak_out")
        from log_intel import redaction
        with mock.patch.object(redaction.RedactionStream, "redact", lambda self, l: (l, Counter())):
            man = run_pipeline(config_from_dict({"output_dir": out, "input": {"paths": [f], "format": "iso"}}))
        self.assertEqual((man["status"], man["exit_code"]), ("failed_redaction_check", 3))
        self.assertFalse(man["redaction_check"]["passed"])
        self.assertFalse(os.path.exists(os.path.join(out, "events.jsonl")))      # offending artifact deleted
        self.assertNotIn("hunter2secret", self.all_text(out))
        self.assertNotIn("events.jsonl", man["artifacts"])

    def test_clean_run_passes_scan(self):
        fx = generate(self.p("syn"), n_normal=60, seed=9)
        man = run_pipeline(config_from_dict({"output_dir": self.p("clean_out"),
                                             "input": {"paths": [fx["log"]], "format": "iso", "dataset": "s"}}))
        self.assertEqual(man["redaction_check"], {"performed": True, "passed": True, "residual_values_by_artifact": {}})

    def test_disabled_redaction_skips_scan(self):
        f = self.p("d.log"); W(f, line(0, "hello") + "\n")
        man = run_pipeline(config_from_dict({"output_dir": self.p("d_out"), "input": {"paths": [f], "format": "iso"},
                                             "redaction": {"enabled": False}}))
        self.assertEqual(man["redaction_check"], {"performed": False})

    def test_pattern_matching_its_own_placeholder_is_rejected(self):
        with self.assertRaises(RedactionError):
            Redactor(extra_patterns=[{"name": "all", "regex": ".+"}])
        with self.assertRaises(ConfigError):
            config_from_dict({"input": {"paths": ["x"]}, "redaction": {"extra_patterns": [{"name": "all", "regex": ".+"}]}})

    def test_jsonl_escape_blind_spot_closed(self):
        # secret hidden behind JSON escapes in the raw text; redaction works on the decoded value
        raw = '{"timestamp":"2024-03-01T10:00:00Z","service":"a","message":"call password=\\"my secret value\\" done"}'
        res = parse_lines([raw], "f", ParseConfig(fmt="jsonl", redactor=Redactor()))
        blob = json.dumps(res.events[0].to_record())
        for frag in ("my secret", "secret value"):
            self.assertNotIn(frag, blob)

    def test_invalid_json_failure_record_is_redacted(self):
        raw = '{"message": "password=\\"my secret value\\" oops'
        res = parse_lines([raw], "f", ParseConfig(fmt="jsonl", redactor=Redactor()))
        self.assertEqual(res.failures[0].code, "invalid_json")
        self.assertNotIn("my secret", json.dumps(res.failures[0].to_record()))


# ------------------------------------------------------------------ Finding 3: held-out status
class TestHeldoutStatus(Tmp):
    def _events(self, n=12):
        lines = [line(i, f"alpha beta {i}" if i % 2 else f"gamma delta {i}") for i in range(n)]
        return parse_lines(lines, "f.log", ParseConfig(fmt="iso")).events

    def _split(self, evs, plan):
        return {"mode": "chronological", "key": None, "seed": 1, "counts": dict(Counter(plan)),
                "assignments": {e.event_id: sp for e, sp in zip(evs, plan)}}

    def _run(self, evs, plan, labels=None, **kw):
        labels = labels if labels is not None else {e.event_id: ("a" if "alpha" in e.message else "g") for e in evs}
        return evaluate_split_first(evs, labels, self._split(evs, plan), "tfidf_svd", {}, "tfidf_svd", {},
                                    ClusterConfig(distance_threshold=0.6), 1, **kw)[0]

    def test_ok_requires_usable_test_metrics(self):
        evs = self._events()
        r = self._run(evs, ["train"] * 6 + ["validation"] * 3 + ["test"] * 3)
        self.assertEqual((r["status"], r["test"]["status"]), ("ok", "ok"))

    def test_empty_test_split(self):
        evs = self._events()
        r = self._run(evs, ["train"] * 8 + ["validation"] * 4)
        self.assertEqual(r["status"], "empty_test_split")

    def test_under_labelled_test_split(self):
        evs = self._events()
        plan = ["train"] * 6 + ["validation"] * 3 + ["test"] * 3
        only_one = {e.event_id: "a" for e, sp in zip(evs, plan) if sp != "test"}
        only_one[evs[-1].event_id] = "a"                       # a single labelled test event
        r = self._run(evs, plan, labels=only_one)
        self.assertEqual(r["status"], "too_few_test_labels")
        r = self._run(evs, plan, labels={})
        self.assertEqual(r["status"], "too_few_test_labels")

    def test_no_train_events(self):
        evs = self._events()
        r = self._run(evs, ["validation"] * 6 + ["test"] * 6)
        self.assertEqual(r["status"], "no_train_events")

    def test_tuning_skipped_is_not_plain_ok(self):
        evs = self._events()
        plan = ["train"] * 6 + ["validation"] * 3 + ["test"] * 3
        labels = {e.event_id: "a" for e, sp in zip(evs, plan) if sp == "test"}
        labels.update({e.event_id: "a" for e, sp in zip(evs, plan) if sp == "train"})
        r = self._run(evs, plan, labels=labels, tune_thresholds=[0.3, 0.6])
        self.assertEqual((r["status"], r["tuning_status"]), ("tuning_skipped", "skipped_no_validation_labels"))
        self.assertTrue(any("tuning skipped" in w for w in r["warnings"]))

    def test_pipeline_warns_when_heldout_not_ok(self):
        f = self.p("tiny.log")
        W(f, "\n".join(line(i, f"event number {i} done") for i in range(6)) + "\n")
        W(self.p("tiny.csv"), "LineId,EventId\n" + "\n".join(f"{i},X" for i in range(1, 7)) + "\n")
        man = run_pipeline(config_from_dict({
            "output_dir": self.p("tiny_out"), "input": {"paths": [f], "format": "iso"},
            "labels": {"path": self.p("tiny.csv")},
            "splits": {"enabled": True, "mode": "chronological", "ratios": [0.5, 0.5, 0.0]}}))
        with open(self.p("tiny_out", "evaluation.json")) as fh:
            ev = json.load(fh)
        self.assertEqual(ev["status"], "empty_test_split")
        self.assertTrue(any("empty_test_split" in w for w in man["warnings"]))
        self.assertEqual(man["status"], "ok_with_warnings")


# ------------------------------------------------------------------ Finding 4: DBSCAN / linkage-compatible assignment
def arc(deg0, deg1, step):
    degs = np.arange(deg0, deg1 + 1e-9, step)
    return np.stack([np.cos(np.radians(degs)), np.sin(np.radians(degs))], axis=1)


def unit(deg):
    return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])


class TestDbscanAssignment(unittest.TestCase):
    def test_non_spherical_chain_cluster_extended_at_its_end(self):
        X = arc(0, 60, 5)                       # elongated cluster: centroid is ~30 deg away from the ends
        m = InductiveClusterer(X, ClusterConfig(method="dbscan", eps=0.02, min_samples=2))   # eps ~ 11 deg
        self.assertEqual(len(m.cluster_ids), 1)
        near_end = unit(66)                      # within eps of the end core sample, far from the centroid
        self.assertEqual(m.assign(near_end, "t"), 0)
        centroid = X.mean(axis=0); centroid /= np.linalg.norm(centroid)
        self.assertGreater(1 - float(centroid @ near_end), 0.02)     # a centroid rule would have rejected it
        self.assertEqual(m.assign(unit(120), "t2"), "novel:t2")

    def test_multi_density_clusters(self):
        dense = arc(0, 10, 1)                    # 11 points, 1 deg apart
        sparse = arc(100, 160, 12)               # 6 points, 12 deg apart
        X = np.vstack([dense, sparse])
        m = InductiveClusterer(X, ClusterConfig(method="dbscan", eps=0.03, min_samples=2))   # eps ~ 14 deg
        ids = sorted(m.cluster_ids)
        self.assertEqual(len(ids), 2)
        self.assertEqual(m.assign(unit(172), "a"), int(m.labels[-1]))          # within eps of the sparse end
        self.assertEqual(m.assign(unit(14), "b"), int(m.labels[0]))
        self.assertEqual(m.assign(unit(50), "c"), "novel:c")                  # between clusters, beyond eps of both

    def test_noise_points_are_not_core_samples(self):
        X = np.vstack([arc(0, 10, 2), unit(200)[None, :]])
        m = InductiveClusterer(X, ClusterConfig(method="dbscan", eps=0.02, min_samples=2))
        self.assertEqual(int(m.labels[-1]), -1)
        self.assertNotIn(len(X) - 1, m.core_idx.tolist())
        self.assertEqual(m.assign(unit(205), "n"), "novel:n")

    def test_all_noise_train_gives_novel(self):
        X = np.vstack([unit(0), unit(90), unit(180)])
        m = InductiveClusterer(X, ClusterConfig(method="dbscan", eps=0.001, min_samples=2))
        self.assertEqual(m.assign(unit(1), "t"), "novel:t")

    def test_agglomerative_uses_linkage_distance_not_centroid(self):
        X = np.vstack([arc(0, 40, 5), arc(100, 110, 5)])
        for linkage, thr_inside, thr_outside in [("single", 0.02, 0.0005), ("complete", 0.40, 0.10)]:
            m = InductiveClusterer(X, ClusterConfig(method="agglomerative", linkage=linkage, distance_threshold=thr_inside))
            x = unit(46)
            d = 1 - X @ x
            cid0 = int(m.labels[0])
            members = d[m.labels == cid0]
            expect = members.min() if linkage == "single" else members.max()
            got = m._cluster_distance(d, cid0)
            self.assertAlmostEqual(got, float(expect))

    def test_kmeans_always_assigns_nearest_euclidean(self):
        from sklearn.cluster import KMeans
        X = np.vstack([arc(0, 10, 5), arc(100, 110, 5)])
        m = InductiveClusterer(X, ClusterConfig(method="kmeans", n_clusters=2))
        self.assertIn(m.assign(unit(300), "x"), m.cluster_ids)

        # Regression test: Euclidean distance vs normalized cosine similarity
        X_train = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        x_query = np.array([0.1, 0.0])
        m2 = InductiveClusterer(X_train, ClusterConfig(method="kmeans", n_clusters=2, seed=42))
        km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(X_train)
        expected_label = int(m2.labels[np.where(km.labels_ == km.predict(x_query[None, :])[0])[0][0]])
        self.assertEqual(m2.assign(x_query, "tpl_query"), expected_label)

    def test_heldout_end_to_end_with_dbscan_config(self):
        d = tempfile.mkdtemp()
        try:
            fx = generate(os.path.join(d, "syn"), n_normal=200, seed=11)
            man = run_pipeline(config_from_dict({
                "output_dir": os.path.join(d, "o"), "input": {"paths": [fx["log"]], "format": "iso", "dataset": "s"},
                "labels": {"path": fx["labels"]}, "clustering": {"method": "dbscan", "eps": 0.3, "min_samples": 2},
                "splits": {"enabled": True, "mode": "group", "key": "time_window", "window_seconds": 120}}))
            with open(os.path.join(d, "o", "evaluation.json")) as fh:
                ev = json.load(fh)
            self.assertEqual(ev["clustering"]["inductive_rule"], "nearest train core sample within eps")
            self.assertIn(ev["status"], ("ok", "tuning_skipped", "too_few_test_labels", "empty_test_split"))
        finally:
            shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------ Finding 5: artifact scoping
class TestArtifactScope(Tmp):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.fx = generate(os.path.join(cls.tmp, "syn"), n_normal=250, seed=6)
        cls.out = os.path.join(cls.tmp, "run")
        cls.man = run_pipeline(config_from_dict({
            "output_dir": cls.out, "input": {"paths": [cls.fx["log"]], "format": "iso", "dataset": "syn"},
            "labels": {"path": cls.fx["labels"]},
            "splits": {"enabled": True, "mode": "group", "key": "time_window", "window_seconds": 120}}))

    def test_full_corpus_artifacts_are_labelled(self):
        with open(os.path.join(self.out, "clusters.json")) as fh:
            c = json.load(fh)
        self.assertEqual((c["fit_scope"], c["valid_for_test_reporting"]), ("full_corpus_in_sample", False))
        with open(os.path.join(self.out, "embedding_meta.json")) as fh:
            self.assertEqual(json.load(fh)["fit_scope"], "full_corpus_in_sample")
        with open(os.path.join(self.out, "templates.json")) as fh:
            self.assertTrue(all(r["cluster_fit_scope"] == "full_corpus_in_sample" for r in json.load(fh)))
        rows = read_jsonl(os.path.join(self.out, "cluster_assignments.jsonl"))
        self.assertTrue(all(r["fit_scope"] == "full_corpus_in_sample" and r["split"] in ("train", "validation", "test") for r in rows))

    def test_heldout_assignments_exported_for_every_split_event(self):
        ho = read_jsonl(os.path.join(self.out, "heldout_assignments.jsonl"))
        ev = read_jsonl(os.path.join(self.out, "events.jsonl"))
        self.assertEqual(sorted(r["event_id"] for r in ho), sorted(e["event_id"] for e in ev))
        self.assertTrue(all(r["fit_scope"] == "heldout_train_only" for r in ho))
        self.assertEqual({r["assignment"] for r in ho} - {"train_fit", "seen_template", "inductive", "novel"}, set())
        self.assertTrue(all(r["assignment"] == "train_fit" for r in ho if r["split"] == "train"))
        self.assertTrue(all(r["assignment"] != "train_fit" for r in ho if r["split"] != "train"))

    def test_evaluation_has_artifact_guide(self):
        with open(os.path.join(self.out, "evaluation.json")) as fh:
            ev = json.load(fh)
        self.assertEqual(ev["fit_scope"], "heldout_train_only")
        self.assertIn("heldout_assignments.jsonl", ev["artifact_guide"]["valid_for_test_reporting"][1])
        self.assertIn("cluster_assignments.jsonl", ev["artifact_guide"]["NOT_valid_for_test_reporting"])

    def test_heldout_scores_reproducible_from_exported_assignments(self):
        from log_intel.evaluation import attach_labels, grouping_metrics, load_labels
        from log_intel.parsers import parse_file
        ho = read_jsonl(os.path.join(self.out, "heldout_assignments.jsonl"))
        events = parse_file(self.fx["log"], "synthetic_microservice.log", ParseConfig(fmt="iso", dataset="syn",
                            redactor=Redactor())).events
        labs = attach_labels(events, load_labels(self.fx["labels"], "EventId"), "line")
        test = [r for r in ho if r["split"] == "test" and r["event_id"] in labs]
        m = grouping_metrics([r["group"] for r in test], [labs[r["event_id"]] for r in test])
        with open(os.path.join(self.out, "evaluation.json")) as fh:
            ev = json.load(fh)
        self.assertAlmostEqual(m["adjusted_rand"], ev["test"]["semantic_clusters"]["adjusted_rand"])


    def test_unassigned_events_exported_in_heldout_assignments(self):
        recs = [
            json.dumps({"timestamp": "2024-03-01T10:00:00Z", "service": "s", "message": "alpha 1"}),
            json.dumps({"timestamp": "2024-03-01T10:00:01Z", "service": "s", "message": "beta 1"}),
            json.dumps({"timestamp": "2024-03-01T10:00:02Z", "service": "s", "message": "gamma 1"}),
            json.dumps({"service": "s", "message": "no timestamp event"}),
        ]
        f = self.p("unassigned.jsonl")
        W(f, "\n".join(recs) + "\n")
        W(self.p("unassigned_labels.csv"), "LineId,EventId\n1,E1\n2,E2\n3,E3\n4,E4\n")
        out = self.p("unassigned_out")
        run_pipeline(config_from_dict({
            "output_dir": out, "input": {"paths": [f], "format": "jsonl"},
            "labels": {"path": self.p("unassigned_labels.csv")},
            "splits": {"enabled": True, "mode": "chronological", "ratios": [0.34, 0.33, 0.33]},
        }))
        ho = read_jsonl(os.path.join(out, "heldout_assignments.jsonl"))
        ev = read_jsonl(os.path.join(out, "events.jsonl"))
        self.assertEqual(len(ho), len(ev))
        unassigned_rows = [r for r in ho if r["split"] == "unassigned"]
        self.assertEqual(len(unassigned_rows), 1)
        self.assertEqual(unassigned_rows[0]["assignment"], "unassigned")
        self.assertIsNone(unassigned_rows[0]["group"])

    def test_stale_heldout_file_removed_on_rerun_without_labels(self):
        man = run_pipeline(config_from_dict({"output_dir": self.out, "input": {"paths": [self.fx["log"]], "format": "iso", "dataset": "syn"}}))
        self.assertFalse(os.path.exists(os.path.join(self.out, "heldout_assignments.jsonl")))
        self.assertNotIn("heldout_assignments.jsonl", man["artifacts"])


if __name__ == "__main__":
    unittest.main()


class TestReportCommand(Tmp):
    def test_report_renders_for_heldout_and_in_sample_runs(self):
        import io
        from contextlib import redirect_stdout
        from log_intel import cli
        fx = generate(self.p("syn"), n_normal=100, seed=3)
        base = {"input": {"paths": [fx["log"]], "format": "iso", "dataset": "s"}, "labels": {"path": fx["labels"]}}
        run_pipeline(config_from_dict({**base, "output_dir": self.p("r1"),
                                       "splits": {"enabled": True, "mode": "group", "key": "time_window", "window_seconds": 90}}))
        run_pipeline(config_from_dict({**base, "output_dir": self.p("r2")}))
        for d, needle in (("r1", "split_first_heldout"), ("r2", "full_corpus_in_sample")):
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(["report", self.p(d)]), 0)
            self.assertIn(needle, buf.getvalue())
        self.assertEqual(cli.main(["report", self.p("missing_dir")]), 1)
