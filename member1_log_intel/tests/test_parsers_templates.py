import json
import unittest
from log_intel.parsers import ParseConfig, ParseError, detect_format, mark_duplicates, parse_lines
from log_intel.templates import extract_template

HDFS = [
    "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating",
    "081109 203807 222 INFO dfs.DataNode$PacketResponder: Received block blk_-6952295868487656571 of size 67108864 from /10.250.19.102",
]
BGL = ["- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected"]


def P(lines, fmt="auto", **kw):
    return parse_lines(lines, "t.log", ParseConfig(dataset="t", fmt=fmt, **kw))


class TestFormats(unittest.TestCase):
    def test_hdfs(self):
        r = P(HDFS, "hdfs")
        self.assertEqual(len(r.events), 2)
        e = r.events[0]
        self.assertEqual((e.service, e.level, e.timestamp_iso, e.timestamp_status),
                         ("dfs.DataNode$PacketResponder", "INFO", "2008-11-09T20:36:15.000000Z", "assumed_tz"))
        self.assertEqual(e.extra["block_id"], "blk_38865049064139660")
        self.assertIn("<BLK>", e.template)

    def test_bgl(self):
        e = P(BGL, "bgl").events[0]
        self.assertEqual((e.service, e.level, e.extra["is_alert"]), ("KERNEL", "INFO", False))
        self.assertEqual(e.timestamp_iso, "2005-06-03T15:42:50.363779Z")

    def test_iso_with_ids(self):
        e = P(["2024-03-01T10:00:01.123Z ERROR payment-service [trace=abc123 request_id=r9]: Connection refused to db-primary:5432"], "iso").events[0]
        self.assertEqual((e.service, e.level, e.trace_id, e.request_id), ("payment-service", "ERROR", "abc123", "r9"))
        self.assertEqual(e.template, "Connection refused to db-primary:<NUM>")
        self.assertEqual(e.timestamp_status, "ok")

    def test_iso_without_service(self):
        e = P(["2024-03-01T10:00:01Z WARN disk almost full"], "iso").events[0]
        self.assertEqual((e.service, e.level), ("unknown", "WARNING"))

    def test_syslog_needs_year_hint(self):
        line = "Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure"
        line = "Jun 14 15:16:01 combo sshd[19939]: authentication failure"
        e = P([line], "syslog").events[0]
        self.assertEqual((e.timestamp_iso, e.timestamp_status, e.level), (None, "missing_year", "UNKNOWN"))
        e = P([line], "syslog", year_hint=2005).events[0]
        self.assertEqual(e.timestamp_status, "assumed_tz")

    def test_jsonl_aliases_and_extra(self):
        rec = {"@timestamp": "2024-03-01T10:00:00Z", "severity": "error", "app": "api", "msg": "boom", "traceId": "x1", "pod": "p1"}
        e = P([json.dumps(rec)], "jsonl").events[0]
        self.assertEqual((e.level, e.service, e.message, e.trace_id, e.extra), ("ERROR", "api", "boom", "x1", {"pod": "p1"}))

    def test_auto_detect(self):
        self.assertEqual(detect_format(HDFS), "hdfs")
        self.assertEqual(detect_format(BGL), "bgl")
        self.assertEqual(detect_format(['{"message": "x"}']), "jsonl")
        with self.assertRaises(ParseError):
            detect_format(["garbage", "more garbage"])
        with self.assertRaises(ParseError):
            detect_format(["", "  "])


class TestFailuresAndEdges(unittest.TestCase):
    def test_every_line_accounted(self):
        lines = HDFS + ["", "this is not a log line", "081109 203615 148 INFO x: y"]
        r = P(lines, "hdfs")
        s = r.stats
        self.assertEqual(s["total_lines"], 5)
        self.assertEqual(s["blank_lines"] + s["parsed_events"] + s["failed_records"], 5)
        self.assertEqual(r.failures[0].code, "no_match")
        self.assertEqual(r.failures[0].line_number, 4)

    def test_garbage_not_silently_merged_into_previous_event(self):
        r = P(["2024-03-01T10:00:00Z INFO a: ok", "@@@ garbage", "\tat com.x.Y(Y.java:1)"], "iso")
        self.assertEqual(len(r.events), 1)
        self.assertEqual([f.code for f in r.failures], ["no_match", "no_match"])  # garbage + orphan continuation
        self.assertNotIn("garbage", r.events[0].message)

    def test_multiline_stacktrace(self):
        r = P(["2024-03-01T10:00:00Z ERROR a: boom", "\tat com.x.Y(Y.java:1)", "Caused by: java.io.IOException", "2024-03-01T10:00:01Z INFO a: next"], "iso")
        self.assertEqual(len(r.events), 2)
        self.assertEqual((r.events[0].line_number, r.events[0].end_line), (1, 3))
        self.assertIn("IOException", r.events[0].message)
        self.assertEqual(r.events[1].line_number, 4)

    def test_multiline_disabled(self):
        r = P(["2024-03-01T10:00:00Z ERROR a: boom", "\tat x"], "iso", multiline=False)
        self.assertEqual((len(r.events), len(r.failures)), (1, 1))

    def test_missing_message_is_failure(self):
        r = P(["2024-03-01T10:00:00Z ERROR a: "], "iso")
        self.assertEqual((len(r.events), r.failures[0].code), (0, "missing_message"))

    def test_invalid_timestamp_kept_as_unknown(self):
        r = P(["2024-13-45T99:99:99Z ERROR a: bad ts"], "iso")
        e = r.events[0]
        self.assertEqual((e.timestamp_iso, e.timestamp_status), (None, "invalid"))
        e.validate()

    def test_naive_reject_policy_fails_event(self):
        r = P(["081109 203615 148 INFO c: m"], "hdfs", naive_policy="reject")
        self.assertEqual((len(r.events), r.failures[0].code), (0, "naive_timestamp_rejected"))

    def test_bad_json(self):
        r = P(['{"message": "ok"}', '{"message": ', '[1,2]', '{"level": "info"}'], "jsonl")
        self.assertEqual(len(r.events), 1)
        self.assertEqual([f.code for f in r.failures], ["invalid_json", "json_not_object", "missing_message"])

    def test_json_missing_fields_defaults(self):
        e = P(['{"message": "only message"}'], "jsonl").events[0]
        self.assertEqual((e.level, e.service, e.timestamp_status), ("UNKNOWN", "unknown", "missing"))

    def test_unknown_level_preserved_raw(self):
        e = P(["2024-03-01T10:00:00Z INFO a: x"], "iso").events[0]
        e2 = P(['{"message":"m","level":"loud"}'], "jsonl").events[0]
        self.assertEqual((e.level, e2.level, e2.extra["level_raw"]), ("INFO", "UNKNOWN", "loud"))

    def test_line_too_long(self):
        r = P(["2024-03-01T10:00:00Z INFO a: " + "x" * 500], "iso", max_line_length=100)
        self.assertEqual(r.failures[0].code, "line_too_long")

    def test_empty_input(self):
        r = P([], "iso")
        self.assertEqual((r.events, r.failures, r.stats["total_lines"]), ([], [], 0))

    def test_event_ids_stable_and_unique(self):
        a = P(HDFS * 2, "hdfs").events
        b = P(HDFS * 2, "hdfs").events
        self.assertEqual([e.event_id for e in a], [e.event_id for e in b])
        self.assertEqual(len({e.event_id for e in a}), 4)       # identical text, different lines

    def test_duplicates_flagged_or_dropped(self):
        line = "2024-03-01T10:00:00Z INFO a: same"
        evs = P([line, line, "2024-03-01T10:00:01Z INFO a: same"], "iso").events
        flagged, n = mark_duplicates(evs)
        self.assertEqual((n, len(flagged), flagged[1].duplicate_of), (1, 3, evs[0].event_id))
        dropped, n = mark_duplicates(evs, "drop")
        self.assertEqual((n, len(dropped)), (1, 2))
        self.assertEqual(mark_duplicates(evs, "off")[1], 0)

    def test_no_timestamp_events_not_marked_duplicates(self):
        evs = P(['{"message":"x"}', '{"message":"x"}'], "jsonl").events
        self.assertEqual(mark_duplicates(evs)[1], 0)


class TestTemplates(unittest.TestCase):
    def test_masking(self):
        cases = {
            "Received block blk_-69 of size 67108864 from /10.250.19.102:50010": "Received block <BLK> of size <NUM> from <IP>",
            "took 250ms for user 77": "took <DUR> for user <NUM>",
            "session 123e4567-e89b-12d3-a456-426614174000 closed": "session <UUID> closed",
            "open /var/log/app/x.log failed": "open <PATH> failed",
            "addr 0xDEADBEEF bad": "addr <HEX> bad",
            "": "<EMPTY>",
        }
        for msg, want in cases.items():
            self.assertEqual(extract_template(msg), want, msg)

    def test_same_template_for_different_values(self):
        self.assertEqual(extract_template("User 1 logged in"), extract_template("User 99999 logged in"))
        self.assertNotEqual(extract_template("User 1 logged in"), extract_template("User 1 logged out"))

    def test_long_message_bounded(self):
        self.assertTrue(len(extract_template("a " * 100000)) <= 8192)


if __name__ == "__main__":
    unittest.main()
