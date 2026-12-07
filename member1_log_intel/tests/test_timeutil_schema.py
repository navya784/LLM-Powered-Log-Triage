import unittest
from log_intel.timeutil import parse_timestamp
from log_intel.schema import (LogEvent, SchemaError, make_event_id, make_template_id, normalize_level,
                              SCHEMA_VERSION)


def _ev(**kw):
    base = dict(event_id=make_event_id("d", "f.log", 1, "raw"), dataset="d", source_file="f.log", line_number=1,
                timestamp_iso="2024-03-01T10:00:00.000000Z", timestamp_status="ok", level="INFO",
                service="svc", message="hello 5", template="hello <NUM>", template_id=make_template_id("hello <NUM>"))
    base.update(kw)
    return LogEvent(**base)


class TestTimestamps(unittest.TestCase):
    def test_iso_z(self):
        r = parse_timestamp("2024-03-01T10:00:01.123Z")
        self.assertEqual((r.iso, r.status), ("2024-03-01T10:00:01.123000Z", "ok"))

    def test_offset_converted_to_utc(self):
        r = parse_timestamp("2024-03-01T10:00:00+05:30")
        self.assertEqual(r.iso, "2024-03-01T04:30:00.000000Z")

    def test_naive_policies(self):
        self.assertEqual(parse_timestamp("2024-03-01 10:00:00").status, "assumed_tz")
        r = parse_timestamp("2024-03-01 10:00:00", default_tz="Asia/Kolkata")
        self.assertEqual(r.iso, "2024-03-01T04:30:00.000000Z")
        self.assertEqual(parse_timestamp("2024-03-01 10:00:00", naive_policy="unknown"), (None, "naive_unknown"))
        self.assertEqual(parse_timestamp("2024-03-01 10:00:00", naive_policy="reject"), (None, "naive_rejected"))

    def test_missing_and_invalid(self):
        self.assertEqual(parse_timestamp(None).status, "missing")
        self.assertEqual(parse_timestamp("   ").status, "missing")
        self.assertEqual(parse_timestamp("2024-13-45T99:99:99Z").status, "invalid")
        self.assertEqual(parse_timestamp("yesterday").status, "invalid")
        self.assertEqual(parse_timestamp(True).status, "invalid")
        self.assertEqual(parse_timestamp(float("nan")).status, "invalid")

    def test_huge_and_out_of_range(self):
        self.assertEqual(parse_timestamp(1e30).status, "out_of_range")
        self.assertEqual(parse_timestamp("99999999999999999999").status, "out_of_range")
        self.assertEqual(parse_timestamp("1850-01-01T00:00:00Z").status, "out_of_range")
        self.assertEqual(parse_timestamp("9999-12-31T23:59:59+14:00").status, "out_of_range")

    def test_epoch_seconds_and_millis(self):
        a, b = parse_timestamp(1709287200), parse_timestamp(1709287200000)
        self.assertEqual(a.iso, b.iso)
        self.assertEqual(a.iso, "2024-03-01T10:00:00.000000Z")

    def test_syslog_requires_year(self):
        self.assertEqual(parse_timestamp("Jun 14 15:16:01").status, "missing_year")
        self.assertEqual(parse_timestamp("Jun 14 15:16:01", year_hint=2024).status, "assumed_tz")

    def test_bgl_format(self):
        self.assertEqual(parse_timestamp("2005-06-03-15.42.50.363779").iso, "2005-06-03T15:42:50.363779Z")

    def test_bad_policy_raises(self):
        with self.assertRaises(ValueError):
            parse_timestamp("2024-03-01T10:00:00Z", naive_policy="nope")


class TestEventIds(unittest.TestCase):
    def test_stable(self):
        self.assertEqual(make_event_id("d", "f", 3, "x"), make_event_id("d", "f", 3, "x"))

    def test_sensitive_to_each_component(self):
        base = make_event_id("d", "f", 3, "x")
        for other in (make_event_id("e", "f", 3, "x"), make_event_id("d", "g", 3, "x"),
                      make_event_id("d", "f", 4, "x"), make_event_id("d", "f", 3, "y")):
            self.assertNotEqual(base, other)

    def test_format(self):
        self.assertRegex(make_event_id("d", "f", 1, "x"), r"^evt_[0-9a-f]{16}$")


class TestSchema(unittest.TestCase):
    def test_roundtrip(self):
        ev = _ev(trace_id="t1", extra={"a": 1}).validate()
        self.assertEqual(LogEvent.from_record(ev.to_record()), ev)

    def test_missing_required_fields(self):
        rec = _ev().to_record()
        del rec["service"]
        with self.assertRaises(SchemaError):
            LogEvent.from_record(rec)

    def test_naive_timestamp_rejected_by_schema(self):
        with self.assertRaises(SchemaError):
            _ev(timestamp_iso="2024-03-01T10:00:00").validate()

    def test_status_iso_consistency(self):
        with self.assertRaises(SchemaError):
            _ev(timestamp_iso=None, timestamp_status="ok").validate()
        with self.assertRaises(SchemaError):
            _ev(timestamp_status="missing").validate()
        _ev(timestamp_iso=None, timestamp_status="missing").validate()

    def test_bad_values(self):
        for kw in ({"event_id": "evt_zz"}, {"line_number": 0}, {"level": "WARN"}, {"message": "  "},
                   {"service": ""}, {"template_id": "x"}, {"schema_version": "2.0"}):
            with self.assertRaises(SchemaError, msg=str(kw)):
                _ev(**kw).validate()

    def test_unknown_keys_ignored_minor_version(self):
        rec = _ev().to_record()
        rec["future_field"] = 1
        rec["schema_version"] = "1.7"
        self.assertEqual(LogEvent.from_record(rec).schema_version, "1.7")

    def test_levels(self):
        self.assertEqual(normalize_level("warn"), ("WARNING", True))
        self.assertEqual(normalize_level("FATAL"), ("CRITICAL", True))
        self.assertEqual(normalize_level("banana"), ("UNKNOWN", False))
        self.assertEqual(normalize_level(None), ("UNKNOWN", False))
        self.assertEqual(SCHEMA_VERSION, "1.0")


if __name__ == "__main__":
    unittest.main()
