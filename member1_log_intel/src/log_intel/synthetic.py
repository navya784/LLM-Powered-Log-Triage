"""Synthetic microservice log generator (TESTS/DEMOS ONLY - not research data).

Produces a log file, a labels CSV (family = ground-truth semantic group) and a
scripted-incident description (db-primary degradation -> payment-service errors
-> api-gateway timeouts) that Members 2/3/4 can use as a shared fixture.
Paraphrased variants share a family label, so semantic grouping is non-trivial.
"""
from __future__ import annotations

import csv
import json
import os
import random
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

FAMILIES: Dict[str, Dict[str, Any]] = {
    "http_ok": {"svc": ["api-gateway", "order-service"], "lvl": "INFO", "v": [
        "GET /api/orders/{n} completed in {ms}ms status=200",
        "POST /api/payments/{n} completed in {ms}ms status=200",
        "Request {n} served successfully in {ms}ms"]},
    "auth": {"svc": ["api-gateway"], "lvl": "INFO", "v": [
        "User {n} logged in successfully",
        "Session created for user {n} from 10.0.{a}.{b}",
        "Token refreshed for user {n}"]},
    "cache": {"svc": ["cache"], "lvl": "DEBUG", "v": [
        "Cache hit for key user:{n}",
        "Cache miss for key sku:{n}, loading from database",
        "Cache entry sku:{n} evicted"]},
    "order": {"svc": ["order-service"], "lvl": "INFO", "v": [
        "Order {n} created for customer {a}",
        "Order {n} submitted total={ms}.99",
        "Order {n} confirmed"]},
    "health": {"svc": ["api-gateway", "order-service", "payment-service"], "lvl": "INFO", "v": [
        "Health check passed",
        "Liveness probe OK for pod api-{a}f9c",
        "Readiness probe succeeded"]},
    "resource": {"svc": ["order-service", "payment-service"], "lvl": "WARNING", "v": [
        "JVM heap usage at {a}%",
        "GC pause {ms}ms",
        "Thread pool utilisation {a}%"]},
    "exception": {"svc": ["order-service"], "lvl": "ERROR", "v": [
        "Unhandled exception in checkout handler: NullPointerException"]},
    # --- incident families
    "db_disk": {"svc": ["db-primary"], "lvl": "WARNING", "v": [
        "Disk I/O latency {ms}ms exceeds threshold 200ms",
        "Slow fsync detected: took {ms}ms",
        "Write-ahead log flush delayed {ms}ms"]},
    "db_replication": {"svc": ["db-primary"], "lvl": "WARNING", "v": [
        "Replication lag {a}s behind primary",
        "Replica replica-{b} lagging by {ms}ms"]},
    "db_pool": {"svc": ["db-primary"], "lvl": "ERROR", "v": [
        "Connection pool exhausted: {a} active connections, max {a}",
        "Too many connections, rejecting new client {n}"]},
    "db_conn_fail": {"svc": ["payment-service"], "lvl": "ERROR", "v": [
        "Connection refused to db-primary:5432",
        "Unable to connect to database db-primary after 3 retries",
        "Database connection timeout after {ms}ms"]},
    "payment_fail": {"svc": ["payment-service"], "lvl": "ERROR", "v": [
        "Payment {n} failed: upstream database unavailable",
        "Charge request {n} aborted, dependency error"]},
    "gateway_timeout": {"svc": ["api-gateway"], "lvl": "ERROR", "v": [
        "Upstream timeout after 30000ms calling payment-service",
        "504 Gateway Timeout for POST /api/checkout request {n}"]},
}
NORMAL = ["http_ok", "auth", "cache", "order", "health", "resource", "exception"]


INCIDENT_TRACE = "inc-0001"      # one correlation id shared by every scripted incident event


def _line(rng: random.Random, fam: str, ts: datetime, trace: str = "") -> Tuple[List[str], str]:
    spec = FAMILIES[fam]
    msg = rng.choice(spec["v"]).format(n=rng.randint(1000, 99999), ms=rng.randint(10, 2500),
                                       a=rng.randint(2, 99), b=rng.randint(1, 250))
    svc = rng.choice(spec["svc"])
    trace = trace or f"t{rng.randint(10**5, 10**6 - 1)}"
    head = f"{ts.strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3]}Z {spec['lvl']} {svc} [trace={trace}]: {msg}"
    lines = [head]
    if fam == "exception":
        lines += ["\tat com.shop.Checkout.run(Checkout.java:88)", "\tat com.shop.Server.handle(Server.java:41)"]
    return lines, svc


def generate(out_dir: str, n_normal: int = 400, seed: int = 7,
             inject_malformed: bool = True) -> Dict[str, str]:
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    t0 = datetime(2024, 3, 1, 10, 0, 0, tzinfo=timezone.utc)
    t_inc = t0 + timedelta(minutes=20)
    plan: List[Tuple[datetime, str, bool]] = []
    for i in range(n_normal):
        plan.append((t0 + timedelta(seconds=i * 3 + rng.random() * 2), rng.choice(NORMAL), False))
    for k in range(4):
        plan.append((t_inc + timedelta(seconds=k * 2), "db_disk", True))
    plan.append((t_inc + timedelta(seconds=9), "db_replication", True))
    plan.append((t_inc + timedelta(seconds=10), "db_pool", True))
    for k in range(5):
        plan.append((t_inc + timedelta(seconds=12 + k), "db_conn_fail", True))
        plan.append((t_inc + timedelta(seconds=13 + k), "payment_fail", True))
    for k in range(4):
        plan.append((t_inc + timedelta(seconds=20 + k * 2), "gateway_timeout", True))
    plan.sort(key=lambda x: x[0])

    log_lines: List[str] = []
    labels: List[Tuple[int, str]] = []
    incident: List[Dict[str, Any]] = []
    for ts, fam, is_inc in plan:
        phys, svc = _line(rng, fam, ts, INCIDENT_TRACE if is_inc else "")
        start = len(log_lines) + 1
        log_lines.extend(phys)
        labels.append((start, fam))
        if is_inc:
            incident.append({"line_number": start, "family": fam, "service": svc})
    expected_failures = 0
    if inject_malformed:
        for bad in ("@@@ corrupted line without any structure",
                    "2024-13-45T99:99:99Z ERROR api-gateway: impossible calendar date",
                    "2024-03-01T10:05:00Z ERROR api-gateway [trace=tbad]: "):
            pos = rng.randint(5, len(log_lines) - 5)
            log_lines.insert(pos, bad)
        # inserting shifts later line numbers -> recompute labels and incident by re-scanning
    log_path = os.path.join(out_dir, "synthetic_microservice.log")
    with open(log_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(log_lines) + "\n")

    # Recompute exact line numbers after insertion by locating each family line in order.
    labels_path = os.path.join(out_dir, "synthetic_labels.csv")
    ordered = [(ts, fam, is_inc) for ts, fam, is_inc in plan]
    idx, line_labels, incident = 0, [], []
    for n, text in enumerate(log_lines, 1):
        if text.startswith(("\t", " ")) or text.startswith("@@@") or "impossible calendar" in text or text.endswith("[trace=tbad]: "):
            continue
        ts, fam, is_inc = ordered[idx]
        idx += 1
        line_labels.append((n, fam))
        if is_inc:
            incident.append({"line_number": n, "family": fam,
                             "service": text.split()[2]})
    with open(labels_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["LineId", "EventId"])
        w.writerows(line_labels)
    inc_path = os.path.join(out_dir, "synthetic_incident.json")
    with open(inc_path, "w", encoding="utf-8") as fh:
        json.dump({
            "WARNING": "SYNTHETIC scripted incident - for tests/demos only, not research evidence.",
            "scripted_root_cause_family": "db_disk",
            "incident_trace_id": INCIDENT_TRACE,
            "scripted_chain": ["db-primary (db_disk, db_replication, db_pool)", "payment-service (db_conn_fail, payment_fail)",
                               "api-gateway (gateway_timeout)"],
            "incident_events": incident,
            "injected_malformed": ({"no_match_failures": 1, "missing_message_failures": 1, "events_with_invalid_timestamp": 1} if inject_malformed else {}),
        }, fh, indent=2)
    return {"log": log_path, "labels": labels_path, "incident": inc_path}
