from examples.demo_evidence_verification import build_demo_results


def test_part2_to_part3_offline_demo_returns_explicit_partial_verification():
    result = build_demo_results()
    report = result["verification_report"]

    assert result["hypothesis_response"]["status"] == "generated"
    assert report["status"] == "partially_verified"
    assert report["summary"]["hypotheses_evaluated"] == 1
    assert report["hypotheses"][0]["status"] == "partially_supported"
    assert report["semantic_claims_verified"] is False
    assert report["causal_truth_verified"] is False
