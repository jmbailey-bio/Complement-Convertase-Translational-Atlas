#!/usr/bin/env python3
"""
Unit tests for strict OpenFDA `fetch_json` error/success handling in
scripts/02_openfda_faers_ddi_and_labels.py.

Verifies all 5 branches offline and deterministically:
  1. Valid HTTP 200 payload with integer meta.results.total returns payload cleanly.
  2. HTTP 404 with error.code == 'NOT_FOUND' and 'No matches found' returns total == 0.
  3. HTTP 404 with error.code == 'ENDPOINT_NOT_FOUND' raises RuntimeError (never 0).
  4. HTTP 200 missing meta.results.total raises RuntimeError when require_meta_total=True.
  5. Exhausted retries on HTTP 503/429 or RequestException raise RuntimeError.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
MOD_PATH = ROOT / "scripts" / "02_openfda_faers_ddi_and_labels.py"
spec = importlib.util.spec_from_file_location("openfda_mod", MOD_PATH)
assert spec is not None and spec.loader is not None
openfda_mod = importlib.util.module_from_spec(spec)
sys.modules["openfda_mod"] = openfda_mod
spec.loader.exec_module(openfda_mod)


def _mock_response(status_code: int, json_body: Dict[str, Any]) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_body
    resp.text = str(json_body)
    return resp


def test_valid_200_returns_total() -> None:
    sess = MagicMock()
    sess.get.return_value = _mock_response(200, {"meta": {"results": {"total": 809}}, "results": [{"id": "1"}]})
    out = openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", {"search": "test"}, session=sess, backoff_base=0.001)
    assert out["meta"]["results"]["total"] == 809
    assert len(out["results"]) == 1


def test_not_found_no_matches_returns_zero() -> None:
    sess = MagicMock()
    sess.get.return_value = _mock_response(
        404,
        {"error": {"code": "NOT_FOUND", "message": "No matches found!"}},
    )
    out = openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", {"search": "zero"}, session=sess, backoff_base=0.001)
    assert out["meta"]["results"]["total"] == 0
    assert out["results"] == []


def test_endpoint_not_found_raises_runtime_error() -> None:
    sess = MagicMock()
    sess.get.return_value = _mock_response(
        404,
        {"error": {"code": "ENDPOINT_NOT_FOUND", "message": "No endpoint at this URL"}},
    )
    with pytest.raises(RuntimeError, match="ENDPOINT_NOT_FOUND"):
        openfda_mod.fetch_json("https://api.fda.gov/drug/typo.json", session=sess, backoff_base=0.001)


def test_missing_meta_total_raises_runtime_error() -> None:
    sess = MagicMock()
    sess.get.return_value = _mock_response(200, {"meta": {"results": {}}, "results": []})
    with pytest.raises(RuntimeError, match="meta.results.total"):
        openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", session=sess, require_meta_total=True, backoff_base=0.001)


def test_exhausted_retries_on_503_raises_runtime_error() -> None:
    sess = MagicMock()
    sess.get.return_value = _mock_response(503, {"error": {"code": "SERVICE_UNAVAILABLE", "message": "Busy"}})
    with pytest.raises(RuntimeError, match="retries exhausted"):
        openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", session=sess, max_retries=3, backoff_base=0.001)
    assert sess.get.call_count == 3


def test_transient_429_recovers_on_retry() -> None:
    sess = MagicMock()
    responses: List[MagicMock] = [
        _mock_response(429, {"error": {"code": "OVER_RATE_LIMIT", "message": "Rate limit"}}),
        _mock_response(200, {"meta": {"results": {"total": 42}}, "results": []}),
    ]
    sess.get.side_effect = responses
    out = openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", session=sess, max_retries=3, backoff_base=0.001)
    assert out["meta"]["results"]["total"] == 42
    assert sess.get.call_count == 2


def test_network_exception_exhausted_raises_runtime_error() -> None:
    sess = MagicMock()
    sess.get.side_effect = requests.ConnectionError("DNS fail")
    with pytest.raises(RuntimeError, match="failed after 2 retries"):
        openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", session=sess, max_retries=2, backoff_base=0.001)


def test_meta_null_raises_runtime_error() -> None:
    sess = MagicMock()
    sess.get.return_value = _mock_response(200, {"meta": None, "results": []})
    with pytest.raises(RuntimeError, match="missing dict 'meta'"):
        openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", session=sess, require_meta_total=True, backoff_base=0.001)


def test_meta_results_null_raises_runtime_error() -> None:
    sess = MagicMock()
    sess.get.return_value = _mock_response(200, {"meta": {"results": None}, "results": []})
    with pytest.raises(RuntimeError, match="missing dict 'meta.results'"):
        openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", session=sess, require_meta_total=True, backoff_base=0.001)


def test_top_level_json_list_raises_runtime_error() -> None:
    sess = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = [{"unexpected": "list"}]
    resp.text = '[{"unexpected": "list"}]'
    sess.get.return_value = resp
    with pytest.raises(RuntimeError, match="not a JSON object"):
        openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", session=sess, require_meta_total=True, backoff_base=0.001)


def test_boolean_total_raises_runtime_error() -> None:
    sess = MagicMock()
    sess.get.return_value = _mock_response(200, {"meta": {"results": {"total": True}}, "results": []})
    with pytest.raises(RuntimeError, match="non-negative integer meta.results.total"):
        openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", session=sess, require_meta_total=True, backoff_base=0.001)


def test_negative_total_raises_runtime_error() -> None:
    sess = MagicMock()
    sess.get.return_value = _mock_response(200, {"meta": {"results": {"total": -1}}, "results": []})
    with pytest.raises(RuntimeError, match="non-negative integer meta.results.total"):
        openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", session=sess, require_meta_total=True, backoff_base=0.001)


def test_http_503_with_not_found_body_retries_and_raises() -> None:
    sess = MagicMock()
    sess.get.return_value = _mock_response(
        503,
        {"error": {"code": "NOT_FOUND", "message": "No matches found!"}},
    )
    with pytest.raises(RuntimeError, match="retries exhausted"):
        openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", session=sess, max_retries=3, backoff_base=0.001)
    assert sess.get.call_count == 3


def test_top_level_results_null_raises_runtime_error() -> None:
    sess = MagicMock()
    sess.get.return_value = _mock_response(200, {"meta": {"results": {"total": 125}}, "results": None})
    with pytest.raises(RuntimeError, match="must be a list"):
        openfda_mod.fetch_json("https://api.fda.gov/drug/event.json", session=sess, require_meta_total=True, backoff_base=0.001)


def test_fetch_all_records_truncation_raises_without_caching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openfda_mod, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(openfda_mod.time, "sleep", lambda _s: None)
    pages = [
        {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100)]},
        {"meta": {"results": {"total": 125}}, "results": []},
    ]
    call_idx = {"i": 0}

    def fake_fetch_json(*_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        out = pages[call_idx["i"]]
        call_idx["i"] += 1
        return out

    monkeypatch.setattr(openfda_mod, "fetch_json", fake_fetch_json)
    with pytest.raises(RuntimeError, match="pagination truncated"):
        openfda_mod.fetch_all_records("trunc_test", "test", max_records=300)
    assert not (tmp_path / "records_trunc_test.json").exists()


def test_fetch_all_records_multipage_125_completes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openfda_mod, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(openfda_mod.time, "sleep", lambda _s: None)
    pages = [
        {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100)]},
        {"meta": {"results": {"total": 125}}, "results": [{"safetyreportid": str(i)} for i in range(100, 125)]},
    ]
    call_idx = {"i": 0}

    def fake_fetch_json(*_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        out = pages[call_idx["i"]]
        call_idx["i"] += 1
        return out

    monkeypatch.setattr(openfda_mod, "fetch_json", fake_fetch_json)
    recs = openfda_mod.fetch_all_records("ok_125", "test", max_records=300)
    assert len(recs) == 125
    assert (tmp_path / "records_ok_125.json").exists()


def test_fisher_zero_zero_is_nan() -> None:
    import math
    res = openfda_mod.fisher_or_ci(0, 100, 0, 100)
    assert math.isnan(res["sample_or"])
    assert math.isnan(res["or_reported"])
    assert "Undefined" in res["or_estimator"]
