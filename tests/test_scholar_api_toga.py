"""Offline API adapter tests; fake publications, no credentials/network required.

The extraction backend is a test double here. Real extraction has its own tests.
"""
import hashlib
import importlib.util
import json
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch
import requests

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    output_dir: str
    plants: tuple = ("Jahe",)
    max_results_per_plant: int = 21
    keywords: str = "tanaman obat"
    year_from: int = 2018
    year_to: int = 2026
    SCHOLAR_ONLY: bool = False
    delay_seconds: int = 0
    timeout_seconds: int = 30
    retries: int = 0

    def validate(self):
        pass


def write_json(path, value):
    Path(path).write_text(json.dumps(value), encoding="utf-8")


backend = types.ModuleType("scraping_toga")
backend.PLANTS = {"Jahe": ["jahe", "Zingiber officinale"]}
backend.digest = lambda value: hashlib.sha256(value.encode()).hexdigest()
backend.write_json = write_json
backend.scholar_query_url = lambda plant, config, start: f"https://scholar.google.com/scholar?q=jahe&start={start}"
backend.PoliteClient = lambda config: object()
backend.AccessBlocked = type("AccessBlocked", (RuntimeError,), {})
backend.extract_article = lambda row, client, config: dict(row, StatusValidasi="extraction_failed")
backend.save_outputs = lambda state, config: state
spec = importlib.util.spec_from_file_location("scholar_api_toga_under_test", ROOT / "scholar_api_toga.py")
api = importlib.util.module_from_spec(spec)
with patch.dict("sys.modules", {"scraping_toga": backend}):
    spec.loader.exec_module(api)


def payload(count=1, start=0):
    return {"search_parameters": {"engine": "google_scholar"},
            "search_metadata": {"status": "Success"},
            "organic_results": [{"title": f"TEST ONLY synthetic article {i}",
                                 "link": f"https://example.org/fixture/{i}",
                                 "snippet": "TEST ONLY snippet is never an abstract",
                                 "publication_info": {"summary": "TEST ONLY, 2024", "authors": [{"name": "TEST AUTHOR"}]},
                                 "resources": [{"file_format": "PDF", "link": f"https://example.org/fixture/{i}.pdf"}]}
                                for i in range(start, start + count)]}


class Response:
    def __init__(self, data, status=200):
        self.data, self.status_code, self.closed = data, status, False
    def json(self):
        return self.data
    def close(self):
        self.closed = True


class Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class ScholarAPITests(unittest.TestCase):
    def test_engine_endpoint_filters_and_snippet_separation(self):
        response = Response(payload())
        session = Session([response])
        items = api.fetch_scholar_page("DUMMY_KEY", "jahe", year_from=2018, year_to=2026, session=session)
        url, kw = session.calls[0]
        self.assertEqual(url, "https://serpapi.com/search.json")
        self.assertEqual(kw["params"]["engine"], "google_scholar")
        self.assertEqual(kw["params"]["as_ylo"], 2018)
        self.assertFalse(kw["allow_redirects"])
        row = api.scholar_candidates(items, "Jahe", "https://scholar.google.com/scholar?q=jahe")[0]
        self.assertEqual(row["AbstrakAsli"], "")
        self.assertEqual(row["AbstrakBersih"], "")
        self.assertTrue(row["CuplikanScholar"])
        self.assertEqual(row["Penulis"], "TEST AUTHOR")
        self.assertEqual(row["Tahun"], "2024")
        self.assertTrue(row["PDFURL"].endswith(".pdf"))
        self.assertTrue(response.closed)

    def test_other_engines_and_error_bodies_rejected_without_leaking_key(self):
        data = payload()
        data["search_parameters"]["engine"] = "google"
        for body in (data, {"error": "Secret=DUMMY_KEY"}):
            with self.subTest(body=body), self.assertRaises(api.ScholarAPIError) as caught:
                api.fetch_scholar_page("DUMMY_KEY", "q", session=Session([Response(body)]))
            self.assertNotIn("DUMMY_KEY", str(caught.exception))

    def test_auth_quota_blocks_no_retry(self):
        for status in (401, 403, 429):
            session = Session([Response({}, status)])
            with self.subTest(status=status), self.assertRaises(api.ScholarAPIError):
                api.fetch_scholar_page("DUMMY_KEY", "q", session=session)
            self.assertEqual(len(session.calls), 1)

    def test_transport_failure_redacted_and_retry_bounded(self):
        session = Session([requests.ConnectionError("https://example.org?api_key=DUMMY_KEY")] * 3)
        with patch.object(api.time, "sleep"), self.assertRaises(api.ScholarAPIError) as caught:
            api.fetch_scholar_page("DUMMY_KEY", "q", session=session)
        self.assertEqual(len(session.calls), 3)
        self.assertNotIn("DUMMY_KEY", str(caught.exception))
        self.assertTrue(caught.exception.__suppress_context__)

    def test_empty_success_is_distinct_from_unknown_structure(self):
        data = payload(0)
        self.assertEqual(api.fetch_scholar_page("KEY", "q", session=Session([Response(data)])), [])
        del data["organic_results"]
        with self.assertRaises(api.ScholarAPIError):
            api.fetch_scholar_page("KEY", "q", session=Session([Response(data)]))
        data["search_information"] = {"total_results": 0}
        self.assertEqual(api.fetch_scholar_page("KEY", "q", session=Session([Response(data)])), [])

    def test_pagination_checkpoint_resume_and_key_absence(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(tmp)
            session = Session([Response(payload(20)), Response(payload(1, 20))])
            with patch.object(api.time, "sleep"):
                first = api.run_scholar_api(config, "DUMMY_KEY", session=session)
            self.assertEqual(len(first["articles"]), 21)
            self.assertEqual([c[1]["params"]["start"] for c in session.calls], [0, 20])
            self.assertEqual([c[1]["params"]["num"] for c in session.calls], [20, 1])
            saved = Path(tmp, "checkpoint_scholar_api.json").read_text()
            self.assertNotIn("DUMMY_KEY", saved)
            resumed = Session([])
            second = api.run_scholar_api(config, "DIFFERENT_KEY", session=resumed)
            self.assertEqual(resumed.calls, [])
            self.assertEqual(first["articles"], second["articles"])

    def test_quota_failure_preserves_first_page_and_resumes_second_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(tmp)
            session = Session([Response(payload(20)), Response({}, 429)])
            with patch.object(api.time, "sleep"):
                stopped = api.run_scholar_api(config, "DUMMY_KEY", session=session)
                resumed = Session([Response(payload(1, 20))])
                complete = api.run_scholar_api(config, "DUMMY_KEY", session=resumed)
            self.assertEqual(stopped["run_status"], "stopped_access")
            self.assertEqual(len(stopped["articles"]), 20)
            self.assertEqual(resumed.calls[0][1]["params"]["start"], 20)
            self.assertEqual(complete["run_status"], "complete")
            self.assertEqual(len(complete["articles"]), 21)

    def test_changed_config_rejects_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(tmp, max_results_per_plant=1)
            with patch.object(api.time, "sleep"):
                api.run_scholar_api(config, "DUMMY_KEY", session=Session([Response(payload())]))
            config.keywords = "changed"
            with self.assertRaises(ValueError):
                api.run_scholar_api(config, "DUMMY_KEY", session=Session([]))


if __name__ == "__main__":
    unittest.main()
