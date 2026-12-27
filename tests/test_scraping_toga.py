"""Offline regression tests; every title, page, DOI and abstract is synthetic.

The example.org URLs below are test fixtures, never real publications. HTTP is
replaced at the requests.Session boundary, including Scholar and robots.txt.
Run with: python -m unittest discover -s tests -p test_scraping_toga.py -v
"""
from __future__ import annotations

import copy
import csv
import html
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
LOCAL_DEPS = ROOT / ".toga_build" / "deps"
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))
sys.path.insert(0, str(ROOT))

import scraping_toga as toga


# Explicitly synthetic Indonesian text, written only to exercise extraction.
HTML_ABSTRACT = (
    "Teks ini merupakan contoh sintetis untuk pengujian perangkat lunak dan bukan "
    "laporan penelitian nyata. Penelitian contoh ini bertujuan menguji pembacaan "
    "abstrak tanaman jahe pada halaman buatan. Data yang digunakan adalah kalimat "
    "buatan dengan angka 12,5 mg dan tanda baca yang harus tetap dipertahankan. "
    "Hasil pengujian menunjukkan bahwa teks dapat dibaca secara lengkap oleh "
    "program tanpa mengambil bagian pendahuluan. Kesimpulan ini hanya menjelaskan "
    "perilaku pengujian perangkat lunak dan tidak menyatakan manfaat kesehatan tanaman."
)
PDF_ABSTRACT = (
    "Dokumen PDF sintetis ini dibuat khusus untuk pengujian sistem dan bukan "
    "publikasi ilmiah. Tujuan pengujian adalah memeriksa pemisahan bagian abstrak "
    "dari kata kunci pada berkas contoh. Tanaman kunyit hanya digunakan sebagai "
    "nama dalam data buatan. Metode pemeriksaan dilakukan dengan membaca posisi "
    "kalimat secara berurutan dan membandingkan hasil dengan teks sumber. Setiap "
    "angka dan satuan 7 mg tetap disimpan untuk pemeriksaan manusia. Dokumen ini "
    "tidak memuat hasil penelitian nyata ataupun klaim mengenai khasiat tanaman."
)
SNIPPET_ONLY = "CUPLIKAN SINTETIS KHUSUS TEST. " + HTML_ABSTRACT
TITLES = [
    "FIXTURE TEST ONLY - Halaman sintetis jahe",
    "FIXTURE TEST ONLY - Halaman tanpa abstrak",
    "FIXTURE TEST ONLY - Dokumen PDF kunyit",
]
URLS = [
    "https://example.org/test-only/article-one",
    "https://example.org/test-only/article-two",
    "https://example.org/test-only/article-three.pdf",
]
FOLLOWUP_PDF_URL = "https://example.org/test-only/partial-followup.pdf"
PARTIAL_ABSTRACT = (
    "Contoh sintetis ini digunakan untuk menguji ekstraksi halaman jahe dan bukan "
    "laporan penelitian nyata. Teks pada metadata sengaja singkat agar memerlukan "
    "pemeriksaan manusia dan dilanjutkan dengan pembacaan PDF fixture."
)


def scholar_fixture():
    results = []
    for title, url in zip(TITLES, URLS):
        results.append(
            '<div class="gs_r gs_or gs_scl"><h3 class="gs_rt">'
            f'<a href="{url}">{html.escape(title)}</a></h3>'
            '<div class="gs_a">Penulis Fixture - Jurnal Sintetis TEST ONLY, 2024</div>'
            f'<div class="gs_rs">{html.escape(SNIPPET_ONLY)}</div></div>'
        )
    return '<html><body><div id="gs_res_ccl_mid">' + "".join(results) + "</div></body></html>"


def publisher_fixture():
    return (
        '<html><head><meta name="citation_title" content="' + TITLES[0] + '">'
        '<meta name="citation_author" content="Penulis Fixture TEST ONLY">'
        '<meta name="citation_journal_title" content="Jurnal Sintetis TEST ONLY">'
        '<meta name="citation_publication_date" content="2024-01-01">'
        '</head><body><h2>Abstrak</h2><p>' + html.escape(HTML_ABSTRACT) + '</p>'
        '<h2>Kata kunci</h2><p>fixture; pengujian</p><h2>Pendahuluan</h2>'
        '<p>BODY MUST NOT BE INCLUDED - synthetic test-only article body.</p></body></html>'
    )


def metadata_only_publisher_fixture():
    """A real extractor input whose completeness requires manual review."""
    return (
        '<html><head><meta name="citation_title" content="' + TITLES[0] + '">'
        '<meta name="citation_author" content="Penulis Metadata Fixture TEST ONLY">'
        '<meta name="citation_journal_title" content="Jurnal Metadata Sintetis TEST ONLY">'
        '<meta name="citation_publication_date" content="2023-06-01">'
        '<meta name="citation_doi" content="10.9999/test-only-partial">'
        '<meta name="citation_abstract" content="' + html.escape(PARTIAL_ABSTRACT) + '">'
        '<meta name="citation_pdf_url" content="' + FOLLOWUP_PDF_URL + '">'
        '</head><body><p>TEST ONLY - follow the synthetic PDF link.</p></body></html>'
    )


def synthetic_pdf_bytes():
    """Build a tiny text PDF locally without a PDF-writing dependency."""
    lines = ["FIXTURE TEST ONLY - Synthetic PDF", "Abstrak"]
    lines += textwrap.wrap(PDF_ABSTRACT, width=88)
    lines += ["Kata kunci", "fixture; sintetis", "Pendahuluan", "BODY MUST NOT BE INCLUDED"]
    commands = ["BT /F1 10 Tf 40 790 Td 13 TL"]
    for line in lines:
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        commands.append(f"({escaped}) Tj T*")
    commands.append("ET")
    stream = "\n".join(commands).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(data)


class FakeResponse:
    def __init__(self, content, status=200, content_type="text/html; charset=utf-8"):
        self._content = content.encode("utf-8") if isinstance(content, str) else content
        self.status_code = status
        self.headers = {"Content-Type": content_type}
        self.encoding = "utf-8"
        self.is_redirect = False
        self.closed = False

    @property
    def content(self):
        return self._content

    @property
    def text(self):
        return self._content.decode(self.encoding or "utf-8", errors="replace")

    def iter_content(self, chunk_size):
        for start in range(0, len(self._content), chunk_size):
            yield self._content[start:start + chunk_size]

    def close(self):
        self.closed = True


class FakeSession:
    """Fail closed: URLs absent from the fixture map cannot reach the network."""
    def __init__(self, routes):
        self.routes = routes
        self.headers = {}
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append(url)
        if url not in self.routes:
            raise AssertionError(f"Unexpected HTTP request in offline test: {url}")
        value = self.routes[url]
        if isinstance(value, Exception):
            raise value
        return FakeResponse(*value)


def article_fixture(aid="ATEST001", text="Jahe dan kunyit.", title=None, plants=None,
                    doi="", status="ready_manual"):
    return {
        "ArticleID": aid, "Tanaman": plants or ["Jahe"],
        "Judul": title or "FIXTURE TEST ONLY - " + aid,
        "Penulis": "Penulis Fixture TEST ONLY", "Tahun": "2024",
        "NamaJurnal": "Jurnal Sintetis TEST ONLY", "DOI": doi,
        "URLArtikel": "https://example.org/test-only/" + aid,
        "AbstrakAsli": text, "AbstrakBersih": text, "StatusValidasi": status,
        "ScholarSource": ["fixture:test-only"], "SourceURL": "", "Reasons": [],
        "ExtractionMethod": "test_fixture", "PDFURL": "", "CuplikanScholar": "",
        "MetadataScholar": "",
    }


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="toga-offline-tests-", dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "output"
        self.config = toga.Config(output_dir=str(self.output), plants=["Jahe"],
                                  search_mode="live", max_results_per_plant=3,
                                  delay_seconds=0, retries=0)
        self.scholar_url = toga.scholar_query_url("Jahe", self.config)

    def routes(self):
        return {
            "https://scholar.google.com/robots.txt": ("User-agent: *\nAllow: /", 200, "text/plain"),
            "https://example.org/robots.txt": ("User-agent: *\nAllow: /", 200, "text/plain"),
            self.scholar_url: (scholar_fixture(),),
            URLS[0]: (publisher_fixture(),),
            URLS[1]: ("<html><h1>FIXTURE TEST ONLY - No abstract</h1><p>Only a navigation page.</p></html>",),
            URLS[2]: (synthetic_pdf_bytes(), 200, "application/pdf"),
        }

    def run_offline(self, routes=None):
        session = FakeSession(self.routes() if routes is None else routes)
        with patch.object(toga.requests, "Session", return_value=session):
            report = toga.run_pipeline(self.config)
        return report, session

    def test_three_candidate_scholar_to_publisher_pipeline(self):
        report, session = self.run_offline()
        self.assertEqual(report["run_status"], "complete")
        self.assertEqual(report["candidates"], 3)
        self.assertEqual(report["articles_after_dedup"], 3)
        self.assertEqual(report["article_status"], {"ready": 1, "extraction_failed": 1, "manual_review": 1})
        self.assertEqual(report["inference_units"], 1)
        self.assertEqual(set(session.calls), set(self.routes()))
        rows = toga.read_csv(self.output / "artikel_toga.csv")
        by_url = {row["URLArtikel"]: row for row in rows}
        self.assertEqual(by_url[URLS[0]]["AbstrakBersih"], HTML_ABSTRACT)
        self.assertEqual(by_url[URLS[1]]["AbstrakBersih"], "")
        self.assertEqual(by_url[URLS[2]]["AbstrakBersih"], PDF_ABSTRACT)
        self.assertNotIn("BODY MUST NOT", by_url[URLS[0]]["AbstrakBersih"])
        annotations = toga.read_csv(self.output / "dataset_toga_anotasi.csv")
        self.assertTrue(annotations)
        self.assertTrue(all(row["Label"] == "" and row["SuggestedLabel"] == "" and
                            row["AnnotationStatus"] == "unannotated" for row in annotations))
        self.assertFalse((self.output / "dataset_toga_model.csv").exists())

    def test_scholar_only_never_calls_publishers_or_creates_inference(self):
        self.config.SCHOLAR_ONLY = True
        routes = {url: value for url, value in self.routes().items()
                  if urlsplit(url).hostname == "scholar.google.com"}
        report, session = self.run_offline(routes)
        self.assertEqual(report["article_status"], {"metadata_only": 3})
        self.assertEqual(report["inference_units"], 0)
        self.assertTrue(all(urlsplit(url).hostname == "scholar.google.com" for url in session.calls))
        self.assertEqual(toga.read_csv(self.output / "dataset_inference.csv"), [])
        self.assertEqual(toga.read_csv(self.output / "dataset_toga_anotasi.csv"), [])
        self.assertTrue(all(not row["AbstrakAsli"] and not row["AbstrakBersih"]
                            for row in toga.read_csv(self.output / "artikel_toga.csv")))

    def test_snippet_remains_metadata_even_when_long_and_indonesian(self):
        candidates = toga.parse_scholar_html(scholar_fixture(), "Jahe", "fixture:test-only")
        self.assertTrue(all(row["CuplikanScholar"] == SNIPPET_ONLY for row in candidates))
        self.assertTrue(all(row["AbstrakAsli"] == row["AbstrakBersih"] == "" for row in candidates))
        page = toga.inspect_article_html(scholar_fixture(), self.scholar_url)
        self.assertEqual(page["candidates"], [])
        client = unittest.mock.Mock()
        client.fetch.return_value = (FakeResponse("<html><p>No abstract in this fixture.</p></html>"), URLS[1])
        extracted = toga.extract_article(candidates[1], client, self.config)
        self.assertEqual(extracted["StatusValidasi"], "extraction_failed")
        self.assertEqual(extracted["AbstrakBersih"], "")
        self.assertEqual(extracted["CuplikanScholar"], SNIPPET_ONLY)

    def test_same_candidates_found_for_two_plants_keep_both_search_sources(self):
        self.config.SCHOLAR_ONLY = True
        self.config.plants = ["Jahe", "Kunyit"]
        routes = {url: value for url, value in self.routes().items()
                  if urlsplit(url).hostname == "scholar.google.com"}
        second_source = toga.scholar_query_url("Kunyit", self.config)
        routes[second_source] = (scholar_fixture(),)
        report, session = self.run_offline(routes)
        self.assertEqual(report["candidates"], 3)
        self.assertEqual(report["articles_after_dedup"], 3)
        self.assertIn(second_source, session.calls)
        checkpoint = json.loads((self.output / "checkpoint.json").read_text(encoding="utf-8"))
        for row in checkpoint["articles"].values():
            self.assertEqual(row["Tanaman"], ["Jahe", "Kunyit"])
            self.assertEqual(set(row["ScholarSource"]), {self.scholar_url, second_source})

    def test_checkpoint_resume_skips_completed_sources_and_articles(self):
        first, _ = self.run_offline()
        before = json.loads((self.output / "checkpoint.json").read_text(encoding="utf-8"))
        resumed, session = self.run_offline({})
        after = json.loads((self.output / "checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(session.calls, [])
        self.assertEqual(first["candidates"], resumed["candidates"])
        self.assertEqual(before["completed_sources"], after["completed_sources"])
        self.assertEqual(before["articles"], after["articles"])

    def test_blocked_request_saves_completed_candidate_and_resume_only_pending(self):
        routes = self.routes()
        routes[URLS[1]] = ("Denied in synthetic fixture", 403)
        report, session = self.run_offline(routes)
        self.assertEqual(report["run_status"], "stopped_access")
        self.assertIn("HTTP 403", report["stop_reason"])
        self.assertNotIn(URLS[2], session.calls)
        checkpoint = json.loads((self.output / "checkpoint.json").read_text(encoding="utf-8"))
        by_url = {row["URLArtikel"]: row for row in checkpoint["articles"].values()}
        self.assertEqual(by_url[URLS[0]]["StatusValidasi"], "ready")
        self.assertEqual(by_url[URLS[1]]["StatusValidasi"], "pending")
        self.assertEqual(by_url[URLS[2]]["StatusValidasi"], "pending")
        self.assertEqual(len(toga.read_csv(self.output / "dataset_inference.csv")), 1)
        resumed_routes = {key: value for key, value in self.routes().items()
                          if key in {"https://example.org/robots.txt", URLS[1], URLS[2]}}
        resumed, resumed_session = self.run_offline(resumed_routes)
        self.assertEqual(resumed["run_status"], "complete")
        self.assertNotIn(URLS[0], resumed_session.calls)
        self.assertNotIn(self.scholar_url, resumed_session.calls)
        self.assertEqual(resumed["candidates"], 3)

    def test_resume_preserves_user_labels_review_status_and_suggestions(self):
        self.run_offline()
        path = self.output / "dataset_toga_anotasi.csv"
        rows = toga.read_csv(path)
        rows[0].update(Label="O", AnnotationStatus="reviewed", SuggestedLabel="B-HERB")
        rows[1].update(Label="B-METHOD", AnnotationStatus="draft", SuggestedLabel="O")
        rows[2].update(SuggestedLabel="B-HERB")
        toga.write_csv(path, rows, toga.ANNOTATION_COLUMNS)
        _, session = self.run_offline({})
        self.assertEqual(session.calls, [])
        self.assertEqual(toga.read_csv(path), rows)

    def test_partial_html_then_pdf_block_preserves_metadata_and_retries(self):
        self.config.max_results_per_plant = 1
        routes = self.routes()
        routes[URLS[0]] = (metadata_only_publisher_fixture(),)
        routes[FOLLOWUP_PDF_URL] = ("TEST ONLY - PDF access denied", 403)
        report, session = self.run_offline(routes)
        self.assertEqual(report["run_status"], "stopped_access")
        self.assertEqual(report["pending_extractions"], 1)
        self.assertIn(FOLLOWUP_PDF_URL, session.calls)
        checkpoint_path = self.output / "checkpoint.json"
        state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        self.assertEqual(len(state["articles"]), 1)
        partial = next(iter(state["articles"].values()))
        self.assertTrue(partial["PendingExtraction"])
        self.assertEqual(partial["StatusValidasi"], "manual_review")
        self.assertEqual(partial["AbstrakBersih"], PARTIAL_ABSTRACT)
        self.assertEqual(partial["SourceURL"], URLS[0])
        self.assertEqual(partial["Penulis"], "Penulis Metadata Fixture TEST ONLY")
        self.assertEqual(partial["NamaJurnal"], "Jurnal Metadata Sintetis TEST ONLY")
        self.assertEqual(partial["Tahun"], "2023")
        self.assertEqual(partial["DOI"], "10.9999/test-only-partial")
        saved = toga.read_csv(self.output / "artikel_toga.csv")[0]
        self.assertEqual(saved["AbstrakBersih"], PARTIAL_ABSTRACT)
        self.assertEqual(saved["DOI"], partial["DOI"])
        self.assertEqual(toga.read_csv(self.output / "dataset_inference.csv"), [])

        resumed_routes = {
            "https://example.org/robots.txt": routes["https://example.org/robots.txt"],
            URLS[0]: routes[URLS[0]],
            FOLLOWUP_PDF_URL: (synthetic_pdf_bytes(), 200, "application/pdf"),
        }
        resumed, resumed_session = self.run_offline(resumed_routes)
        self.assertEqual(resumed["run_status"], "complete")
        self.assertEqual(resumed["pending_extractions"], 0)
        self.assertIn(FOLLOWUP_PDF_URL, resumed_session.calls)
        self.assertNotIn(self.scholar_url, resumed_session.calls)
        final_state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        final = next(iter(final_state["articles"].values()))
        self.assertFalse(final.get("PendingExtraction", False))
        self.assertEqual(final["AbstrakBersih"], PDF_ABSTRACT)
        self.assertEqual(final["StatusValidasi"], "manual_review")
        self.assertEqual(final["SourceURL"], FOLLOWUP_PDF_URL)
        self.assertEqual(final["DOI"], partial["DOI"])

    def test_non_valueerror_pdf_failure_keeps_html_and_records_extraction_error(self):
        self.config.max_results_per_plant = 1
        routes = self.routes()
        routes[URLS[0]] = (metadata_only_publisher_fixture(),)
        routes[FOLLOWUP_PDF_URL] = (synthetic_pdf_bytes(), 200, "application/pdf")
        with patch.object(toga, "extract_pdf_abstract", side_effect=RuntimeError("TEST ONLY synthetic PDF decoder failure")):
            report, session = self.run_offline(routes)
        self.assertEqual(report["run_status"], "complete")
        self.assertIn(FOLLOWUP_PDF_URL, session.calls)
        state = json.loads((self.output / "checkpoint.json").read_text(encoding="utf-8"))
        article = next(iter(state["articles"].values()))
        self.assertEqual(article["StatusValidasi"], "manual_review")
        self.assertEqual(article["AbstrakBersih"], PARTIAL_ABSTRACT)
        self.assertEqual(article["SourceURL"], URLS[0])
        self.assertEqual(article["DOI"], "10.9999/test-only-partial")
        self.assertTrue(article.get("ExtractionErrors"))
        self.assertIn("TEST ONLY synthetic PDF decoder failure", json.dumps(article["ExtractionErrors"]))
        saved = toga.read_csv(self.output / "artikel_toga.csv")[0]
        self.assertEqual(saved["AbstrakBersih"], PARTIAL_ABSTRACT)
        self.assertEqual(saved["StatusValidasi"], "manual_review")


class DeduplicationAndSplitsTests(unittest.TestCase):
    def test_transitive_duplicates_merge_all_plants_and_keep_all_provenance(self):
        records = [
            article_fixture("ATEST100", "Short test text A.", "FIXTURE TEST ONLY - A",
                            ["Jahe"], "10.9999/test-only-a", "ready"),
            article_fixture("ATEST200", "Short test text B.", "FIXTURE TEST ONLY - Bridge",
                            ["Kunyit"], "https://doi.org/10.9999/test-only-a", "manual_review"),
            article_fixture("ATEST300", "Short test text C.", "FIXTURE TEST ONLY - Bridge",
                            ["Pegagan"], "", "ready_manual"),
        ]
        original = copy.deepcopy(records)
        articles, matches, provenance = toga.deduplicate_articles(records)
        self.assertEqual(records, original)
        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0]["ArticleID"], "ATEST100")
        self.assertEqual(articles[0]["StatusValidasi"], "ready_manual")
        self.assertEqual(articles[0]["AbstrakBersih"], "Short test text C.")
        self.assertEqual(articles[0]["Tanaman"], ["Jahe", "Kunyit", "Pegagan"])
        self.assertEqual({row["Alasan"] for row in matches}, {"doi", "judul"})
        self.assertEqual({row["CandidateID"] for row in provenance}, {"ATEST100", "ATEST200", "ATEST300"})
        self.assertEqual({row["DuplicateGroup"] for row in provenance}, {"ATEST100"})

    def test_grouped_splits_keep_duplicates_together_and_are_deterministic(self):
        ids = [f"ATEST{i:03d}" for i in range(24)]
        groups = {aid: f"GROUP{i // 3:02d}" for i, aid in enumerate(ids)}
        splits = toga.make_article_splits(ids + ids[:3], groups, seed=17)
        self.assertEqual(set(splits), set(ids))
        self.assertEqual(set(splits.values()), {"train", "validation", "test"})
        self.assertEqual(splits, toga.make_article_splits(list(reversed(ids)), groups, seed=17))
        for group in set(groups.values()):
            assigned = {splits[aid] for aid in ids if groups[aid] == group}
            self.assertEqual(len(assigned), 1, f"Duplicate group {group} crossed a split")

    def test_too_few_independent_groups_cannot_be_split(self):
        with self.assertRaises(ValueError):
            toga.make_article_splits(["A", "B", "C"], {"A": "one", "B": "one", "C": "two"})


class AnnotationExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="toga-export-tests-", dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.article = article_fixture()
        self.article_path = self.folder / "articles.csv"
        toga.write_csv(self.article_path, [dict(self.article, Tanaman="Jahe; Kunyit")], toga.ARTICLE_COLUMNS)
        self.annotation_path = self.folder / "annotations.csv"
        _, self.rows = toga.prepare_rows([self.article], toga.Config())
        for row in self.rows:
            row.update(Label="B-HERB" if row["Token"] in {"Jahe", "kunyit"} else "O",
                       AnnotationStatus="reviewed")

    def write_and_export(self, rows, name="export"):
        toga.write_csv(self.annotation_path, rows, toga.ANNOTATION_COLUMNS)
        return toga.export_reviewed_dataset(self.annotation_path, self.article_path, self.folder / name)

    def test_blank_or_unreviewed_labels_cannot_be_exported(self):
        mutations = [
            {"Label": ""},
            {"AnnotationStatus": "unannotated"},
            {"AnnotationStatus": "draft"},
            {"Label": "", "SuggestedLabel": "B-HERB", "AnnotationStatus": "reviewed"},
        ]
        for number, mutation in enumerate(mutations):
            with self.subTest(mutation=mutation):
                rows = copy.deepcopy(self.rows)
                rows[0].update(mutation)
                with self.assertRaisesRegex(ValueError, "belum berlabel dan ditinjau"):
                    self.write_and_export(rows, f"invalid-{number}")
                self.assertFalse((self.folder / f"invalid-{number}" / "dataset_toga_model.csv").exists())

    def test_invalid_bio_unknown_labels_and_offsets_are_rejected(self):
        cases = [
            ({"Label": "I-HERB"}, "BIO"),
            ({"Label": "B-NOT_A_LABEL"}, "label tidak dikenal"),
            ({"StartChar": 1}, "offset/token"),
            ({"EndChar": 999}, "offset/token"),
            ({"Token": "invented-fixture-token"}, "offset/token"),
            ({"TokenID": 2}, "TokenID"),
        ]
        for number, (mutation, expected) in enumerate(cases):
            with self.subTest(mutation=mutation):
                rows = copy.deepcopy(self.rows)
                rows[0].update(mutation)
                with self.assertRaisesRegex(ValueError, expected):
                    self.write_and_export(rows, f"bad-format-{number}")

    def test_blank_sentence_ids_reject_export_even_with_consecutive_token_ids(self):
        for value in ("", "   "):
            with self.subTest(sentence_id=repr(value)):
                rows = copy.deepcopy(self.rows)
                for row in rows:
                    row["SentenceID"] = value
                with self.assertRaisesRegex(ValueError, "SentenceID"):
                    self.write_and_export(rows)
                self.assertFalse((self.folder / "export" / "dataset_toga_model.csv").exists())

    def test_deleting_a_token_cannot_make_an_export_look_complete(self):
        with self.assertRaisesRegex(ValueError, "kehilangan token"):
            self.write_and_export(self.rows[:-1])

    def test_deleting_all_tokens_of_an_accepted_article_is_rejected(self):
        second = article_fixture("ATEST002", "Pegagan.")
        toga.write_csv(self.article_path, [dict(self.article, Tanaman="Jahe; Kunyit"),
                                          dict(second, Tanaman="Pegagan")], toga.ARTICLE_COLUMNS)
        with self.assertRaisesRegex(ValueError, "Seluruh token hilang"):
            self.write_and_export(self.rows)

    def test_exact_three_column_model_export_retains_metadata_separately(self):
        report = self.write_and_export(self.rows)
        model_path = self.folder / "export" / "dataset_toga_model.csv"
        with model_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, ["SentenceID", "Token", "Label"])
            model_rows = list(reader)
        self.assertEqual(model_rows, [{key: str(row[key]) for key in ("SentenceID", "Token", "Label")}
                                     for row in self.rows])
        metadata_path = self.folder / "export" / "dataset_toga_model_metadata.csv"
        metadata = toga.read_csv(metadata_path)
        self.assertEqual(len(metadata), len(model_rows))
        for source, model_row, meta in zip(self.rows, model_rows, metadata):
            self.assertEqual(meta["SentenceID"], model_row["SentenceID"])
            self.assertEqual(meta["ArticleID"], self.article["ArticleID"])
            self.assertEqual(meta["TokenID"], str(source["TokenID"]))
            self.assertEqual(meta["URLArtikel"], self.article["URLArtikel"])
            self.assertEqual(meta["Judul"], self.article["Judul"])
            self.assertEqual(self.article["AbstrakBersih"][int(meta["StartChar"]):int(meta["EndChar"])], model_row["Token"])
        self.assertEqual(report, {"tokens": 4, "sentences": 1, "articles": 1,
                                  "model_columns": ["SentenceID", "Token", "Label"]})

    def test_changed_source_does_not_overwrite_existing_reviewed_annotations(self):
        toga.write_csv(self.annotation_path, self.rows, toga.ANNOTATION_COLUMNS)
        original = self.annotation_path.read_bytes()
        new_rows = copy.deepcopy(self.rows)
        aid = self.article["ArticleID"]
        with self.assertRaisesRegex(ValueError, "anotasi"):
            toga.preserve_annotations(self.annotation_path, new_rows,
                                      {aid: toga.digest("old text")}, {aid: toga.digest("changed text")})
        self.assertEqual(self.annotation_path.read_bytes(), original)

    def test_changed_annotated_abstract_leaves_every_saved_output_unchanged(self):
        output = self.folder / "preserved-output"
        config = toga.Config(output_dir=str(output))
        state = {"articles": {self.article["ArticleID"]: copy.deepcopy(self.article)},
                 "run_status": "complete", "errors": []}
        toga.save_outputs(state, config)
        annotation_path = output / "dataset_toga_anotasi.csv"
        toga.write_csv(annotation_path, self.rows, toga.ANNOTATION_COLUMNS)
        before = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
        changed = copy.deepcopy(state)
        changed["articles"][self.article["ArticleID"]].update(
            AbstrakAsli="Teks fixture berubah menjadi pegagan.",
            AbstrakBersih="Teks fixture berubah menjadi pegagan.",
            Judul="FIXTURE TEST ONLY - Changed source must not replace prior outputs",
        )
        with self.assertRaisesRegex(ValueError, "anotasi"):
            toga.save_outputs(changed, config)
        after = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
