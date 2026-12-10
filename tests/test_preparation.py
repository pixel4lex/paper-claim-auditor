"""Check complete PDF coverage and reproducibility of stable evidence IDs."""

import json
import unittest
from pathlib import Path

try:
    import pymupdf
except ImportError:
    pymupdf = None


@unittest.skipIf(pymupdf is None, "Install requirements-prep.txt for PDF checks")
class PreparationTests(unittest.TestCase):
    def test_all_pdf_blocks_and_pages_preserved(self):
        for pid in ("P08", "P24", "P12"):
            with self.subTest(paper=pid):
                paper = json.loads(Path(f"data/papers/{pid}.json").read_text())
                actual = {(b["page"], b["text"]) for b in paper["blocks"]}
                with pymupdf.open(paper["source_pdf"]) as pdf:
                    self.assertEqual(paper["page_count"], len(pdf))
                    for number, page in enumerate(pdf, 1):
                        for block in page.get_text("blocks"):
                            if block[4].strip():
                                self.assertIn((number, block[4].strip()), actual)

    def test_rebuild_preserves_entire_representation(self):
        from scripts.enrich_p08 import enrich as enrich_p08
        from scripts.enrich_p24 import enrich as enrich_p24
        from scripts.prepare_p12 import extract as extract_p12
        from scripts.prepare_papers import extract

        for pid, filename, enrich in [
            ("P08", "8.pdf", enrich_p08),
            ("P24", "24.pdf", enrich_p24),
            ("P12", "12.pdf", None),
        ]:
            with self.subTest(paper=pid):
                rebuilt = (
                    enrich(extract(Path(filename), pid)) if enrich else extract_p12(Path(filename))
                )
                saved = json.loads(Path(f"data/papers/{pid}.json").read_text())
                # P12 was extracted with 1.26.6; the installed version is recorded truthfully.
                self.assertEqual(
                    rebuilt.pop("extractor").split()[0], saved.pop("extractor").split()[0]
                )
                self.assertEqual(rebuilt, saved)
