import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from PIL import Image

from assistant.library import Library, parse_topics
from assistant.view import write_html
from experiment1.detect import rank


class FakeEncoder:
    def texts(self, texts, query=False):
        return np.asarray([[1, 0] if "vision" in t.lower() else [0, 1] for t in texts], dtype="f")

    def images(self, images):
        return np.array([[1, 0]] * len(images), dtype="f")


def pdf(path, *texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        for text in texts:
            doc.new_page().insert_text((30, 30), text)
        doc.save(path)


class LibraryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lib = Library(self.root / "index.sqlite3")
        self.addCleanup(self.lib.close)
        mock = patch("assistant.library.encoder", return_value=FakeEncoder())
        mock.start()
        self.addCleanup(mock.stop)

    def test_incremental_and_deduplication(self):
        path = self.root / "test.PDF"
        pdf(path, "Language", "Vision", "Vision")
        self.assertEqual(self.lib.index(self.root, "paper")["indexed"], 1)
        self.assertEqual(self.lib.index(self.root, "paper")["skipped"], 1)
        hits = self.lib.search("paper", "vision", 3)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["page"], 2)
        self.assertIn("Vision", hits[0]["snippet"])
        path.unlink()
        self.assertEqual(self.lib.index(self.root, "paper")["removed"], 1)
        self.assertFalse(self.lib.search("paper", "vision", 1))

    def test_add_and_relocate(self):
        path = self.root / "test.pdf"
        pdf(path, "Vision")
        added = self.lib.organize(path, ["CV", "NLP"])
        target = self.root / "CV/test.pdf"
        self.assertFalse(added["errors"])
        self.assertTrue(target.exists())
        self.assertEqual(self.lib.search("paper", "vision", 1)[0]["path"], str(target))
        self.lib.organize(target, ["Vision"], self.root)
        hits = self.lib.search("paper", "vision", 2)
        self.assertEqual([h["path"] for h in hits], [str(self.root / "Vision/test.pdf")])

    def test_dry_run_collision_and_repeat(self):
        for folder in ("A", "B"):
            pdf(self.root / folder / "x.pdf", "Vision " + folder)
        args = (self.root, ["CV", "NLP"])
        preview = self.lib.organize(*args, dry_run=True)
        self.assertFalse((self.root / "CV").exists())
        applied = self.lib.organize(*args)
        self.assertEqual(preview["papers"], applied["papers"])
        self.assertEqual(len(list((self.root / "CV").glob("*.pdf"))), 2)
        self.lib.organize(*args)
        self.assertFalse((self.root / "CV/CV").exists())

    def test_broken_and_scanned_pdf(self):
        (self.root / "bad.pdf").write_bytes(b"bad")
        pdf(self.root / "empty.pdf", "")
        pdf(self.root / "valid.pdf", "Vision")
        result = self.lib.index(self.root, "paper")
        self.assertEqual((result["indexed"], len(result["errors"])), (1, 2))

    def test_image_and_html(self):
        path = self.root / "x.jpg"
        Image.new("RGB", (8, 8)).save(path)
        (self.root / "broken.png").write_bytes(b"bad")
        result = self.lib.index(self.root, "image")
        self.assertEqual(len(result["errors"]), 1)
        hits = self.lib.search("image", "vision", 1)
        self.assertEqual(hits[0]["path"], str(path))
        out = self.root / "demo.html"
        write_html(out, "search_image", "<test>", hits)
        self.assertIn("&lt;test&gt;", out.read_text())
        self.assertIn(path.as_uri(), out.read_text())

    def test_topics(self):
        for invalid in ("", "..", "../CV", "CV,.", "A\\B"):
            with self.assertRaises(ValueError):
                parse_topics(invalid)
        self.assertEqual(parse_topics(" CV， NLP, CV"), ["CV", "NLP"])


class OutputTest(unittest.TestCase):
    def test_ranking(self):
        pred, margin, order = rank(np.array([[1., 0], [0, .7], [.1, 1]]), np.zeros(3, int))
        self.assertEqual(list(order), [2, 1, 0])
        self.assertAlmostEqual(margin[2], .9)
        self.assertEqual(list(pred), [0, 1, 1])

    def test_deliverable(self):
        root = Path(__file__).resolve().parents[1] / "experiment1/results"
        rows = json.loads((root / "noisy_labels.json").read_text())
        with (root / "audit.csv").open(encoding="utf8") as f:
            audit = list(csv.DictReader(f))
        self.assertEqual(len(audit), 441)
        self.assertEqual(len(rows), 50)
        self.assertEqual(len({r["filename"] for r in rows}), 50)
        self.assertEqual(rows, [dict(filename=r["filename"], true_label=r["individual"])
                                for r in audit if r["selected"] == "1"])
        self.assertTrue(all(r["annotation_cls"] != r["individual"] for r in audit[:50]))


if __name__ == "__main__":
    unittest.main()
