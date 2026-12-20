"""Keep the package description usable outside a repository checkout."""

import re
import unittest
from importlib.metadata import metadata
from pathlib import Path
from urllib.parse import urlsplit

import triton_guard

ROOT = Path(__file__).resolve().parents[1]


class TestPackageDescription(unittest.TestCase):
    def test_pypi_links(self):
        description = (ROOT / "PYPI.md").read_text(encoding="utf-8")
        links = re.findall(r"\]\(([^)]+)\)", description)
        self.assertTrue(links)
        for link in links:
            with self.subTest(link=link):
                url = urlsplit(link)
                self.assertEqual(url.scheme, "https")
                self.assertTrue(url.netloc)
                prefix = "/tgghzyh/triton-guard/blob/main/"
                if url.netloc == "github.com" and url.path.startswith(prefix):
                    self.assertTrue((ROOT / url.path.removeprefix(prefix)).is_file())

    def test_wheel_quick_start(self):
        if Path(triton_guard.__file__).resolve().is_relative_to(ROOT / "src"):
            self.skipTest("requires the installed wheel")
        package = metadata("triton-guard")
        self.assertEqual(package["Description-Content-Type"], "text/markdown")
        description = package["Description"]
        self.assertIn("python -m pip install triton-guard", description)
        self.assertEqual(
            description.strip(), (ROOT / "PYPI.md").read_text(encoding="utf-8").strip()
        )
