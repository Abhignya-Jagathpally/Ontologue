import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ClaimBoundaryTests(unittest.TestCase):
    def test_readme_refuses_sota(self):
        text = (ROOT / "README.md").read_text()
        self.assertIn("SOTA", text)
        self.assertIn("not established", text.lower())

    def test_does_not_import_live_webapp(self):
        # Phase II must not depend on the hosted PFA cafa6.webapp module.
        for path in (ROOT / "webapp").rglob("*.py"):
            src = path.read_text()
            self.assertNotIn("cafa6.webapp", src)
            self.assertNotIn("from cafa6 import webapp", src)

    def test_default_port_differs_from_live(self):
        src = (ROOT / "webapp" / "app.py").read_text()
        self.assertIn("default=7861", src)


if __name__ == "__main__":
    unittest.main()
