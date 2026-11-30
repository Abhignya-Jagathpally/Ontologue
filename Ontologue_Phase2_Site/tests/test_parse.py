import unittest

from webapp.parse import parse_fasta, validate, identity_bin


class ParseTests(unittest.TestCase):
    def test_plain_sequence(self):
        recs = parse_fasta("MKTAYIAK", 9606)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["id"], "query")
        self.assertEqual(recs[0]["taxon"], 9606)

    def test_ox_override(self):
        recs = parse_fasta(">p1 OX=10090\nACDE\n>p2\nFGHI", 9606)
        self.assertEqual(recs[0]["taxon"], 10090)
        self.assertEqual(recs[1]["taxon"], 9606)

    def test_validate_rejects_bad_residue(self):
        errs = validate([{"id": "x", "seq": "MKT1", "taxon": None}], 20, 5000)
        self.assertTrue(any("invalid" in e for e in errs))

    def test_identity_bins(self):
        self.assertEqual(identity_bin(-1), "no match")
        self.assertEqual(identity_bin(99), "95%+")
        self.assertEqual(identity_bin(10), "<30%")


if __name__ == "__main__":
    unittest.main()
