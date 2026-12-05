"""Offline checks on the committed data/ samples and the download helper.

Every result in experiments/ came from data/bird_sample_150.json and
data/hotpot_sample_150.json, so these tests fail if either file changes.
If a change is intended, re-run the experiments and update the hashes below.

From the repository root:

    python -m unittest discover -s harness -t . -p "test_*.py"
"""

import collections
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pipelines.download_data import UNUSED_BIRD_DIRS, prune_unused

DATA = Path(__file__).resolve().parent.parent / "data"
BIRD = DATA / "bird_sample_150.json"
HOTPOT = DATA / "hotpot_sample_150.json"

SHA256 = {
    BIRD: "aed1f1baeb166b289fdadd03586cf676f25f2e1d3e7872ccbabdeeddba413712",
    HOTPOT: "0cf84f6b5f2a704d399f557ce5f6244341af8582d9cbe240edad8f6d2ec631c5",
}
BIRD_DBS = {
    "california_schools", "card_games", "codebase_community", "debit_card_specializing",
    "european_football_2", "financial", "formula_1", "student_club", "superhero",
    "thrombosis_prediction", "toxicology",
}


class SampleFileTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.bird = json.loads(BIRD.read_text(encoding="utf-8"))
        cls.hotpot = json.loads(HOTPOT.read_text(encoding="utf-8"))

    def test_files_match_the_versions_the_experiments_used(self):
        for path, expected in SHA256.items():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(digest, expected, f"{path.name} changed since the experiments ran")

    def test_bird_sample_is_stratified_by_difficulty(self):
        self.assertEqual(len(self.bird), 150)
        self.assertEqual(len({q["question_id"] for q in self.bird}), 150)
        counts = collections.Counter(q["difficulty"] for q in self.bird)
        self.assertEqual(counts, {"simple": 44, "moderate": 75, "challenging": 31})
        self.assertEqual({q["db_id"] for q in self.bird}, BIRD_DBS)
        for q in self.bird:
            self.assertTrue({"question_id", "db_id", "question", "evidence", "SQL"} <= set(q))

    def test_bird_bad_gold_question_was_swapped(self):
        ids = {q["question_id"] for q in self.bird}
        self.assertNotIn(1526, ids)
        self.assertIn(281, ids)

    def test_hotpot_sample_is_stratified_by_type(self):
        self.assertEqual(len(self.hotpot), 150)
        self.assertEqual(len({q["id"] for q in self.hotpot}), 150)
        counts = collections.Counter(q["type"] for q in self.hotpot)
        self.assertEqual(counts, {"bridge": 120, "comparison": 30})
        for q in self.hotpot:
            self.assertTrue(q["answer"])
            self.assertEqual(set(q["context"]), {"title", "sentences"})


class PruneTests(unittest.TestCase):

    def test_prune_removes_only_the_unused_dialect_dumps(self):
        with tempfile.TemporaryDirectory() as tmp:
            minidev = Path(tmp) / "minidev"
            for name in (*UNUSED_BIRD_DIRS, "MINIDEV"):
                (minidev / name).mkdir(parents=True)
                (minidev / name / "file.sql").write_text("x")
            removed = prune_unused(tmp)
            self.assertEqual(sorted(p.name for p in removed), sorted(UNUSED_BIRD_DIRS))
            self.assertEqual([p.name for p in minidev.iterdir()], ["MINIDEV"])
            self.assertEqual(prune_unused(tmp), [])


if __name__ == "__main__":
    unittest.main()
