from __future__ import annotations

import unittest

import torch

from shadekit.concepts import choose_target, nouns_from_caption, select_target_from_embeddings
from shadekit.targets import TargetTable


class TestConcepts(unittest.TestCase):
    def test_nouns_skip_prefix_and_filter(self):
        tags = {
            "a": "DT", "dog": "NN", "running": "VBG", "in": "IN",
            "the": "DT", "grass": "NN", "photo": "NN",
        }
        caption = "a photography of a dog running in the grass photo"
        nouns = nouns_from_caption(caption, tagger=lambda toks: [(t, tags.get(t, "NN")) for t in toks])
        self.assertEqual(nouns, ["dog", "grass"])

    def test_target_rank_is_deterministic(self):
        cands = [f"c{i}" for i in range(10)]
        # candidate i gets similarity 1 - i/10
        embs = torch.zeros(10, 2)
        for i in range(10):
            embs[i] = torch.tensor([1.0 - i / 10, 0.1])
        concept = torch.tensor([[1.0, 0.1]])
        # ranks 5..10 are c4..c9; seed 678121 picks index 3 -> c7
        self.assertEqual(select_target_from_embeddings(concept, embs, cands), "c7")

    def test_uses_provided_embeddings(self):
        class FakeClip:
            def __init__(self):
                self.calls = 0
            def text_features(self, texts):
                self.calls += 1
                return torch.ones(1, 4)

        cands = [f"c{i}" for i in range(10)]
        embs = torch.eye(10, 4)
        table = TargetTable(concepts=cands, mapping={}, embeddings=embs)
        clip = FakeClip()
        out = choose_target("unmapped", cands, clip, table=table, candidate_embs=embs)
        self.assertIn(out, cands)
        self.assertEqual(clip.calls, 1)

    def test_small_candidate_list_falls_back_to_top(self):
        cands = ["cat", "dog", "car"]
        embs = torch.tensor([[1.0, 0.0], [0.8, 0.0], [0.1, 0.0]])
        concept = torch.tensor([[1.0, 0.0]])
        self.assertEqual(select_target_from_embeddings(concept, embs, cands), "cat")


if __name__ == "__main__":
    unittest.main()
