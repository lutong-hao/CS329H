import unittest

import numpy as np

from preference.semantic_geometry import COORDINATES, analyze, directions


def fixture():
    # Two orthogonal concepts; diagonal H = diag(4, 1, 0).
    positive = np.array([[[1., 0., 0.]] * 4, [[0., 1., 0.]] * 4])
    return dict(positive=positive, negative=-positive,
        concept_names=np.array(["x", "y"]), gradients=np.array([[2., 1., 0.], [2., -1., 0.]]),
        anchor_prompt_ids=np.array(["a", "b"]), direction_coordinates=np.array(COORDINATES),
        gradient_coordinates=np.array(COORDINATES), direction_encoder=np.array("fixture-v1"),
        gradient_encoder=np.array("fixture-v1"))


class SemanticGeometryTests(unittest.TestCase):
    def test_known_quadratic_and_signed_derivative(self):
        data = fixture()
        report = analyze(data, draws=20)
        u, _ = directions(data["positive"], data["negative"])
        h = data["gradients"].T @ data["gradients"] / 2
        np.testing.assert_allclose([c["sensitivity"] for c in report["concepts"]], np.diag(u @ h @ u.T))
        self.assertEqual(report["concepts"][0]["signed_derivative"], 2.)
        self.assertEqual(report["concepts"][1]["signed_derivative"], 0.)
        self.assertAlmostEqual(report["concepts"][0]["isotropic_enrichment"], 2.4)

    def test_sign_flip_changes_sign_not_sensitivity(self):
        data = fixture()
        original = analyze(data, draws=20)["concepts"][0]
        data["positive"], data["negative"] = data["negative"], data["positive"]
        flipped = analyze(data, draws=20)["concepts"][0]
        self.assertEqual(original["sensitivity"], flipped["sensitivity"])
        self.assertEqual(original["signed_derivative"], -flipped["signed_derivative"])

    def test_prompt_weighting_is_invariant_to_duplicate_anchors(self):
        data = fixture()
        expected = analyze(data, draws=20)
        data["gradients"] = data["gradients"][[0, 0, 0, 1]]
        data["anchor_prompt_ids"] = np.array(["a", "a", "a", "b"])
        self.assertEqual(expected["concepts"], analyze(data, draws=20)["concepts"])

    def test_coordinate_and_checkpoint_mismatch_rejected(self):
        for key, value in [("gradient_coordinates", "pooled"), ("gradient_encoder", "different")]:
            data = fixture()
            data[key] = np.array(value)
            with self.assertRaises(ValueError):
                analyze(data, draws=20)

    def test_degenerate_axis_rejected(self):
        data = fixture()
        data["negative"] = data["positive"].copy()
        with self.assertRaises(ValueError):
            analyze(data, draws=20)

    def test_teacher_student_projection_and_incomplete_inputs(self):
        data = fixture()
        data.update(teacher=np.array([[1., 0., 0.], [1., 0., 0.]]),
                    student=np.array([[0., 1., 0.], [0., 1., 0.]]),
                    pair_prompt_ids=np.array(["a", "b"]), pair_coordinates=np.array(COORDINATES),
                    pair_encoder=np.array("fixture-v1"))
        result = analyze(data, draws=20)
        self.assertEqual([c["teacher_minus_student_projection"] for c in result["concepts"]], [1., -1.])
        del data["pair_encoder"]
        with self.assertRaises(ValueError):
            analyze(data, draws=20)

    def test_bank_structure(self):
        import json
        from pathlib import Path
        bank = json.loads((Path(__file__).resolve().parents[1] / "preference/semantic_concepts.json").read_text())
        self.assertEqual(len(bank["concepts"]), 8)
        for concept in bank["concepts"]:
            self.assertEqual(len(concept["pairs"]), 8)
            for pair in concept["pairs"]:
                self.assertNotEqual(pair["positive"], pair["negative"])


if __name__ == "__main__":
    unittest.main()
