import unittest

import numpy as np

from examples.synthetic import ANCHORS, sample, scores
from src.livewire import segment, weights
from src.livewire.anchors import select_anchors


class LivewireTests(unittest.TestCase):
    def test_constant_image(self):
        for model in ("gaussian", "poisson", "variable"):
            v, h = weights(np.ones((8, 11)), model)
            self.assertEqual(v.shape, (7, 11))
            self.assertEqual(h.shape, (8, 10))
            np.testing.assert_allclose(v, 1)
            np.testing.assert_allclose(h, 1)

    def test_step_edge_prefers_travel_along_boundary(self):
        image = np.zeros((15, 11))
        image[8:] = 1
        for model in ("gaussian", "poisson", "variable"):
            v, h = weights(image, model)
            self.assertLess(h[7, 5], h[2, 5])
            np.testing.assert_allclose(v, weights(image.T, model)[1].T)

    def test_square_with_boundary_excluded(self):
        costs = weights(np.ones((6, 6)))
        mask, path = segment(*costs, [(1, 1), (1, 4), (4, 4), (4, 1)])
        self.assertEqual(path.sum(), 12)
        self.assertEqual(mask.sum(), 4)
        self.assertTrue(mask[2:4, 2:4].all())
        self.assertFalse((mask & path).any())

    def test_bad_inputs(self):
        image = np.ones((5, 5))
        with self.assertRaises(ValueError):
            weights(image, sigma=0)
        with self.assertRaises(ValueError):
            weights(-image, "poisson")
        for points in [[(0, 0)] * 3, [(0, 0), (1, 1), (5, 5)], []]:
            with self.assertRaises(ValueError):
                segment(*weights(image), points)

    def test_contour_spacing_includes_wraparound(self):
        contour = np.array([(0, 0), (0, 1), (0, 2), (1, 2),
                            (2, 2), (2, 1), (2, 0), (1, 0)])
        np.testing.assert_array_equal(select_anchors(contour, 0, 3), contour[[0, 3]])
        self.assertEqual(select_anchors(contour, 1000).shape, (0, 2))

    def test_synthetic_example(self):
        for model in ("gaussian", "poisson", "variable"):
            truth, image = sample(model)
            mask, path = segment(*weights(image, model), ANCHORS)
            self.assertTrue(path[tuple(np.array(ANCHORS).T)].all())
            self.assertGreater(scores(truth, mask)[0], 0.9)
