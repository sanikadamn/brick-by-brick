"""Visibility must depend on depth rather than polygon submission order."""
import unittest
import numpy as np
from scripts.depth_render import rasterize_triangle


class DepthRenderTests(unittest.TestCase):
    def test_near_face_survives_later_large_far_face(self):
        near = np.array([[3., 3., 1.], [7., 3., 1.], [5., 7., 1.]])
        far = np.array([[0., 0., 2.], [10., 0., 2.], [5., 10., 2.]])
        outputs = []
        for order in [(near, far), (far, near)]:
            image = np.zeros((10, 10, 4), dtype=np.uint8)
            depth = np.full((10, 10), np.inf)
            for triangle in order:
                color = [255, 0, 0, 255] if triangle is near else [0, 0, 255, 255]
                rasterize_triangle(image, depth, triangle, color)
            np.testing.assert_array_equal(image[4, 5], [255, 0, 0, 255])
            outputs.append(image)
        np.testing.assert_array_equal(*outputs)

    def test_intersecting_faces_have_local_depth_order(self):
        image = np.zeros((10, 10, 4), dtype=np.uint8)
        depth = np.full((10, 10), np.inf)
        flat = np.array([[0., 0., 2.], [10., 0., 2.], [0., 10., 2.]])
        slope = np.array([[0., 0., 1.], [10., 0., 4.], [0., 10., 1.]])
        rasterize_triangle(image, depth, flat, [0, 0, 255, 255])
        rasterize_triangle(image, depth, slope, [255, 0, 0, 255])
        np.testing.assert_array_equal(image[1, 1], [255, 0, 0, 255])
        np.testing.assert_array_equal(image[1, 6], [0, 0, 255, 255])
