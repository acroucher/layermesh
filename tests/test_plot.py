import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from layermesh import mesh


class plotContourTestCase(unittest.TestCase):

    def setUp(self):
        dx = [10.] * 3
        dy = [10.] * 3
        dz = [10., 10., 10.]
        self.mesh = mesh.mesh(rectangular = (dx, dy, dz))
        self.vals = np.array([
            c.centre[0] + c.centre[1] + abs(c.centre[2])
            for c in self.mesh.cell
        ])

    def tearDown(self):
        plt.close('all')

    def test_layer_plot_contours_auto(self):
        fig, ax = plt.subplots()
        self.mesh.layer_plot(lay = 0, axes = ax, value = self.vals,
                             contours = True)
        self.assertGreater(len(ax.collections), 1)

    def test_layer_plot_contours_explicit_levels_and_labels(self):
        fig, ax = plt.subplots()
        levels = np.array([25., 35., 45.])
        self.mesh.layer_plot(lay = 0, axes = ax, value = self.vals,
                             contours = levels, contour_colour = 'red',
                             contour_linewidth = 1.2, contour_labels = True)
        self.assertGreater(len(ax.collections), 1)
        self.assertGreater(len(ax.texts), 0)

    def test_layer_plot_no_contours_by_default(self):
        fig, ax = plt.subplots()
        self.mesh.layer_plot(lay = 0, axes = ax, value = self.vals)
        self.assertEqual(len(ax.collections), 1)

    def test_slice_plot_contours_int_levels(self):
        fig, ax = plt.subplots()
        self.mesh.slice_plot(line = 'x', axes = ax, value = self.vals,
                             contours = 4)
        self.assertGreater(len(ax.collections), 1)

    def test_slice_plot_contours_with_nan_values(self):
        vals = self.vals.copy()
        vals[0] = np.nan
        fig, ax = plt.subplots()
        self.mesh.slice_plot(line = 'x', axes = ax, value = vals,
                             contours = True)
        self.assertGreater(len(ax.collections), 1)

    def test_contours_empty_levels_noop(self):
        fig, ax = plt.subplots()
        self.mesh.layer_plot(lay = 0, axes = ax, value = self.vals,
                             contours = [])
        self.assertEqual(len(ax.collections), 1)

    def test_contours_fewer_than_three_points_noop(self):
        m = mesh.mesh(rectangular = ([10., 10.], [10.], [10.]))
        vals = np.array([1., 2.])
        fig, ax = plt.subplots()
        m.layer_plot(lay = 0, axes = ax, value = vals, contours = True)
        self.assertEqual(len(ax.collections), 1)


if __name__ == '__main__':
    unittest.main()
