"""Run small computational API checks and the binding regressions: python test.py."""
from pathlib import Path
import argparse
import importlib.util
import sys
import unittest

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    'binding_generator', ROOT / 'generator_files/generate_pybind.py')
generator = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = generator
spec.loader.exec_module(generator)


class ComputationalAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global np, brew
        import numpy as np
        import brewpy as brew
        cls.catalog = generator.scan_headers(ROOT / 'brew/include')

    def test_annotated_catalog_is_exposed(self):
        dynamics, models, filters, rfs, clustering, icp = self.catalog
        for package, definitions in ((brew.dynamics, dynamics), (brew.models, models),
                                     (brew.filters, filters), (brew.utils.clustering, clustering),
                                     (brew.utils.registration, icp)):
            for definition in definitions:
                with self.subTest(name=definition.name):
                    self.assertTrue(hasattr(package, definition.name))
        for model in models:
            primary = next(f for f in filters if f.dist == model.name)
            for algorithm in rfs:
                with self.subTest(density=model.name, rfs=algorithm.name):
                    tracker = getattr(brew.multiObjectTrackers, model.name + algorithm.name)(
                        getattr(brew.filters, primary.name)())
                    self.assertEqual(len(tracker.latest()), 0)
        for entry in generator.scan_python(ROOT / 'brew/include'):
            if entry['kind'] not in ('function', 'class', 'enum', 'library', 'registration', 'sample_cloud'):
                continue
            package = brew
            for part in entry['namespace'].split('.'):
                package = getattr(package, part)
            with self.subTest(name=entry['name']):
                self.assertTrue(hasattr(package, entry['name']))

    def gaussian_filter(self):
        f = brew.filters.EKF()
        f.set_dynamics(brew.dynamics.SingleIntegrator(1))
        f.set_process_noise(np.eye(2)*.1)
        f.set_measurement_noise(np.eye(1)*.5)
        f.set_measurement_jacobian(np.array([[1., 0.]]))
        return f

    def test_single_object_kalman_update(self):
        f = self.gaussian_filter()
        d = brew.models.Gaussian(np.array([0., 1.]), np.eye(2))
        predicted = f.predict(1., d)
        F = np.array([[1., 1.], [0., 1.]])
        P = F @ F.T + np.eye(2)*.1
        np.testing.assert_allclose(predicted.mean, [1., 1.])
        np.testing.assert_allclose(predicted.covariance, P)
        result = f.correct(np.array([[1.5]]), predicted)
        K = P[:, 0] / (P[0, 0] + .5)
        np.testing.assert_allclose(result.distribution.mean, np.array([1., 1.]) + K*.5)
        np.testing.assert_allclose(result.distribution.covariance, P - np.outer(K, P[0]))
        self.assertGreater(result.likelihood, 0.)

    def test_all_rfs_algorithms_complete_two_scans(self):
        births = brew.models.GaussianMixture()
        births.add_component(brew.models.Gaussian(np.array([0., 0.]), np.eye(2)), .3)
        for algorithm in self.catalog[3]:
            with self.subTest(algorithm=algorithm.name):
                tracker = getattr(brew.multiObjectTrackers, algorithm.name)(self.gaussian_filter())
                for method in algorithm.init_methods:
                    getattr(tracker, method)(brew.models.GaussianMixture())
                if hasattr(tracker, 'set_cardinality'):
                    tracker.set_cardinality(np.array([1., 0.]))
                    tracker.set_birth_cardinality(np.array([.7, .3]))
                if algorithm.binding['birth'] == 'terms':
                    tracker.set_birth_model(births, .3)
                else:
                    tracker.set_birth_model(births)
                tracker.set_prob_detection(.9)
                tracker.set_prob_survive(.99)
                tracker.set_clutter_rate(1.)
                tracker.set_clutter_density(.01)
                tracker.set_extract_threshold(0.)
                for k in range(2):
                    tracker.predict(k, 1.)
                    tracker.correct(np.array([[.1*k]]))
                    tracker.cleanup()
                    mixture = tracker.latest()
                    self.assertGreater(len(mixture), 0)
                    self.assertTrue(np.isfinite(mixture.weights).all())
                    for i in range(len(mixture)):
                        self.assertTrue(np.isfinite(mixture.component(i).mean).all())

    def test_nonlinear_measurement_callbacks(self):
        f = self.gaussian_filter()
        f.set_measurement_function(lambda x: np.array([x[0]**2]))
        f.set_measurement_jacobian(lambda x: np.array([[2*x[0], 0.]]))
        np.testing.assert_allclose(f.estimate_measurement(np.array([3., 1.])), [9.])
        np.testing.assert_allclose(f.get_measurement_matrix(np.array([3., 1.])), [[6., 0.]])

    def test_new_density_mixture_and_bernoulli_families(self):
        for name in ('GGIW', 'GGIWOrientation', 'IGGIW'):
            density = getattr(brew.models, name)(8., 2., np.zeros(4), np.eye(4), 10., np.eye(2))
            for kind, d in ((name, density), ('Trajectory'+name, getattr(brew.models, 'Trajectory'+name)(4, density, 3))):
                with self.subTest(density=kind):
                    mix = getattr(brew.models, kind+'Mixture')()
                    mix.add_component(d, .7)
                    averaged = brew.utils.fusion.arithmetic_average([mix, mix], [.25, .75])
                    self.assertAlmostEqual(sum(averaged.weights), .7)
                    fused = brew.utils.fusion.gci([mix, mix], [.25, .75])
                    self.assertEqual(len(fused), 1)
                    # Native GCI normalizes its resulting density mixture.
                    self.assertAlmostEqual(fused.weight(0), 1.)
                    np.testing.assert_allclose(fused.component(0).mean, d.mean)
                    b = getattr(brew.models, kind+'Bernoulli')(.8, d, 4)
                    self.assertEqual(b.id, 4)
                    self.assertEqual(b.clone().existence_probability, .8)
                    np.testing.assert_array_equal(b.distribution.mean, d.mean)

    def test_numerical_utilities(self):
        assignment = brew.utils.assignment.hungarian(np.array([[1., 5.], [4., 2.]]))
        self.assertEqual(assignment.assignments, [(0, 0), (1, 1)])
        self.assertEqual(assignment.total_cost, 3.)
        result = brew.utils.metrics.calculate_ospa([np.array([0., 0.])], [np.array([3., 4.])], 10., 2)
        self.assertEqual(result.distance, 5.)
        v = np.array([.1, -.2, .05])
        np.testing.assert_allclose(brew.utils.registration.so3.log(brew.utils.registration.so3.exp(v)), v)
        cloud = brew.utils.measurement_sampling.sample_sphere(2., 12)
        np.testing.assert_allclose(np.linalg.norm(cloud.points, axis=0), 2.)
        np.testing.assert_array_equal(brew.utils.elementary_symmetric_functions(np.array([2., 3.])), [1., 5., 6.])
        impulse = brew.dynamics.ImpulseModel(brew.models.ImpulsePrior(.2, .1),
                                           axis=np.array([1.]), velocity_indices=[1])
        prediction = impulse.prediction(np.array([[1., 2.], [0., 1.]]))
        np.testing.assert_allclose(prediction.mean_shift, [.2, .1])
        clusters = brew.utils.clustering.MahalanobisDBSCAN(1., 2).cluster(
            np.array([[0., .1, 10.], [0., .1, 10.]]), np.eye(2))
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0].shape, (2, 2))

    def test_annotated_dynamics_propagate_zero_state(self):
        for definition in self.catalog[0]:
            with self.subTest(dynamics=definition.name):
                arguments = [3 if kind == 'int' else .1 for _, kind in definition.args]
                motion = getattr(brew.dynamics, definition.name)(*arguments)
                state = np.zeros(len(motion.state_names()))
                result = motion.propagate(.1, state)
                self.assertEqual(result.shape, state.shape)
                np.testing.assert_allclose(result, state, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generator-only', action='store_true', help='Check annotations without a compiled extension')
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'),
        pattern='test_generator.py' if args.generator_only else 'test_*.py')
    if not args.generator_only:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ComputationalAPITests))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
