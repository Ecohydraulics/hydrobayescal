"""Where the parameter sets of a calibration come from: the seeded prior sample and the log line of every active-learning run."""
import numpy as np
import pytest

from hydroBayesCal.surrogate.bal_functions import draw_prior_sample, new_point_message


class _Design:
    """Draws like bayesvalidrox with chaospy's random rule: from NumPy's global generator."""
    sampling_method = "sobol"

    def generate_samples(self, n_samples):
        return np.random.random((int(n_samples), 2))


def test_a_seed_repeats_the_prior_sample():
    first, seed = draw_prior_sample(_Design(), 50, 7)
    second, _ = draw_prior_sample(_Design(), 50, 7)
    other, _ = draw_prior_sample(_Design(), 50, 8)
    assert seed == 7
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_without_a_seed_one_is_drawn_and_repeats_the_sample():
    first, seed = draw_prior_sample(_Design(), 20, None)
    assert isinstance(seed, int) and 0 <= seed < 2 ** 32
    again, _ = draw_prior_sample(_Design(), 20, seed)
    assert np.array_equal(first, again)


def test_the_log_names_the_prior_sample_as_the_source_of_an_active_learning_run():
    class SD:
        candidates = np.zeros((2000, 2))
        do_tradeoff = False
    message = new_point_message(SD(), np.array([[1.5, 8.0]]), "dkl")
    assert "best of 2000 candidate parameter sets of the prior sample" in message
    assert "'dkl'" in message and "not from the posterior" in message
    assert "rejection sampling" not in message
    SD.do_tradeoff = True
    assert "half utility, half distance" in new_point_message(SD(), np.array([[1.5, 8.0]]), "dkl")
    assert "farthest from the runs already made" in new_point_message(SD(), np.array([[1.5, 8.0]]), "global_mc")
    assert "Sobol sequence" in new_point_message(SD(), np.array([[1.5, 8.0]]), "")


def test_a_seeded_calibration_repeats_its_prior_sample_and_stores_the_seed(tmp_path):
    from test_driver_end_to_end import _calibrate

    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    _, first = _calibrate("bal_telemac", tmp_path / "a", ("WATER DEPTH",), "variables", random_seed=11)
    _, second = _calibrate("bal_telemac", tmp_path / "b", ("WATER DEPTH",), "variables", random_seed=11)
    assert first["random_seed"] == second["random_seed"] == 11
    assert np.array_equal(first["prior"], second["prior"])
    assert np.array_equal(first["posterior"][0], second["posterior"][0])
