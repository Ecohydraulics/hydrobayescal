"""Where the parameter sets of a calibration come from: the seeded prior sample and the log line of every active-learning run."""
import pickle

import numpy as np
import pytest

from hydroBayesCal.surrogate.bal_functions import (_seeded_global_generator, check_random_seed, draw_prior_sample,
                                                   new_point_message, seed_calibration, stored_random_seed)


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


# --------------------------------------------------------------------------- #
# the seed is checked, and set before the initial design
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [0, 7, 2 ** 32 - 1, np.int64(11), np.uint32(5)])
def test_an_integer_seed_in_range_is_accepted(seed):
    assert check_random_seed(seed) == int(seed)
    assert type(check_random_seed(seed)) is int
    assert check_random_seed(None) is None


@pytest.mark.parametrize("seed", [-1, 2 ** 32, 1.5, 7.0, "7", True])
def test_a_seed_numpy_cannot_take_is_refused(seed):
    """Before, NumPy refused it only when the prior sample was drawn, after the initial design had run, and 1.5 became 1."""
    with pytest.raises(ValueError, match="random_seed"):
        check_random_seed(seed)
    with pytest.raises(ValueError, match="random_seed"):
        seed_calibration(seed)
    with pytest.raises(ValueError, match="random_seed"):
        draw_prior_sample(_Design(), 5, seed)


def test_seed_calibration_seeds_the_global_generator_before_the_initial_design():
    """A random or Latin hypercube initial design draws from the global generator before the prior sample does."""
    assert seed_calibration(21) == 21
    first = np.random.random(4)
    seed_calibration(21)
    assert np.array_equal(first, np.random.random(4))


def _dictionary(tmp_path, **content):
    path = tmp_path / "BAL_dictionary.pkl"
    with open(path, "wb") as handle:
        pickle.dump(dict(prior=np.zeros((3, 2)), **content), handle)
    return path


def test_a_restart_without_a_seed_reuses_the_stored_one(tmp_path):
    path = _dictionary(tmp_path, random_seed=1234)
    assert stored_random_seed(path) == 1234
    assert seed_calibration(None, restart_dictionary=path) == 1234
    # a configured seed wins over the stored one
    assert seed_calibration(99, restart_dictionary=path) == 99


def test_a_restart_draws_a_seed_when_none_is_stored(tmp_path):
    """No dictionary yet, or one written by a release that stored no seed, or one that cannot be read."""
    old = _dictionary(tmp_path)
    broken = tmp_path / "broken.pkl"
    broken.write_bytes(b"not a pickle")
    for path in (tmp_path / "missing.pkl", old, broken):
        assert stored_random_seed(path) is None
        seed = seed_calibration(None, restart_dictionary=path)
        assert isinstance(seed, int) and 0 <= seed < 2 ** 32


def test_the_utility_of_a_group_of_candidates_leaves_the_callers_generator_alone():
    """With bal_n_jobs = 1 the groups are scored in the main process; restoring its state keeps the later draws the same as with workers."""
    np.random.seed(3)
    expected = np.random.random(3)
    np.random.seed(3)
    with _seeded_global_generator(17):
        inside = np.random.random(3)
    assert np.array_equal(np.random.random(3), expected)
    np.random.seed(0)
    with _seeded_global_generator(17):
        assert np.array_equal(np.random.random(3), inside)


def test_the_active_learning_runs_do_not_depend_on_bal_n_jobs(tmp_path):
    """Worker processes have generators of their own: without a seed per group of candidates, the utility was drawn unseeded."""
    from test_driver_end_to_end import _calibrate, _driver

    results = {}
    for n_jobs in (1, 2):
        driver = _driver("bal_telemac")
        scores = []
        message = driver.new_point_message

        def capture(sequential_design, new_tp, util_fun, message=message, scores=scores):
            scores.append(np.array(sequential_design.exploit_score, dtype=float))
            return message(sequential_design, new_tp, util_fun)

        driver.new_point_message = capture
        (tmp_path / str(n_jobs)).mkdir()
        model, bal = _calibrate("bal_telemac", tmp_path / str(n_jobs), ("WATER DEPTH",), "variables",
                                driver=driver, random_seed=5, bal_n_jobs=n_jobs)
        results[n_jobs] = (scores, model.model_evaluations, bal)

    (scores_1, runs_1, bal_1), (scores_2, runs_2, bal_2) = results[1], results[2]
    assert len(scores_1) == len(scores_2) == 1
    # the emulator may round differently with another number of threads in a worker, the sampling noise of the utility is far larger
    np.testing.assert_allclose(scores_1[0], scores_2[0], rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(runs_1, runs_2, rtol=1e-12)
    np.testing.assert_allclose(bal_1["posterior"][-1], bal_2["posterior"][-1], rtol=1e-6)
