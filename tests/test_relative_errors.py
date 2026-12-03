"""The relative error terms of the observation variance: one share for every calibration target, or one per target.

A share of the measured value is an error for a target measured from a natural zero (water depth, velocity) and none for one measured from a datum: up to release 1.15 the default ``measurement_error = 0.10`` gave a water level of 816 m a.s.l. an error of 82 m.
"""
import numpy as np
import pytest

from hydroBayesCal import hysim
from hydroBayesCal.hysim import (HydroSimulations, is_interval_scale, largest_relative_share, relative_error_shares,
                                 relative_error_summary)


@pytest.fixture(autouse=True)
def _fresh_warnings(monkeypatch):
    """Every test sees the warnings that are given only once per session."""
    monkeypatch.setattr(hysim, "_DATUM_WARNINGS", set())


@pytest.mark.parametrize("name", ["FREE SURFACE", "free surface", "WATER_LEVEL", "Water Level", "BOTTOM",
                                  "BED ELEVATION", "BED_LEVEL", "ELEVATION Z", "TEMPERATURE", "temperature."])
def test_targets_measured_from_a_datum_are_recognized(name):
    assert is_interval_scale(name)


@pytest.mark.parametrize("name", ["WATER DEPTH", "WATER_DEPTH", "SCALAR VELOCITY", "VELOCITY U", "U_x",
                                  "TURBULENT ENERG.", "CUMUL BED EVOL", "BOTTOM SHEAR STRESS", "SAND RAT1"])
def test_targets_measured_from_a_natural_zero_are_not(name):
    assert not is_interval_scale(name)


def test_a_number_is_not_applied_to_a_target_measured_from_a_datum(caplog):
    with caplog.at_level("WARNING"):
        shares = relative_error_shares("measurement_error", 0.10, ["WATER DEPTH", "FREE SURFACE", "SCALAR VELOCITY"])
    assert shares.tolist() == [0.10, 0.0, 0.10]
    assert "not applied to FREE SURFACE" in caplog.text
    assert "81.6 m" in caplog.text


def test_a_share_of_zero_gives_no_warning(caplog):
    with caplog.at_level("WARNING"):
        shares = relative_error_shares("gpe_error", 0.0, ["FREE SURFACE"])
    assert shares.tolist() == [0.0]
    assert caplog.text == ""


def test_the_warning_is_given_once(caplog):
    """A multiflow calibration reads the calibration points once per flow."""
    with caplog.at_level("WARNING"):
        for _ in range(3):
            relative_error_shares("measurement_error", 0.10, ["WATER LEVEL"])
    assert caplog.text.count("not applied") == 1


def test_a_dict_gives_one_share_per_target_and_0_to_the_others():
    shares = relative_error_shares("measurement_error", {"water_depth": 0.10, "SCALAR VELOCITY": 0.15},
                                   ["WATER DEPTH", "SCALAR VELOCITY", "TURBULENT ENERG."])
    assert shares.tolist() == [0.10, 0.15, 0.0]


def test_a_dict_may_name_an_extraction_quantity_that_is_not_calibrated_now():
    """It may become a calibration target on a restart without editing the dict."""
    shares = relative_error_shares("measurement_error", {"WATER DEPTH": 0.1, "SCALAR VELOCITY": 0.2},
                                   ["WATER DEPTH"], ["WATER DEPTH", "SCALAR VELOCITY"])
    assert shares.tolist() == [0.1]


def test_a_dict_applies_a_share_to_a_target_measured_from_a_datum_with_a_warning(caplog):
    with caplog.at_level("WARNING"):
        shares = relative_error_shares("measurement_error", {"FREE SURFACE": 0.001}, ["FREE SURFACE"])
    assert shares.tolist() == [0.001]
    assert "measured from a datum" in caplog.text


def test_a_misspelt_target_is_refused():
    """It would get 0 without a word, and the target it was meant for 0 as well."""
    with pytest.raises(ValueError, match="WATER DEPHT"):
        relative_error_shares("measurement_error", {"WATER DEPHT": 0.1}, ["WATER DEPTH"], ["WATER DEPTH"])


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), "0.1", None, True, {"WATER DEPTH": -1.0},
                                   {"WATER DEPTH": "0.1"}])
def test_a_share_that_is_no_finite_number_of_at_least_0_is_refused(value):
    with pytest.raises(ValueError, match="measurement_error"):
        relative_error_shares("measurement_error", value, ["WATER DEPTH"])


class _Model(HydroSimulations):
    def run_multiple_simulations(self, *args, **kwargs):
        pass

    def output_processing(self, *args, **kwargs):
        pass


def _model(tmp_path, level_error=0.02, **options):
    """Two calibration points, water depth and water level, with an <target>_ERROR of 0.01 and ``level_error``."""
    points = tmp_path / "calibration-points.csv"
    points.write_text("Point,X,Y,WATER DEPTH_DATA,WATER DEPTH_ERROR,FREE SURFACE_DATA,FREE SURFACE_ERROR\n"
                      f"P1,0,0,1.0,0.01,816.0,{level_error}\n"
                      f"P2,1,0,2.0,0.01,815.5,{level_error}\n")
    return _Model(res_dir=str(tmp_path), calibration_pts_file_path=str(points),
                  calibration_quantities=["WATER DEPTH", "FREE SURFACE"],
                  extraction_quantities=["WATER DEPTH", "FREE SURFACE"], **options)


def test_the_variance_of_a_water_level_comes_from_its_error_column(tmp_path):
    model = _model(tmp_path, measurement_error=0.10)

    # interleaved per point: [depth P1, level P1, depth P2, level P2]
    expected = np.array([0.1 ** 2 + 0.01 ** 2, 0.02 ** 2, 0.2 ** 2 + 0.01 ** 2, 0.02 ** 2])
    np.testing.assert_allclose(model.variances, expected)
    np.testing.assert_allclose(model.measurement_errors, [0.1, 0.0, 0.2, 0.0])
    assert model.relative_error_shares["measurement_error"] == {"WATER DEPTH": 0.10, "FREE SURFACE": 0.0}


def test_every_term_takes_a_share_per_target(tmp_path):
    model = _model(tmp_path, measurement_error={"WATER DEPTH": 0.05}, model_structural_error={"WATER DEPTH": 0.1},
                   gpe_error=0.0)

    depth = np.array([1.0, 2.0])
    np.testing.assert_allclose(model.variances[0::2], (0.05 * depth) ** 2 + (0.1 * depth) ** 2 + 0.01 ** 2)
    np.testing.assert_allclose(model.variances[1::2], 0.02 ** 2)


def test_a_water_level_without_an_error_column_is_refused_before_any_simulation(tmp_path):
    """Its variance came from the share of 816 m up to release 1.15. The inference refused a variance of 0 only after the initial design had been simulated."""
    with pytest.raises(ValueError, match=r"variance is 0 at 2 calibration point\(s\): P1 \(FREE SURFACE\), P2 \(FREE SURFACE\)"):
        _model(tmp_path, level_error=0.0, measurement_error=0.10, complete_bal_mode=True)
    with pytest.raises(ValueError, match="measured from a datum"):
        _model(tmp_path, level_error=0.0, measurement_error=0.10, only_bal_mode=True)
    # the initial runs alone use no variance
    _model(tmp_path, level_error=0.0, measurement_error=0.10)


def test_a_target_given_twice_in_a_dict_is_refused():
    with pytest.raises(ValueError, match="twice"):
        relative_error_shares("measurement_error", {"WATER DEPTH": 0.1, "water_depth": 0.2}, ["WATER DEPTH"])


def test_a_bad_share_is_refused_before_any_simulation(tmp_path):
    with pytest.raises(ValueError, match="WATER DEPHT"):
        _model(tmp_path, measurement_error={"WATER DEPHT": 0.1})


def test_the_log_line_names_the_shares_that_differ(tmp_path):
    model = _model(tmp_path, measurement_error=0.10, gpe_error={"WATER DEPTH": 0.02})

    assert relative_error_summary(model) == ("gpe_error=0.020 (FREE SURFACE: 0.000), "
                                             "measurement_error=0.100 (FREE SURFACE: 0.000), "
                                             "model_structural_error=0.000")
    assert largest_relative_share(model, "gpe_error") == pytest.approx(0.02)
    assert largest_relative_share(model, "model_structural_error") == 0.0


def test_the_log_helpers_read_a_model_that_has_not_resolved_its_shares():
    """A model built without calibration points, or a stand-in that only carries the configured values."""
    class Configured:
        gpe_error = {"WATER DEPTH": 0.03}
        measurement_error = 0.10
        model_structural_error = 0.0

    assert largest_relative_share(Configured(), "gpe_error") == pytest.approx(0.03)
    assert "measurement_error=0.100" in relative_error_summary(Configured())
