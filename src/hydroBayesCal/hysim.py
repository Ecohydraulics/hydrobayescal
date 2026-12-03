"""
Core code for coupling any hydrodynamic simulation software with the main script for GPE surrogate model construction
and Bayesian Active Learning .

Author: Andres Heredia M.Sc.

"""
import os
import csv
import json
import pickle
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from datetime import datetime

from hydroBayesCal.utils.config_logging import logger, logger_error, logger_warn, setup_file_logging

#: Name of the detailed results table in ``restart_data``: every extracted quantity for every run x calibration point, whichever calibration targets were active when the run was simulated.
DETAILED_OUTPUTS_FILE = "detailed-model-outputs.csv"

#: Values of ``multitask_selection``, i.e. of ``sampling['multitask_selection']`` in a configuration.
MULTITASK_SELECTIONS = ("variables", "locations", "all", "SO_sequential")

#: Name of the results folder in ``res_dir`` when no ``calibration_case`` is given.
RESULTS_FOLDER = "auto-saved-results-HydroBayesCal"


def results_folder_name(calibration_case=None):
    """Name of the results folder in ``res_dir`` for one calibration case.

    Without a case the folder is ``auto-saved-results-HydroBayesCal``, the name of every release before 1.12.0, so earlier results stay restartable with ``only_bal_mode``. A case name is appended, ``auto-saved-results-HydroBayesCal_<case>``, so that several calibrations of one model (other parameters, other targets) keep their results, surrogates and restart data apart.

    Parameters
    ----------
    calibration_case : str, optional
        ``calibration['calibration_case']`` of the configuration.

    Raises
    ------
    ValueError
        If the name contains a path separator, which would put the results outside ``res_dir``.
    """
    if calibration_case is None or not str(calibration_case).strip():
        return RESULTS_FOLDER
    case = str(calibration_case).strip()
    if any(sep in case for sep in ("/", "\\", os.sep)) or case in (".", ".."):
        raise ValueError(f"calibration_case {case!r} must be a folder name, not a path.")
    return f"{RESULTS_FOLDER}_{case}"


#: The relative terms of the observation variance and their defaults. Each is a share of the measured value, given as one number for every calibration target or as a dict with one share per target (:func:`relative_error_shares`).
RELATIVE_ERROR_TERMS = {"gpe_error": 0.0, "measurement_error": 0.10, "model_structural_error": 0.0}

#: Calibration targets measured from a datum (sea level, a reference level, 0 degrees Celsius) instead of from a natural zero. A share of the measured value is no error for them: 0.10 of a water level of 816 m a.s.l. is 82 m, and a temperature near 0 degrees Celsius would get no error at all. A number given for a relative error term is therefore not applied to them (:func:`relative_error_shares`). Names are compared without regard to case, underscores and a trailing period.
INTERVAL_SCALE_TARGETS = ("FREE SURFACE", "WATER LEVEL", "BOTTOM", "BED ELEVATION", "BED LEVEL", "ELEVATION Z",
                          "TEMPERATURE", "WATER TEMPERATURE")


#: Warnings about a share and targets measured from a datum that have been given, so that a multiflow calibration, which reads the calibration points once per flow, gives each once.
_DATUM_WARNINGS = set()


def _warn_once(message):
    if message not in _DATUM_WARNINGS:
        _DATUM_WARNINGS.add(message)
        logger_warn.warning(message)


def _target_key(name):
    """A calibration target name for comparisons: case, underscores, repeated spaces and a trailing period do not count."""
    return " ".join(str(name).replace("_", " ").rstrip(".").upper().split())


def is_interval_scale(target):
    """Whether a calibration target is measured from a datum, see :data:`INTERVAL_SCALE_TARGETS`.

    Parameters
    ----------
    target : str
        Name of the calibration target, e.g. ``"FREE SURFACE"`` or ``"WATER_LEVEL"``.

    Returns
    -------
    bool
    """
    return _target_key(target) in {_target_key(name) for name in INTERVAL_SCALE_TARGETS}


def _share(term, value, target=None):
    """One share of a relative error term, checked: a finite number of at least 0."""
    where = f"calibration['{term}']" + (f"['{target}']" if target is not None else "")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{where} is {value!r}; a share of the measured value has to be a number of at least 0, "
                         f"or, for the whole term, a dict with one share per calibration target.")
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{where} is {value}; a share of the measured value has to be a finite number of at least 0.")
    return value


def relative_error_shares(term, value, calibration_quantities, extraction_quantities=None):
    """The share of the measured value that one relative error term gives each calibration target.

    The observation variance adds three relative terms, ``measurement_error``, ``gpe_error`` and ``model_structural_error``, to the absolute ``<target>_ERROR`` column of the calibration-points file. A share of the measured value is a sensible error for a target measured from a natural zero (water depth, velocity, turbulent kinetic energy), and no error at all for one measured from a datum (:data:`INTERVAL_SCALE_TARGETS`): up to release 1.15, the default ``measurement_error = 0.10`` gave a water level of 816 m a.s.l. an error of 82 m, which took the water level out of the calibration.

    Parameters
    ----------
    term : str
        Name of the term, for the messages: ``"measurement_error"``, ``"gpe_error"`` or ``"model_structural_error"``.
    value : float or dict
        A number is the share of every calibration target on a ratio scale; a target measured from a datum gets 0 instead, and a warning says so once. A dict gives one share per calibration target, e.g. ``{"WATER DEPTH": 0.10, "SCALAR VELOCITY": 0.15}``; its keys are matched without regard to case, underscores and a trailing period, and a target it does not name gets 0. A share that a dict gives a target measured from a datum is applied, with a warning.
    calibration_quantities : list of str
        The calibration targets, in the column order of the observations.
    extraction_quantities : list of str, optional
        A dict may also name extraction quantities, which can become calibration targets on a restart (``only_bal_mode``) without editing the dict.

    Returns
    -------
    numpy.ndarray
        One share per calibration target, in the order of ``calibration_quantities``.

    Raises
    ------
    ValueError
        If a share is not a finite number of at least 0, or a key of a dict names neither a calibration nor an extraction quantity (a misspelt target would otherwise get 0 without a word).
    """
    targets = list(calibration_quantities or [])
    if isinstance(value, dict):
        known = {_target_key(name) for name in targets + list(extraction_quantities or [])}
        given = {}
        for key, share in value.items():
            if _target_key(key) in given:
                raise ValueError(f"calibration['{term}'] gives '{key}' twice, under names that differ only in case, "
                                 f"underscores or a trailing period.")
            if _target_key(key) not in known:
                raise ValueError(
                    f"calibration['{term}'] gives a share for '{key}', which is neither a calibration nor an "
                    f"extraction quantity ({', '.join(targets + list(extraction_quantities or []))}).")
            given[_target_key(key)] = _share(term, share, key)
        shares = np.array([given.get(_target_key(target), 0.0) for target in targets])
        on_datum = [target for target, share in zip(targets, shares) if share > 0.0 and is_interval_scale(target)]
        if on_datum:
            _warn_once(
                f"calibration['{term}'] applies a share of the measured value to {', '.join(on_datum)}, which "
                f"{'is' if len(on_datum) == 1 else 'are'} measured from a datum (an elevation or a temperature): the "
                f"error then depends on where the datum lies. An error in physical units belongs in the "
                f"<target>_ERROR column of the calibration-points file.")
        return shares

    share = _share(term, value)
    on_datum = [target for target in targets if is_interval_scale(target)]
    if share > 0.0 and on_datum:
        _warn_once(
            f"calibration['{term}'] = {share:g} is a share of the measured value and is not applied to "
            f"{', '.join(on_datum)}: {'it is' if len(on_datum) == 1 else 'they are'} measured from a datum (an "
            f"elevation or a temperature), where a share is no error ({share:g} of 816 m a.s.l. would be "
            f"{share * 816:.4g} m). The error of {'this target' if len(on_datum) == 1 else 'these targets'} comes from "
            f"the <target>_ERROR column alone. Releases up to 1.15 applied the share. To apply one anyway, give "
            f"calibration['{term}'] as a dict, e.g. {{'{on_datum[0]}': 0.001}}.")
    return np.array([0.0 if is_interval_scale(target) else share for target in targets])


def _shares_of(model, term):
    """The shares of one relative error term per calibration target of a model, or ``None`` if it has not resolved them."""
    resolved = getattr(model, "relative_error_shares", None) or {}
    shares = resolved.get(term)
    return None if shares is None else dict(shares)


def largest_relative_share(model, term):
    """The largest share that a relative error term gives any calibration target of a model.

    The drivers use it to tell whether a term is in use at all, for instance whether ``gpe_error`` would count the emulator uncertainty a second time.

    Parameters
    ----------
    model : HydroSimulations or MultiflowModel
        A model that has read its calibration points.
    term : str
        ``"measurement_error"``, ``"gpe_error"`` or ``"model_structural_error"``.

    Returns
    -------
    float
    """
    shares = _shares_of(model, term)
    if shares is None:
        value = getattr(model, term, RELATIVE_ERROR_TERMS[term])
        return max(map(float, value.values()), default=0.0) if isinstance(value, dict) else float(value)
    return max(shares.values(), default=0.0)


def relative_error_summary(model):
    """The relative error terms of a model for the log, e.g. ``gpe_error=0.000, measurement_error=0.100 (FREE SURFACE: 0.000)``.

    A term that gives every calibration target the same share is written as one number; otherwise the most common share (of equally common ones, that of the first target) is written, followed by the targets that differ from it.

    Parameters
    ----------
    model : HydroSimulations or MultiflowModel
        A model that has read its calibration points.

    Returns
    -------
    str
    """
    parts = []
    for term, default in RELATIVE_ERROR_TERMS.items():
        shares = _shares_of(model, term)
        if not shares:
            value = getattr(model, term, default)
            parts.append(f"{term}={value}" if isinstance(value, dict) else f"{term}={float(value):.3f}")
            continue
        values = list(shares.values())
        # The most common share; among equally common ones, that of the first target.
        common = max(values, key=lambda share: (values.count(share), -values.index(share)))
        others = [f"{target}: {share:.3f}" for target, share in shares.items() if share != common]
        parts.append(f"{term}={common:.3f}" + (f" ({', '.join(others)})" if others else ""))
    return ", ".join(parts)


class HydroSimulations(ABC):
    def __init__(
            self,
            control_file = "control.cas",
            model_dir="",
            res_dir="",
            calibration_pts_file_path="",
            n_cpus=int(),
            init_runs=1,
            calibration_parameters=None,
            param_values=None,
            calibration_quantities=None,
            extraction_quantities=None,
            dict_output_name='extraction-data',
            user_param_values=False,
            max_runs=1,
            complete_bal_mode=False,
            only_bal_mode=False,
            check_inputs=False,
            delete_complex_outputs=True,
            validation=False,
            multitask_selection="variables",
            gpe_error=0.0,
            measurement_error=0.10,
            model_structural_error=0.0,
            calibration_case=None,
            *args,
            **kwargs,
    ):
        """
        Constructor of the HydroSimulations class to manage and run hydrodynamic simulations within the context of
        Bayesian Calibration using a Gaussian Process Emulator (GPE). The class is designed to handle simulation setup,
        execution, and result storage while managing calibration parameters and Bayesian Active Learning (BAL) iterations.

        Parameters
        ----------
        control_file : str
            Name of the file that controls the full complexity model simulation (default is "control.cas" as an example for Telemac).
        model_dir : str
            Full complexity model directory where all simulation files (mesh, control file, boundary conditions) are located.
        res_dir : str
            Directory where a subfolder called "auto-saved-results-HydroBayesCal" will be created to store all the result files. In this directory, the results of the calibration
            process will be stored according to the calibration quantity name. Addiionally, subfolders for plots, surrogate models, and restart data will be created.
        calibration_pts_file_path : str or optional
            File path to the calibration points data file. Please check documentation for further details of the file format.
        n_cpus : int
            Number of CPUs to be used for parallel processing (if available).
        init_runs : int
            Initial runs of the full complexity model (before Bayesian Active Learning).
        calibration_parameters : list of str
            Names of the considered calibration parameters (e.g. roughness coefficients, empirical constants, turbulent viscosity, etc).
        param_values : list
            Value ranges considered for parameter sampling. Example: [[min1, max1], [min2, max2], ...].
        calibration_quantities : list of str
            Names of the calibration targets (model outputs) used for calibration. These quantities usually correspond to the measured values for calibration purposes.
            Example: ['WATER DEPTH'] for a single quantity.
            Example: ['WATER DEPTH', 'SCALAR VELOCITY'] for multiple quantities.
        extraction_quantities : list of str
            Names of the quantities to be extracted from the model output files. Generally, the same or more than the calibration_quantities. These quantities will be extracted from the model.
            Example: ``calibration_quantities = ['WATER DEPTH']`` (WATER DEPTH as calibration parameter).
            Example: ``extraction_quantities = ['WATER DEPTH', 'SCALAR VELOCITY', 'TURBULENT ENERG', 'VELOCITY U', 'VELOCITY V']``.
            Any of these additional quantities can be used for calibration purposes when restarting the
            calibration process with ``only_bal_mode = True``.
        dict_output_name : str
            Base name for output dictionary files where the outputs are saved as .json files.
            This dictionary will be saved in the calibration-data subfolder for the considered calibration target.
        parameter_sampling_method : str
            Method used for sampling parameter values during the calibration process. The available options are:
            - "random"           : Random sampling.
            - "latin_hypercube"  : Latin Hypercube Sampling (LHS).
            - "sobol"            : Sobol sequence sampling.
            - "halton"           : Halton sequence sampling.
            - "hammersley"       : Hammersley sequence sampling.
            - "chebyshev"        : Chebyshev nodes.
            - "grid"             : Grid-based sampling.
            - "user"             : User-defined sampling.

            Example::

                parameter_sampling_method = "sobol"  # Uses Sobol sequence sampling.

            If "user" is selected, a ``.csv`` file containing user-defined collocation points must be provided
            in the restart data folder. The file should follow this format::

                param1    param2    param3    param4    param5
                0.148     0.770     0.014     0.014     0.700
                0.066     0.066     0.066     0.066     0.066

        max_runs : int
            Maximum (total) number of model simulations, including initial runs and Bayesian Active Learning iterations.
        complete_bal_mode : bool, optional (Default: True)
            - If True: Bayesian Active Learning (BAL) is performed after the initial runs, enabling a complete surrogate‐assisted calibration process.
              **This option MUST be selected if you choose to perform only BAL** (i.e., when `only_bal_mode = True`).
            - If False: Only the initial runs of the full complexity model are executed, and the model outputs are stored as `.json` files.

        only_bal_mode : bool, optional (Default: False)
            - If False: The process will either execute a complete surrogate‐assisted calibration or only the initial runs, depending on the value of `complete_bal_mode`.
            - If True: Only the surrogate model construction and Bayesian Active Learning of preexisting model outputs at predefined collocation points are performed.
              **This mode can be executed only if either a complete process has already been performed** (`complete_bal_mode = True` and `only_bal_mode = True`) **or if only the initial runs have been executed** (`complete_bal_mode = False` and `only_bal_mode = False`).

        Shortcut combinations and their corresponding tasks::

            complete_bal_mode | only_bal_mode                   | task
            ------------------+---------------------------------+-----------------------------------------------------
            True              | False                           | Complete surrogate-assisted calibration
            False             | False                           | Only initial runs (no surrogate model)
            True              | True, with init_runs = max_runs | Surrogate construction with predefined runs (no BAL)
            True              | True, with init_runs < max_runs | Surrogate construction + Bayesian Active Learning
        validation : bool, optional (Default: False)
            If True, creates output files (inputs and outputs) corresponding to validation process.
        calibration_case : str, optional (Default: None)
            Name of the calibration case, appended to the results folder, see :func:`results_folder_name`. Without it the results go to ``<res_dir>/auto-saved-results-HydroBayesCal``.
        gpe_error : float or dict, optional (Default: 0.0)
            Flat stand-in for the emulator's own uncertainty, as a fraction of each
            measured value. It defaults to 0.0 because the drivers now run with
            ``include_surrogate_error=True``, which feeds the actual per-prediction
            GPE standard deviation into the likelihood; a non-zero value here would
            count the same uncertainty a second time. Set it only when deliberately
            running with ``include_surrogate_error=False``.
        measurement_error : float or dict, optional (Default: 0.10)
            Measurement error, as a fraction of each measured value, added to the
            observation variance on top of the absolute ``<target>_ERROR`` column of
            the calibration-points file. Instrument and campaign imprecision only.
        model_structural_error : float or dict, optional (Default: 0.0)
            Model structural error, as a fraction of each measured value: the extent
            to which the solver is an imperfect description of the site (unresolved
            processes, geometry, boundary conditions). This is a different thing from
            the emulator uncertainty and is **not** supplied by
            ``include_surrogate_error``, which only accounts for the surrogate's
            approximation of the solver, never for the solver's own error. Defaults
            to 0.0, so it changes nothing until a value can be defended.

            Each of the three relative terms is either one share for every calibration
            target or a dict with one share per target, e.g.
            ``{"WATER DEPTH": 0.10, "FREE SURFACE": 0.0}``; a target the dict does not
            name gets 0. A single number is not applied to a target measured from a
            datum (water level, bed elevation, temperature, see
            :data:`INTERVAL_SCALE_TARGETS`), whose error comes from its
            ``<target>_ERROR`` column alone. See :func:`relative_error_shares`. The
            shares per target are stored in ``relative_error_shares``.
        *args : tuple, optional
            Additional positional arguments.
        **kwargs : dict, optional
            Additional keyword arguments.

        Attributes
        ----------
        asr_dir : str
            Directory for auto-saved results.
        model_dir : str
            Path to the directory containing the model files.
        res_dir : str
            Path to the directory where results will be stored.
        control_file : str
            Path to the control file used in the calibration process.
        calibration_pts_file_path : str
            Path to the file containing the calibration points data.
        nproc : int
            Number of processors (CPUs) to be used.
        param_values : array
            Parameter values used in calibration.
        calibration_quantities : list
            Calibration quantities to be evaluated.
        extraction_quantities : list
           Quantities extracted from the model during calibration (calibration quantities must be included here).
        calibration_parameters : list
            Parameters involved in the calibration process.
        parameter_sampling_method : str
            Method used for sampling parameters during calibration. Options:
            - "random"
            - "latin_hypercube"
            - "sobol"
            - "halton"
            - "hammersley"
            - "chebyshev"
            - "grid"
            - "user" (requires a CSV file with user-defined collocation points in the restart data folder).
        init_runs : int
            Number of initial runs before surrogate-assisted calibration.
        max_runs : int
            Maximum number of calibration runs, including Bayesian Active Learning iterations.
        complete_bal_mode : bool
            If True, enables complete surrogate-assisted calibration with Bayesian Active Learning.
            Must be selected if `only_bal_mode = True`.
        only_bal_mode : bool
            If True, only surrogate model construction and Bayesian Active Learning are performed.
            Requires prior execution of either the full calibration process (`complete_bal_mode = True`)
            or initial runs (`complete_bal_mode = False`).
        delete_complex_outputs : bool
            If True, deletes complex model outputs after processing.
        validation : bool
            If True, the model is run in validation mode.
        multitask_selection : str
            How the GPE treats several outputs, one of :data:`MULTITASK_SELECTIONS`. ``"variables"``: one multitask GPE per location whose tasks are the calibration quantities. ``"locations"``: one multitask GPE per calibration quantity whose tasks are the locations. ``"all"``: one multitask GPE whose tasks are all outputs. ``"SO_sequential"``: independent single-output GPEs for all calibration quantities, without any correlation between them.
        dict_output_name : str
            Name of the output dictionary file. Appends "-validation" if validation mode is enabled.
        nloc : int
            Number of calibration points where measured data are available.
        ndim : int
            Number of model parameters used in the calibration.
        param_dic : dict
            Dictionary containing calibration parameters and their respective ranges.
        num_calibration_quantities : int
            Number of quantities used for calibration.
        num_extraction_quantities : int
            Number of additional quantities extracted from the model.
        observations : array
            Observed values at each calibration point.
        measurement_errors : array
            Measurement errors associated with each calibration point.
        calibration_pts_df : pandas.DataFrame
            Contains calibration point information.
            Header format::

                Point | X | Y | <quantity>_DATA | <quantity>_ERROR | ...
        user_collocation_points : array
            User-defined collocation points loaded from a CSV file (only applicable when `parameter_sampling_method="user"`).
        calibration_folder : str
            Directory where calibration data are stored.
        restart_data_folder : str
            Directory for restart data, used for resuming calibration runs.
        model_evaluations : numpy.ndarray
            2D array of processed model outputs, shape
            ``[num_runs, nloc * num_calibration_quantities]``: ``num_runs`` is the
            total number of evaluations (initial runs plus BAL iterations) and the
            columns interleave the calibration quantities per location. For example,
            with two quantities and two locations, columns 1-2 hold the two
            quantities at the first location and columns 3-4 the second.
        """
        if check_inputs:
            self.check_inputs(model_dir=model_dir,
                              res_dir=res_dir,
                              control_file=control_file,
                              init_runs=init_runs,
                              nproc=n_cpus,
                              max_runs=max_runs,
                              calibration_parameters=calibration_parameters,
                              param_values=param_values,
                              calibration_quantities=calibration_quantities
                              )
        self.model_dir = model_dir
        self.res_dir = res_dir
        self.control_file = control_file
        self.calibration_pts_file_path = calibration_pts_file_path
        self.nproc = n_cpus
        self.param_values = param_values
        # Read by the scikit-learn branch of the drivers for the length scales of the RBF kernel. Set here for every binding: TELEMAC never set it, so gp_library="skl" failed with TELEMAC.
        self.parameter_ranges = param_values
        self.calibration_quantities = calibration_quantities
        self.extraction_quantities = extraction_quantities
        self.calibration_parameters = calibration_parameters
        self.init_runs = init_runs
        self.max_runs = max_runs
        self.complete_bal_mode = complete_bal_mode
        self.only_bal_mode = only_bal_mode
        # max_runs counts the initial design as well, so a calibration with more initial runs has a negative number of active-learning iterations. The drivers failed on it ("negative dimensions are not allowed") only after the initial design had been simulated.
        if complete_bal_mode and init_runs is not None and max_runs is not None and int(init_runs) > int(max_runs):
            raise ValueError(
                f"sampling['init_runs'] = {init_runs} exceeds sampling['max_runs'] = {max_runs}. max_runs is the "
                f"total number of full-model runs, initial design included: set max_runs > init_runs for active "
                f"learning, or max_runs = init_runs for a surrogate of the initial design alone.")
        self.delete_complex_outputs=delete_complex_outputs
        self.validation=validation
        self.calibration_case = calibration_case
        # Checked here because the drivers branch on this value only when they build the surrogate, after the initial design has been simulated. An unknown value used to match none of those branches.
        if multitask_selection not in MULTITASK_SELECTIONS:
            raise ValueError(
                f"multitask_selection is {multitask_selection!r}, expected one of {list(MULTITASK_SELECTIONS)}.")
        self.multitask_selection = multitask_selection
        self.user_param_values = user_param_values
        self.gpe_error = gpe_error
        self.measurement_error = measurement_error
        self.model_structural_error = model_structural_error
        if self.validation:
            self.dict_output_name = dict_output_name + "-validation"
        else:
            self.dict_output_name = dict_output_name
        self.nloc = None
        self.ndim = None
        self.param_dic = None
        self.num_calibration_quantities = None
        self.num_extraction_quantities = None
        self.observations = None
        self.measurement_errors = None
        self.relative_error_shares = None
        self.variances = None
        self.calibration_pts_df = None
        self.user_collocation_points = None
        self.restart_collocation_points = None
        self.model_evaluations = None


        if calibration_parameters:
            self.param_dic, self.ndim = self.set_calibration_parameters(calibration_parameters, param_values)
        if calibration_pts_file_path:
            self.observations,self.variances, self.measurement_errors, self.nloc, self.num_calibration_quantities, self.calibration_pts_df, self.num_extraction_quantities = self.set_observations_and_variances(
                calibration_pts_file_path, calibration_quantities, extraction_quantities,
                gpe_error=self.gpe_error, measurement_error=self.measurement_error,
                model_structural_error=self.model_structural_error)
            if complete_bal_mode or only_bal_mode:
                self._require_positive_variances()

        self.asr_dir = os.path.join(res_dir, results_folder_name(calibration_case))
        self.calibration_folder = os.path.join(self.asr_dir,"calibration-data","_".join(self.calibration_quantities))
        self.restart_data_folder = os.path.join(self.asr_dir,"restart_data")
        if not os.path.exists(self.asr_dir):
            os.makedirs(self.asr_dir)
        if not os.path.exists(self.calibration_folder) and not self.user_param_values:
            os.makedirs(self.calibration_folder)
        if not os.path.exists(self.restart_data_folder):
            os.makedirs(self.restart_data_folder)
        if not os.path.exists(os.path.join(self.asr_dir, "plots")):
            os.makedirs(os.path.join(self.asr_dir, "plots"))
        if not os.path.exists(os.path.join(self.asr_dir, "surrogate-gpe")):
            os.makedirs(os.path.join(self.asr_dir, "surrogate-gpe"))
        # The log files belong to the results they explain.
        setup_file_logging(self.asr_dir)
        if self.user_param_values:
            collocation_path = os.path.join(self.restart_data_folder, 'user-collocation-points.csv')
            self.user_collocation_points = np.loadtxt(collocation_path, delimiter=',', skiprows=1, ndmin=2)
        if self.only_bal_mode:
            collocation_path = os.path.join(self.restart_data_folder, 'initial-collocation-points.csv')
            self.restart_collocation_points = np.loadtxt(collocation_path, delimiter=',', skiprows=1, max_rows=self.init_runs,ndmin=2)

    def extract_data_point(
            self,
            input_file,
            calibration_pts_df,
            output_name,
            extraction_quantity,
            simulation_number,
            model_directory,
            results_folder_directory,
            *args,
            **kwargs
    ):
        """
        Extract data from a specified coordinate in a hydrodynamic model output file.

        This generic method is designed for use with various hydrodynamic models
        (e.g., Telemac, OpenFOAM, etc.). It extracts data from an input file
        based on a provided CSV file containing the coordinates of the target points.

        Parameters
        ----------
        input_file : str
            Path to the hydrodynamic model output file from which data will be extracted.
        calibration_pts_df : pd.DataFrame
            Contains the coordinates of the points where data extraction is required.
            It must include:
            - Point descriptions (e.g., "P1").
            - X and Y coordinates of the measurement points.
            - Measured values and errors for the calibration quantities.

            Expected columns:
            - For a single calibration quantity: `['Point Name', 'X', 'Y', 'Measured Value', 'Measured Error']`
            - For two calibration quantities: `['Point Name', 'X', 'Y', 'Measured Value 1', 'Measured Error 1', 'Measured Value 2', 'Measured Error 2']`
        output_name : str
            Base name for the output file where extracted data will be stored.
        extraction_quantity : list of str
            List of variables or quantities to be extracted.
            Example: extraction_quantities=["WATER DEPTH", "SCALAR VELOCITY", "TURBULENT ENERG"]
        simulation_number : int
            The current simulation number, used to manage and organize data extraction (e.g. simulation number).
        model_directory : str
            Path to the directory containing the model output files.
        results_folder_directory : str
            Path to the directory where the extracted data will be saved.
        *args :
            Additional positional arguments defining specific extraction criteria, such as
            data indices or custom processing parameters.
        **kwargs :
            Additional keyword arguments for flexible data extraction criteria, such as:
            - `time`: Specific time step for extraction.
            - `location`: Specific coordinate or region of interest.
            - `variable_name`: Name of the variable to extract.
            - Any other model-specific parameters required for data extraction.

        Returns
        -------
        None
            The extracted data is saved to output files in the specified results directory.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement extract_data_point()."
        )

    @abstractmethod
    def run_multiple_simulations(
            self,
            collocation_points=None,
            bal_new_set_parameters=None,
            bal_iteration=0,
            complete_bal_mode=True,
            validation=False,
            start_index=0,
            *args,
            **kwargs
    ):
        """Run the full-complexity model for a set of collocation points (BAL).

        Executes multiple hydrodynamic simulations in the context of Bayesian
        Active Learning (BAL). A new set of calibration parameters may be added
        as an array during BAL iterations.

        * If ``complete_bal_mode=True``, the process includes initial runs,
          surrogate-model construction and BAL iterations.
        * If ``complete_bal_mode=False``, only the initial model runs are
          performed.
        * If ``validation=True``, a separate set of runs is executed for
          validation (e.g. assessing surrogate-model performance).

        The number of processors is defined by ``self.nproc`` at initialisation.

        Parameters
        ----------
        collocation_points : numpy.ndarray, optional
            Array of shape ``[init_runs, n_parameters]`` with the initial
            collocation points for the iterative runs. ``None`` during the BAL
            phase.
        bal_new_set_parameters : numpy.ndarray, optional
            Array of shape ``[1, n_parameters]`` with the new parameter set for
            a BAL iteration. ``None`` during the initial runs.
        bal_iteration : int, optional
            BAL iteration number (default ``0``).
        complete_bal_mode : bool, optional
            ``True`` (default) to run the full process (initial runs, surrogate
            construction and BAL); ``False`` for initial runs only.
        validation : bool, optional
            ``True`` to run a separate set of validation simulations.
        start_index : int, optional
            First row of ``collocation_points`` to simulate during the initial
            runs (default ``0``, i.e. the whole design). A staged initial design
            (:mod:`~hydroBayesCal.surrogate.initial_design`) passes the
            cumulative design together with the number of rows already
            simulated, so that growing the design never repeats a run and the
            outputs accumulate across blocks.
        *args, **kwargs
            Binding-specific options (e.g. Telemac's ``output_extraction``,
            ``output_extraction_time`` and ``n``). See the concrete subclass.

        Returns
        -------
        numpy.ndarray
            2D array of processed model outputs, shape
            ``[num_runs, nloc * num_calibration_quantities]``, where ``num_runs``
            is the total number of evaluations (initial runs plus BAL
            iterations) and the columns interleave the calibration quantities
            per location. For example, with two quantities and two locations,
            columns 1-2 hold the two quantities at the first location and
            columns 3-4 the second.
        """

    def run_single_simulation(
            self,
            control_file="control_file.hydro",
    ):
        """
        Executes a single model run using a specified script or launcher file.

        This method is intended to handle the execution of a single simulation for various models
        (e.g., Telemac, OpenFOAM, Basement) by calling the appropriate launcher script.

        Parameters
        ----------
        control_file : str
            The name of the control file used to launch the simulation. Defaults to "control_file.hydro" as an example.
            This file should be present in the appropriate directory and executable through a terminal.

        Returns
        -------
        None
            The method executes the model run using a launcher command.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement run_single_simulation()."
        )

    def set_observations_and_variances(
            self,
            calibration_pts_file_path,
            calibration_quantities,
            extraction_quantities,
            gpe_error=0.0,
            measurement_error=0.10,
            model_structural_error=0.0):
        """
        Reads calibration point data and constructs observation variances.

        Each relative term is a share of the measured value, one for every calibration
        target or a dict with one per target (:func:`relative_error_shares`). A single
        number is not applied to a target measured from a datum (an elevation or a
        temperature): 0.10 of a water level of 816 m a.s.l. would be an error of 82 m.
        The shares per target are stored in ``self.relative_error_shares``.

        Total variance is computed as::

            variance = (measurement_error**2 + gpe_error**2
                        + model_structural_error**2 + site_specific_error**2)

        The three relative terms are deliberately kept apart, because they describe
        different things and lumping them into one flat factor is what allowed the
        emulator uncertainty to be counted twice:

        - ``measurement_error``: the instrument or campaign is imprecise. A fraction
          of the measured value (of a target measured from a natural zero, unless a
          dict says otherwise).
        - ``gpe_error``: flat stand-in for the emulator's own uncertainty, a fraction
          of the measured value. Leave at 0.0 while the driver runs with
          ``include_surrogate_error=True``, which supplies the real per-prediction
          GPE standard deviation.
        - ``model_structural_error``: the solver itself is an imperfect description
          of the site. A fraction of the measured value, independent of the emulator
          and never supplied by ``include_surrogate_error``.
        - ``site_specific_error`` is read from the ``<target>_ERROR`` columns and is
          already in the physical units of the corresponding calibration target.
        """

        calibration_pts_df = pd.read_csv(calibration_pts_file_path)

        # Resolve the required <quantity>_DATA / <quantity>_ERROR columns
        # case-insensitively, so both the Telemac (e.g. "WATER DEPTH_DATA") and
        # OpenFOAM (e.g. "U_x_DATA") naming conventions work regardless of the
        # exact case used in the CSV header.
        column_lookup = {col.lower(): col for col in calibration_pts_df.columns}

        observation_columns = []
        error_columns = []
        missing_columns = []

        for quantity in calibration_quantities:
            obs_actual = column_lookup.get(f"{quantity}_DATA".lower())
            err_actual = column_lookup.get(f"{quantity}_ERROR".lower())
            if obs_actual is not None:
                observation_columns.append(obs_actual)
            else:
                missing_columns.append(f"{quantity}_DATA")
            if err_actual is not None:
                error_columns.append(err_actual)
            else:
                missing_columns.append(f"{quantity}_ERROR")

        if missing_columns:
            raise ValueError(
                f"Missing required columns in calibration file: {missing_columns}"
            )

        observations_2d = calibration_pts_df[observation_columns].to_numpy(dtype=float)

        site_specific_errors_2d = calibration_pts_df[error_columns].to_numpy(dtype=float)

        abs_observations_2d = np.abs(observations_2d)

        # One share per calibration target, i.e. per column of observations_2d. A single number used to apply to every target, also to a water level in m a.s.l.
        shares = {
            term: relative_error_shares(term, value, calibration_quantities, extraction_quantities)
            for term, value in (("gpe_error", gpe_error), ("measurement_error", measurement_error),
                                ("model_structural_error", model_structural_error))
        }
        self.relative_error_shares = {
            term: dict(zip(calibration_quantities, (float(share) for share in values)))
            for term, values in shares.items()
        }

        measurement_errors_2d = abs_observations_2d * shares["measurement_error"][None, :]
        gpe_errors_2d = abs_observations_2d * shares["gpe_error"][None, :]
        structural_errors_2d = abs_observations_2d * shares["model_structural_error"][None, :]

        observations = observations_2d.flatten().reshape(1, -1)

        measurement_errors = measurement_errors_2d.flatten()
        gpe_errors = gpe_errors_2d.flatten()
        structural_errors = structural_errors_2d.flatten()
        site_specific_errors = site_specific_errors_2d.flatten()

        variances = (
                measurement_errors ** 2
                + gpe_errors ** 2
                + structural_errors ** 2
                + site_specific_errors ** 2
        )

        n_loc = len(calibration_pts_df)
        n_calib_quantities = len(calibration_quantities)

        if extraction_quantities is None:
            n_extraction_quantities = 0
        else:
            n_extraction_quantities = len(extraction_quantities)

        return (
            observations,
            variances,
            measurement_errors,
            n_loc,
            n_calib_quantities,
            calibration_pts_df,
            n_extraction_quantities
        )


    def _require_positive_variances(self):
        """Refuse an observation without variance before the first simulation.

        Every likelihood divides by the variance and takes its logarithm. A variance of 0 comes from a measured value that gets no relative error (it is 0, the relative terms are 0, or it is measured from a datum, to which a single relative share is not applied) and a ``<target>_ERROR`` of 0. :class:`~hydroBayesCal.surrogate.bal_functions.BayesianInference` refuses it as well, but only after the initial design has been simulated.

        Raises
        ------
        ValueError
            Naming the calibration points and targets whose variance is not positive.
        """
        variances = np.asarray(self.variances, dtype=float).ravel()
        bad = np.flatnonzero(variances <= 0.0)
        if not bad.size:
            return
        targets = list(self.calibration_quantities)
        points = (list(self.calibration_pts_df["Point"]) if "Point" in getattr(self.calibration_pts_df, "columns", [])
                  else list(range(1, variances.size // len(targets) + 1)))
        entries = [f"{points[i // len(targets)]} ({targets[i % len(targets)]})" for i in bad]
        on_datum = sorted({targets[i % len(targets)] for i in bad if is_interval_scale(targets[i % len(targets)])})
        hint = (f" {', '.join(on_datum)} {'is' if len(on_datum) == 1 else 'are'} measured from a datum and get no share "
                f"of a single relative error term, so {'its' if len(on_datum) == 1 else 'their'} error has to come from "
                f"the <target>_ERROR column." if on_datum else "")
        raise ValueError(
            f"The observation variance is 0 at {len(entries)} calibration point(s): "
            f"{', '.join(entries[:10])}{' ...' if len(entries) > 10 else ''}. Each needs a positive <target>_ERROR in the "
            f"calibration-points file (the measurement uncertainty in physical units) or a relative error share for "
            f"its target.{hint}")

    @staticmethod
    def read_data(results_folder, file_name):
        """
        Reads and extracts data from various file types based on the provided file name.

        The function supports file types such as .csv, .json, .txt, .pkl, and .pickle.

        Parameters
        ----------
        results_folder : str
            The base directory where the results files are stored.
        file_name : str
            The name of the file, including its extension (e.g., 'data.csv', 'output.json').

        Returns
        -------
        data : object
            The extracted data, which can be a DataFrame, dictionary, list, or other object depending on the file type.
            Returns None if the file type is unsupported or an error occurs while reading the file.
        """
        file_path = os.path.join(results_folder, file_name)

        try:
            # Determine the file extension
            file_extension = os.path.splitext(file_name)[1]

            if file_extension == '.csv':
                data = pd.read_csv(file_path).to_numpy()
            elif file_extension == '.json':
                with open(file_path, 'r') as file:
                    data = json.load(file)
            elif file_extension == '.txt':
                with open(file_path, 'r') as file:
                    data = file.readlines()
            elif file_extension in ['.pkl', '.pickle']:
                with open(file_path, 'rb') as file:
                    data = pickle.load(file)
            else:
                raise ValueError(
                    "Unsupported file type. Only .csv, .json, .txt, .pkl, and .pickle files are supported.")
            return data

        except Exception as e:
            print(f"An error occurred while reading the file: {e}")
            return None

    def set_calibration_parameters(self, params, values):
        """
        Create a dictionary from calibration parameters and their value ranges if both params and values exist.
        If only one of them exists, compute the number of dimensions.

        :param params: List of parameter names.
        :param values: List of value ranges corresponding to the parameter names.
        :return: Dictionary with parameter names as keys and value ranges as values, and the number of dimensions.
        :raises ValueError: If the number of parameters does not match the number of values when both are provided.
        """
        # Initialize default return values
        param_dict = None
        ndim = 0

        # Check if both params and values exist
        if params and values:
            if len(params) != len(values):
                logger_error.error("Mismatch between the number of parameters (%d) and values (%d)", len(params),
                                   len(values))
                raise ValueError("The number of parameters and values must be the same.")

            # Create the dictionary
            param_dict = dict(zip(params, values))
            ndim = len(params)

        # If only one of params or values exists, compute ndim
        elif params or values:
            ndim = len(params) if params else len(values)

        # Return the dictionary and number of dimensions
        return param_dict, ndim

    def friction_laws(self):
        """Friction law of every calibration parameter that is a bed-friction coefficient.

        Read by the hydraulic mean of the emulators (``sampling['gp_mean'] = "hydraulic"``), see :mod:`hydroBayesCal.surrogate.hydraulic_mean`. A binding that knows its friction parameters overrides this method; the base class knows none, so every parameter gets a linear trend.

        Returns
        -------
        dict
            ``{parameter name: law}``, with a four-letter law of :data:`~hydroBayesCal.surrogate.hydraulic_mean.DEPTH_EXPONENTS` (``"MANN"``, ``"STRI"``, ``"CHEZ"``, ``"NIKU"``, ...).
        """
        return {}

    def turbulence_constants(self):
        """Role of every calibration parameter that is a coefficient of the k-ε model, ``{parameter: role}`` with :data:`~hydroBayesCal.surrogate.hydraulic_mean.CMU` for C_μ.

        Read by the hydraulic mean of the emulators; the base class knows none.
        """
        return {}

    def trend_features(self, gp_mean="constant"):
        """Trend features of the emulator mean for ``sampling['gp_mean']``, one list per output column.

        See :func:`hydroBayesCal.surrogate.hydraulic_mean.trend_features`; ``None`` for ``"constant"``.
        """
        from hydroBayesCal.surrogate.hydraulic_mean import trend_features
        hydraulic = str(gp_mean).strip().lower() == "hydraulic"
        return trend_features(gp_mean, self.calibration_parameters, self.calibration_quantities, self.nloc,
                              parameter_ranges=self.parameter_ranges,
                              friction_laws=self.friction_laws() if hydraulic else None,
                              turbulence_constants=self.turbulence_constants() if hydraulic else None)

    def update_model_controls(
            self,
            collocation_point_values,
            calibration_parameters,
            auxiliary_file_path,
            simulation_id=0,
    ):
        """
        Updates the model control files for Bayesian calibration.Incorporates new parameter values, ensuring that the model runs
        with the specified settings during Bayesian calibration.

        Parameters
        ----------
        collocation_point_values : array
            Contains values for the calibration parameters. These values are used
            to update the model control files.

        calibration_parameters : list of str
            Calibration parameter names that are to be updated in the model control files. Each
            string in the list should correspond to a parameter used in the model.

        auxiliary_file_path : str
            Path to an auxiliary file that may be required for running the model controls (i.e., .tbl file in Telemac).

        simulation_id : int
            An optional identifier for the simulation. The default is 0. This ID can be used to distinguish
            different simulations or runs.

        Returns
        -------
        None
            This method does not return any value. It modifies the model control files.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement update_model_controls()."
        )

    @abstractmethod
    def output_processing(
            self,
            output_data="",
            delete_complex_outputs=False,
            validation=False,
            *args,
            **kwargs
    ):
        """
        Extract data from a file(.txt,json,etc) containing model outputs to 2D array ready to use in Bayesian calibration
        and saves the results to a CSV file.

        Parameters
        ----------
        output_data_path : str
            Path to the file (.json) containing the model outputs. The file should be structured
            such that its keys correspond to calibration points, and its values are lists of nested dictionaries having the
            output values for each run and quantity/ies.
        delete_complex_outputs: Boolean, Default: False
            Delete complex model output files from the results folder (e.g. auto-saved-results-HydroBayesCal/<variable>).
            Recommended when running several simulations of the full complexity model.
        validation: Boolean, Default: False
            If True, new files for collocation points and model results are created. This is done to keep
            the collocation points and model results obtained during the calibration process.

        Returns
        -------
        model_results : numpy.ndarray
            A 2D array containing the processed model outputs. The shape of the array is
            [No. of total runs, No. of calibration points x No. of quantities], where 'No. of quantities'
            is the number of calibration quantities being processed, and 'No. of total runs' is the sum
            of initial runs and Bayesian active learning iterations. The array is also saved to a CSV file
            in the specified directory.
        """

    def _save_all_results(self, collocation_points, detailed_results=None):
        """Save all results of the full-complexity runs to the calibration folder.

        Solver-independent bookkeeping shared by every binding: it only touches
        attributes owned by this base class, so a binding gets it for free by
        calling ``self._save_all_results(...)`` at the end of
        ``run_multiple_simulations()``.

        Writes into ``calibration_folder``:

        - ``collocation_points.npy``: calibration parameter values tested,
          shape ``(n_runs, n_params)``
        - ``model_evaluations.npy``: flat model outputs, shape
          ``(n_runs, nloc * n_quantities)``
        - ``initial-model-outputs.json``: the outputs at the calibration points in the layout of the TELEMAC binding, ``{point_id: [{quantity: value} per run]}``, with every quantity of the detailed table and the runs of all calibration targets; also copied to ``restart_data_folder`` so ``only_bal_mode`` can reload it. Without ``detailed_results`` it holds the flat matrix of releases up to 1.11, see :meth:`_load_stored_outputs`.
        - ``model-results-calibration-{quantities}.csv``: ``model_evaluations`` with one column per calibration point and target, as the TELEMAC binding writes it
        - ``initial-collocation-points.csv``: written to ``restart_data_folder``,
          the companion file ``__init__`` reads under ``only_bal_mode``
        - ``collocation-points-{quantities}.csv``: parameter values as CSV
        - ``results-detailed-{quantities}.csv``: one row per run x calibration
          point, with the point coordinates and every extracted quantity
        - ``results-detailed-{quantities}.npy``: the same table as a structured
          array
        - ``detailed-model-outputs.csv``: written to ``restart_data_folder``, the same rows for all runs made under any calibration targets, see :meth:`_load_stored_outputs`

        Parameters
        ----------
        collocation_points : numpy.ndarray
            Calibration parameter values tested so far, shape
            ``(n_runs, n_params)``.
        detailed_results : list of dict, optional
            Rows to store in the detailed results table, one dict per run x calibration point. All values must be numeric. Rows of a run that is already stored replace it, so passing the rows of a whole block after every run is safe. When omitted, only the array/JSON/CSV outputs above are written.

        Returns
        -------
        None
        """
        np.save(os.path.join(self.calibration_folder, "collocation_points.npy"), collocation_points)
        np.save(os.path.join(self.calibration_folder, "model_evaluations.npy"), self.model_evaluations)

        # Collocation points CSV (calibration parameter values)
        quantities_str = "_".join(self.calibration_quantities)
        csv_path = os.path.join(self.calibration_folder, f"collocation-points-{quantities_str}.csv")
        with open(csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.calibration_parameters)
            writer.writerows(collocation_points.tolist())
        logger.info(f"Saved collocation points CSV to {csv_path}")

        # Also save to restart_data_folder under the name __init__ looks for when
        # only_bal_mode=True (np.loadtxt(..., delimiter=',', skiprows=1, ...)).
        # Without this, only_bal_mode=True raises FileNotFoundError before any
        # BAL iteration can start, for any binding that didn't already write this
        # file itself (e.g. OpenFOAM never has).
        # This is rewritten on every call, so during BAL it holds the accumulated
        # set rather than the initial design alone. That is safe because the
        # reader takes max_rows=init_runs and the accumulated array keeps the
        # initial design in its leading rows.
        restart_cp_path = os.path.join(self.restart_data_folder, "initial-collocation-points.csv")
        with open(restart_cp_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.calibration_parameters)
            writer.writerows(collocation_points.tolist())
        logger.info(f"Saved collocation points for BAL restart to {restart_cp_path}")

        # Comprehensive results CSV and npy (run x calibration point rows)
        if detailed_results:
            detailed_csv_path = os.path.join(
                self.calibration_folder, f"results-detailed-{quantities_str}.csv"
            )
            # Merged by run rather than appended: the bindings save after every run and once more after the loop, each time with all rows of the block, so a blind append stored run 0 of an N-run block N+1 times.
            fieldnames, full_rows = HydroSimulations._merge_detailed_rows(
                detailed_csv_path, detailed_results)
            logger.info(f"Saved detailed results CSV to {detailed_csv_path}")

            # Also save as npy structured array, from the same merged rows, so the .npy and the .csv hold the complete history across all calls.
            dtype = [(k, "f8") for k in fieldnames]
            arr = np.array(
                [tuple(HydroSimulations._as_float(r.get(k)) for k in fieldnames)
                 for r in full_rows], dtype=dtype)
            npy_path = os.path.join(
                self.calibration_folder, f"results-detailed-{quantities_str}.npy"
            )
            np.save(npy_path, arr)
            logger.info(f"Saved detailed results npy to {npy_path}")

            # The same rows go into one table in restart_data that does not depend on the calibration targets. calibration_folder is named after them, so a restart on other targets starts in an empty folder; this table is what lets it reuse the runs already simulated (_load_stored_outputs). It is merged on its own rather than copied from the per-target table, which after such a restart holds only the runs made since.
            restart_fields, restart_rows = HydroSimulations._merge_detailed_rows(
                os.path.join(self.restart_data_folder, DETAILED_OUTPUTS_FILE),
                detailed_results)
            point_outputs = self._per_point_outputs(restart_rows, restart_fields)
        else:
            point_outputs = None

        # The outputs at the calibration points, per point in the layout of the TELEMAC binding. Without the detailed rows (or if they do not match the calibration points) the flat matrix is written, as up to 1.11.
        output = point_outputs if point_outputs is not None else {
            "collocation_points": collocation_points.tolist(),
            "model_evaluations": self.model_evaluations.tolist(),
            "calibration_parameters": self.calibration_parameters,
            "calibration_quantities": self.calibration_quantities,
            "n_runs": int(collocation_points.shape[0]),
        }
        for folder in (self.calibration_folder, self.restart_data_folder):
            with open(os.path.join(folder, "initial-model-outputs.json"), "w") as f:
                json.dump(output, f, indent=2)
        logger.info("Saved initial-model-outputs.json to restart_data folder for BAL restart.")

        # model_evaluations as the TELEMAC binding writes it: one row per run, one column per point and target.
        np.savetxt(
            os.path.join(self.calibration_folder, f"model-results-calibration-{quantities_str}.csv"),
            np.atleast_2d(self.model_evaluations), delimiter=",", fmt="%.8f",
            header=",".join(f"{i}_{q}" for i in range(1, int(self.nloc or 0) + 1) for q in self.calibration_quantities),
            comments="")

    def _point_ids(self):
        """Identifiers of the calibration points, the first column of the calibration points file, as strings (JSON keys)."""
        df = getattr(self, "calibration_pts_df", None)
        return [] if df is None else [str(k) for k in df.iloc[:, 0]]

    def _per_point_outputs(self, rows, fieldnames=None):
        """The detailed results table as ``{point_id: [{quantity: value} per run]}``.

        Rows of one run are matched to the calibration points by their order, as in :meth:`_rebuild_model_evaluations_from_detailed`. The quantities are all columns of ``fieldnames`` (the header of the merged table; default the keys of the first row) but the run index, the coordinates and the calibration parameters. A run without a quantity, such as a run stored by an earlier release, has NaN there. Returns ``None`` (and the caller writes the flat layout) if there are no calibration points or a run has another number of rows.
        """
        point_ids = self._point_ids()
        if not point_ids or not rows:
            return None
        columns = list(fieldnames) if fieldnames else list(rows[0])
        run_key = "run_idx" if "run_idx" in columns else columns[0]
        skip = {run_key, "x", "y", "z", *self.calibration_parameters}
        quantities = [c for c in columns if c not in skip]
        by_run = {}
        for row in rows:
            by_run.setdefault(int(HydroSimulations._as_float(row[run_key])), []).append(row)
        if any(len(run_rows) != len(point_ids) for run_rows in by_run.values()):
            logger_warn.warning(
                f"The detailed results do not hold one row per calibration point ({len(point_ids)}) for every run; "
                "initial-model-outputs.json is written as the flat matrix instead.")
            return None
        outputs = {point_id: [] for point_id in point_ids}
        for run_idx in sorted(by_run):
            for point_id, row in zip(point_ids, by_run[run_idx]):
                outputs[point_id].append({q: HydroSimulations._as_float(row.get(q)) for q in quantities})
        return outputs

    def _load_per_point_outputs(self, data, output_data_path, run_range_filtering=None):
        """``model_evaluations`` for the configured calibration targets from ``initial-model-outputs.json`` in the per-point layout.

        Every stored run is used, as from the flat file of releases up to 1.11: a restart on fewer runs would give the next BAL run the index of a stored run, whose rows and case folder it would then replace. ``run_range_filtering`` only decides whether a warning names the difference. The parameter sets of the stored runs come from ``restart_data/detailed-model-outputs.csv``, the table the JSON is written from, and from ``restart_data/initial-collocation-points.csv`` if that table is missing; the CSV holds only the runs of the last session.
        """
        point_ids = self._point_ids()
        missing = [p for p in point_ids if p not in data]
        if not point_ids or missing:
            raise ValueError(
                f"{output_data_path} has no outputs for the calibration points {missing or point_ids}. The calibration "
                "points file has to be the one the runs were extracted with.")
        n_stored = min(len(data[p]) for p in point_ids)
        if run_range_filtering is not None and int(run_range_filtering[1]) < n_stored:
            logger_warn.warning(
                f"{output_data_path} holds {n_stored} runs and all of them train the surrogate, although "
                f"sampling['init_runs'] = {int(run_range_filtering[1])}. Set init_runs = {n_stored} to remove this warning.")
        try:
            evaluations = np.array([[float(data[p][r][q]) for p in point_ids for q in self.calibration_quantities]
                                    for r in range(n_stored)])
        except KeyError as error:
            raise ValueError(
                f"The calibration target {error} is not stored in {output_data_path}. A target can be chosen after the "
                "runs only if it was extracted with them.") from None

        collocation, collocation_path = self._stored_parameter_sets()
        if collocation.shape[0] < n_stored:
            raise ValueError(
                f"{collocation_path} holds {collocation.shape[0]} parameter sets, but {output_data_path} holds {n_stored} runs.")
        self.restart_collocation_points = collocation[:n_stored]
        self.model_evaluations = evaluations
        logger.info(
            f"Loaded {evaluations.shape[0]} of {n_stored} stored run(s) for {list(self.calibration_quantities)} from "
            f"{os.path.basename(output_data_path)}.")
        return self.model_evaluations

    def _stored_parameter_sets(self):
        """Parameter sets of the stored runs in the order of their run index, and the file they were read from.

        From ``restart_data/detailed-model-outputs.csv`` when it holds the calibration parameters, else from ``restart_data/initial-collocation-points.csv``.
        """
        path = os.path.join(self.restart_data_folder, self.RESELECTION_DETAILED_FILE)
        if os.path.isfile(path):
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            if rows and all(p in rows[0] for p in self.calibration_parameters):
                run_key = "run_idx" if "run_idx" in rows[0] else next(iter(rows[0]))
                first_rows = {}
                for row in rows:
                    first_rows.setdefault(int(HydroSimulations._as_float(row[run_key])), row)
                return np.array([[HydroSimulations._as_float(first_rows[r][p]) for p in self.calibration_parameters]
                                 for r in sorted(first_rows)], ndmin=2), path
        path = os.path.join(self.restart_data_folder, "initial-collocation-points.csv")
        return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2), path

    @staticmethod
    def _as_float(value):
        """A stored table cell as float; an empty or missing cell is NaN."""
        if value is None or value == "":
            return float("nan")
        return float(value)

    @staticmethod
    def _merge_detailed_rows(path, rows, run_key="run_idx"):
        """Merge the rows of one or more runs into a detailed results table.

        The table holds one row per run x calibration point. Rows of a run that is already stored are replaced, rows of all other runs are kept, so saving the same run twice leaves one copy and the call is safe to repeat. Columns are matched by name: a column that only the new rows or only the stored rows have is kept, and the cells it lacks are written as ``nan``. The file is replaced in one step, so an interrupted save cannot truncate the history.

        Parameters
        ----------
        path : str
            Table to update (``.csv``). Created when it does not exist.
        rows : list of dict
            Rows to store, one dict per run x calibration point, numeric values.
        run_key : str
            Column that identifies the run. Falls back to the first column of ``rows`` when that name is absent.

        Returns
        -------
        tuple
            ``(fieldnames, all_rows)`` of the table as written.
        """
        rows = list(rows)
        if run_key not in rows[0]:
            run_key = next(iter(rows[0]))

        stored_rows, fieldnames = [], []
        if os.path.isfile(path):
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                stored_rows = list(reader)
                fieldnames = list(reader.fieldnames or [])
        for row in rows:
            for name in row:
                if name not in fieldnames:
                    fieldnames.append(name)

        resaved = {HydroSimulations._as_float(row[run_key]) for row in rows}
        kept = [row for row in stored_rows
                if HydroSimulations._as_float(row.get(run_key)) not in resaved]
        all_rows = kept + rows

        temporary_path = path + ".tmp"
        with open(temporary_path, mode="w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, restval="nan")
            writer.writeheader()
            writer.writerows(all_rows)
        os.replace(temporary_path, path)
        return fieldnames, all_rows

    #: Filename of the detailed results table in ``restart_data`` that
    #: :meth:`_load_stored_outputs` rebuilds ``model_evaluations`` from.
    RESELECTION_DETAILED_FILE = DETAILED_OUTPUTS_FILE

    def _rebuild_model_evaluations_from_detailed(self):
        """Assemble the GP training matrix for the current ``calibration_quantities`` from the detailed results table in ``restart_data``.

        Returns
        -------
        (model_evaluations, collocation_points) : tuple of numpy.ndarray
            ``model_evaluations`` has shape ``[n_runs, nloc * n_calibration_quantities]`` with the quantities interleaved per location, the ordering every binding and the surrogate code assume. ``collocation_points`` has shape ``[n_runs, n_params]``.

        Notes
        -----
        Rows of one run are matched to calibration points by their order in the table, which is the order the binding wrote them in and the order of the calibration points file. A count that does not match ``nloc`` is raised rather than guessed past. The one exception are tables written up to version 1.9.0, which repeat the rows of a run: identical repeats are dropped, because they carry no information.
        """
        path = os.path.join(self.restart_data_folder, self.RESELECTION_DETAILED_FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Cannot rebuild model_evaluations for {self.calibration_quantities}: "
                f"{path} not found. Run the initial simulations once (with any "
                "calibration_quantities) so the detailed per-point table is written."
            )
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"Detailed results table is empty: {path}")

        run_key = "run_idx" if "run_idx" in rows[0] else next(iter(rows[0]))
        param_names = list(self.calibration_parameters)
        missing = [q for q in self.calibration_quantities if q not in rows[0]]
        if missing:
            available = [c for c in rows[0]
                         if c not in (run_key, "x", "y", "z", *param_names)]
            raise ValueError(
                f"Detailed results table {path} has no column(s) for {missing}. "
                f"Quantity columns present: {available}."
            )

        by_run = {}
        for r in rows:
            by_run.setdefault(int(float(r[run_key])), []).append(r)

        evaluations, collocation = [], []
        repeated_runs = 0
        for run_idx in sorted(by_run):
            run_rows = by_run[run_idx]
            if self.nloc and len(run_rows) != self.nloc:
                blocks = [run_rows[i:i + self.nloc]
                          for i in range(0, len(run_rows), self.nloc)]
                if (len(run_rows) % self.nloc == 0
                        and all(block == blocks[0] for block in blocks[1:])):
                    run_rows = blocks[-1]
                    repeated_runs += 1
                else:
                    raise ValueError(
                        f"Run {run_idx} in {path} has {len(run_rows)} control-point rows, "
                        f"expected nloc={self.nloc}. The detailed table and the current "
                        "measurements file disagree - re-run the simulations or restore "
                        "the measurements file they were extracted with."
                    )
            vec = []
            for loc_row in run_rows:            # already in control-point order
                for q in self.calibration_quantities:
                    vec.append(float(loc_row[q]))
            evaluations.append(vec)
            collocation.append([float(run_rows[0][p]) for p in param_names])

        if repeated_runs:
            logger.info(
                f"{os.path.basename(path)} repeats the rows of {repeated_runs} run(s), as "
                "tables written up to version 1.9.0 do; the identical repeats were ignored.")
        return np.array(evaluations), np.array(collocation)

    def _load_stored_outputs(self, output_data_path=None, run_range_filtering=None):
        """Load stored model outputs for a BAL restart or a pure re-analysis.

        Shared by the bindings that keep their results through
        :meth:`_save_all_results`; their ``output_processing`` delegates here.

        Per-point path (results of 1.12 on): ``initial-model-outputs.json`` holds every quantity per calibration point, see :meth:`_save_all_results`; the configured targets are taken from it directly, for every stored run, see :meth:`_load_per_point_outputs`.

        Fast path (flat file of releases up to 1.11): ``initial-model-outputs.json`` was written with the ``calibration_quantities`` that are configured now, so its ``model_evaluations`` matrix is returned as stored.

        Re-selection path: the configured ``calibration_quantities`` differ from the ones in that JSON, so the stored matrix belongs to other calibration targets. It is rebuilt from ``restart_data/detailed-model-outputs.csv`` by slicing out the requested quantities. This is what lets the calibration targets be chosen after the expensive runs: extract everything once, then restart with ``only_bal_mode`` and another ``calibration_quantities``, and only the surrogate and BAL are recomputed.

        Parameters
        ----------
        output_data_path : str, optional
            Path to ``initial-model-outputs.json``.
        run_range_filtering : tuple of int, optional
            ``(lo, hi)``, 1-indexed and inclusive. Trims a rebuilt matrix to those runs. It is not applied on the per-point and the fast path, which return every stored run as the fast path always has; the number of runs found and used is logged for all paths, so the difference does not go unnoticed.

        Returns
        -------
        numpy.ndarray
            ``model_evaluations``, also stored on the instance together with ``restart_collocation_points``.
        """
        data = None
        if output_data_path and os.path.isfile(output_data_path):
            with open(output_data_path, "r") as f:
                data = json.load(f)

        # The per-point layout of 1.12 holds every quantity, so any extracted quantity can be selected from it directly.
        if data is not None and "model_evaluations" not in data:
            return self._load_per_point_outputs(data, output_data_path, run_range_filtering)

        # An older JSON without a recorded quantity list is trusted as-is, so this stays backward compatible: the rebuild path only triggers when the stored quantities are known and actually differ from what is configured now.
        stored_q = data.get("calibration_quantities") if data is not None else None
        same_quantities = (
            data is not None
            and (stored_q is None or list(stored_q) == list(self.calibration_quantities))
        )

        if same_quantities:
            self.restart_collocation_points = np.array(data["collocation_points"])
            self.model_evaluations = np.array(data["model_evaluations"])
            logger.info(
                f"Loaded {self.model_evaluations.shape[0]} stored run(s) for "
                f"{list(self.calibration_quantities)} from "
                f"{os.path.basename(output_data_path)}.")
            return self.model_evaluations

        # Re-selection / no matching JSON: rebuild from the detailed table.
        detailed_path = os.path.join(self.restart_data_folder, self.RESELECTION_DETAILED_FILE)
        if data is None and not os.path.isfile(detailed_path):
            raise FileNotFoundError(
                f"Output data not found: neither {output_data_path} nor {detailed_path} exists. "
                "Run the initial simulations first to execute only Bayesian Active Learning."
            )
        if data is not None:
            logger.info(
                f"Configured calibration_quantities {self.calibration_quantities} differ from "
                f"the stored run's {data.get('calibration_quantities')}; rebuilding "
                f"model_evaluations from {os.path.basename(detailed_path)} (no new simulations)."
            )

        model_evaluations, collocation = self._rebuild_model_evaluations_from_detailed()

        n_stored = model_evaluations.shape[0]
        if run_range_filtering is not None:
            lo, hi = int(run_range_filtering[0]), int(run_range_filtering[1])
            hi = min(hi, n_stored)
            model_evaluations = model_evaluations[lo - 1:hi]
            collocation = collocation[lo - 1:hi]
        n_used = model_evaluations.shape[0]
        if n_used < n_stored:
            logger_warn.warning(
                f"{n_stored} stored runs are available for {list(self.calibration_quantities)}, "
                f"but only {n_used} are used because of the requested run range. Set "
                f"sampling['init_runs'] = {n_stored} to train the surrogate on all of them.")
        else:
            logger.info(
                f"Rebuilt {n_used} stored run(s) for {list(self.calibration_quantities)}.")

        self.restart_collocation_points = collocation
        self.model_evaluations = model_evaluations
        return self.model_evaluations

    def save_calibration_data(self, it, collocation_points, bayesian_dict):
        """Write the per-iteration BAL bookkeeping to ``calibration-data/<quantities>/``.

        Solver-independent, like :meth:`_save_all_results`: it reads only
        attributes owned by this base class, so every binding gets it by
        inheritance. Called once per BAL iteration from the driver, after
        ``estimate_bme()``. Produces, per iteration::

            collocation_points_N{n_tp}.csv   parameter values tested so far
            model_results_N{n_tp}.csv        simulation outputs (model_evaluations)
            posterior_N{n_tp}.npy            accepted posterior samples
            bayesian_scores.csv              BME, RE, IE, ELPD for all iterations
            marginal_optima.csv              per-parameter optima, when recorded

        ``bayesian_scores.csv`` holds one row per iteration and is rewritten
        rather than appended, because the per-iteration diagnostics only appear
        once a posterior exists and ``to_csv`` in append mode would silently
        shift values into the wrong columns. The posterior goes to its own
        ``.npy`` because rejection sampling makes it variable-length.

        Parameters
        ----------
        it : int
            Index of the current BAL iteration.
        collocation_points : numpy.ndarray
            Calibration parameter values tested so far, shape
            ``(n_runs, n_params)``.
        bayesian_dict : dict
            Per-iteration BAL scores. ``BME``, ``RE``, ``IE``, ``ELPD``,
            ``post_size`` and ``posterior`` are required; the diagnostics keys
            are optional and may be absent.

        Returns
        -------
        None
        """
        n_tp = int(collocation_points.shape[0])
        folder = self.calibration_folder

        # 1. Collocation points CSV
        cp_path = os.path.join(folder, f"collocation_points_N{n_tp:03d}.csv")
        cp_df = pd.DataFrame(collocation_points, columns=self.calibration_parameters)
        cp_df.index.name = "run_idx"
        cp_df.to_csv(cp_path)

        # 2. Model evaluations CSV. Quantities are interleaved per location, so the
        #    column order has to match the [n_runs, nloc * n_quantities] contract.
        col_names = [
            f"{qty}_z{i}"
            for i in range(self.nloc)
            for qty in self.calibration_quantities
        ]
        if self.model_evaluations is not None:
            me_path = os.path.join(folder, f"model_results_N{n_tp:03d}.csv")
            me_df = pd.DataFrame(self.model_evaluations, columns=col_names)
            me_df.index.name = "run_idx"
            me_df.to_csv(me_path)

        # 3. Posterior npy (variable size, one file per iteration)
        posterior = bayesian_dict["posterior"][it]
        if posterior is not None and len(posterior) > 0:
            post_path = os.path.join(folder, f"posterior_N{n_tp:03d}.npy")
            np.save(post_path, posterior)

        def _iter_val(d, key):
            """Value of an optional per-iteration diagnostic, or None if absent.

            ``d.get(key) or default`` raises "truth value of an array is
            ambiguous" as soon as the stored value is a numpy array rather than
            a list, which is what ``log_BME`` is. Testing ``is not None`` never
            evaluates the array's truthiness and still falls back for a
            genuinely missing key.
            """
            seq = d.get(key)
            return seq[it] if seq is not None else None

        # 4. Bayesian scores CSV (one growing file, one row per iteration)
        scores_path = os.path.join(folder, "bayesian_scores.csv")
        scores_row = {
            "iteration": it,
            "N_tp": n_tp,
            "BME": bayesian_dict["BME"][it],
            "RE": bayesian_dict["RE"][it],
            "IE": bayesian_dict["IE"][it],
            "ELPD": bayesian_dict["ELPD"][it],
            "post_size": int(bayesian_dict["post_size"][it]),
            # log_BME is the exact evidence; BME above may be 0.0 or inf at large
            # problem sizes and is kept only for backward compatibility.
            "log_BME": _iter_val(bayesian_dict, "log_BME"),
        }
        # Per-iteration posterior diagnostics, when the driver recorded them
        # (hydroBayesCal.surrogate.posterior_analysis.record_iteration).
        gap = _iter_val(bayesian_dict, "marginal_joint_gap")
        if gap:
            scores_row.update({
                "marginal_peak_density_percentile": gap.get("density_percentile"),
                "max_abs_parameter_correlation": gap.get("max_abs_correlation"),
                "equifinality_verdict": gap.get("verdict"),
            })
        scores_df = pd.DataFrame([scores_row])
        # Rewrite the file rather than appending. to_csv writes columns in DataFrame
        # order but only emits a header for a new file, so appending a row with a
        # different set of columns silently shifts every value into the wrong one.
        # That already happens within a single run, because the per-iteration
        # diagnostics are only added once a posterior exists. concat aligns on
        # column names and fills the gaps, and the file is one row per iteration.
        if os.path.isfile(scores_path):
            combined = pd.concat([pd.read_csv(scores_path), scores_df],
                                 ignore_index=True)
        else:
            combined = scores_df
        combined.to_csv(scores_path, mode="w", header=True, index=False)

        # 5. Per-parameter marginal optima (one growing file, one row per parameter
        #    and iteration). These are the per-parameter optima the calibration is
        #    actually after; the collocation points above are information-gain picks.
        optima = _iter_val(bayesian_dict, "marginal_optima")
        if optima is not None:
            hdi = _iter_val(bayesian_dict, "marginal_hdi")
            reduction = _iter_val(bayesian_dict, "variance_reduction")
            flags = _iter_val(bayesian_dict, "identifiability_flags")
            optima_path = os.path.join(folder, "marginal_optima.csv")
            rows = []
            for index, name in enumerate(self.calibration_parameters):
                rows.append({
                    "iteration": it,
                    "N_tp": n_tp,
                    "parameter": name,
                    "marginal_peak": optima[index],
                    "hdi_low": None if hdi is None else hdi[index][0],
                    "hdi_high": None if hdi is None else hdi[index][1],
                    "variance_reduction": None if reduction is None else reduction[index],
                    "flags": "" if not flags else "|".join(flags[index]),
                })
            optima_df = pd.DataFrame(rows)
            write_optima_header = not os.path.isfile(optima_path)
            optima_df.to_csv(optima_path, mode="a", header=write_optima_header, index=False)

        log_bme = _iter_val(bayesian_dict, "log_BME")
        logger.info(
            f"Saved calibration-data for iteration {it} "
            f"(N_tp={n_tp}, "
            f"log BME={'n/a' if log_bme is None else f'{log_bme:.4f}'}, "
            f"RE={bayesian_dict['RE'][it]:.4f})"
        )
