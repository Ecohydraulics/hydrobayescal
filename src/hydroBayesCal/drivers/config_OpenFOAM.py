"""
OpenFOAM configuration for HydroBayesCal (interFoam free-surface solver).

Surrogate-assisted Bayesian calibration of an OpenFOAM ``interFoam`` case, e.g.
the k-epsilon turbulence coefficients (``Cmu``, ``C1``, ``C2``, ``C3``,
``sigmak``, ``sigmaEps``) and/or the wall roughness height ``ks`` against
measured velocities.

Consumed by ``bal_openfoam.py`` via ``--config`` (default: this file); see the
dictionaries below (``paths``, ``simulation``, ``interfoam``, ``calibration``,
``sampling``, ``execution``) for the configurable fields. The TELEMAC analogue
is ``config_Telemac.py``.

Note the OpenFOAM-specific schema differences from the TELEMAC config:
``simulation`` (not ``hydrodynamic_simulation``), an ``interfoam`` block with
real values, and ``n_cpus`` living in ``sampling``. Quantity names use the
standard HydroBayesCal field names. The OpenFOAM binding extracts "U_x", "U_y",
"U_z", "U_MAG", "TKE", "ALPHA_WATER" and the fluctuation components "u_fluct",
"v_fluct", "w_fluct"; anything else in ``calibration_quantities`` is rejected at
model construction (see ``OpenFOAMModel.EXTRACTABLE_QUANTITIES``). Free-surface
quantities such as "WATER_DEPTH" and "FREE_SURFACE" are available in the Delft3D
and TELEMAC bindings but are not yet extracted here.

Choosing the calibration quantities after the runs: the binding writes *every*
extractable quantity to ``results-detailed-*.csv`` for every run x control point,
regardless of ``calibration_quantities``, and keeps the rows of all runs in
``restart_data/detailed-model-outputs.csv``. To re-calibrate on a different
subset without re-running OpenFOAM, change ``calibration_quantities`` (or pass
``--calibration_quantities "U_x TKE"``) and run with ``--only_bal_mode True``:
``output_processing`` rebuilds the surrogate training data for the new subset
from that table.
"""

import os

# Base directory holding the interFoam case template and results.
BASE_DIR = "/home/user/hydrobayescal/examples/openfoam-case/"

# ============================================================================
# PATHS AND DIRECTORIES
# ============================================================================
paths = {
    # OpenFOAM case template that is copied for each run.
    'case_template_dir':         os.path.join(BASE_DIR, "interfoam_case_template"),
    'model_dir':                 os.path.join(BASE_DIR, "simulations"),
    'res_dir':                   os.path.join(BASE_DIR),
    'calibration_pts_file_path': os.path.join(BASE_DIR, "measurements-calibration.csv"),
}

# ============================================================================
# SIMULATION SETTINGS (interFoam)
# ============================================================================
simulation = {
    'solver_name':           "interFoam",          # OpenFOAM solver executable
    'n_processors':          8,                     # subdomains for decomposePar / mpirun
    'results_filename_base': "results_interfoam",
    'control_file':          "system/controlDict",  # OpenFOAM control dictionary
    'n_avg_timesteps':       1,                     # final time steps averaged on extraction
}

# ============================================================================
# INTERFOAM FREE-SURFACE SETTINGS
# ============================================================================
interfoam = {
    'alpha_water_name':    "alpha.water",  # water volume-fraction field
    'water_surface_alpha': 0.5,            # iso-value locating the free surface
    'reference_z':         0.0,            # datum for water-depth / free-surface extraction
}

# ============================================================================
# CALIBRATION PARAMETERS - TURBULENCE COEFFICIENTS + ks WALL ROUGHNESS
# ============================================================================
calibration = {
    # Names must match the dispatch in control_openfoam.run_multiple_simulations:
    # the kEpsilonCoeffs entries "Cmu", "C1", "C2", "C3", "sigmak" and "sigmaEps"
    # go to constant/turbulenceProperties, "ks" to the rough-wall BC in 0/nut.
    # Matching is case-insensitive; anything else is rejected when the model is
    # constructed, before the first simulation. A coefficient must already exist
    # in the template's kEpsilonCoeffs subdictionary, or the run stops.
    'parameters': ["Cmu",   # k-epsilon turbulence coefficient
                   "ks"],   # Nikuradse wall roughness height [m]

    # Parameter ranges [min, max] in the same order as 'parameters' above.
    'param_values': [[0.06, 0.12],    # Cmu
                     [0.001, 0.05]],   # ks [m]

    # Quantities to extract from the VTK output - USE STANDARD NAMES.
    # Informational for the OpenFOAM binding: it always writes every quantity in
    # OpenFOAMModel.EXTRACTABLE_QUANTITIES ("U_x","U_y","U_z","U_MAG","TKE",
    # "ALPHA_WATER","u_fluct","v_fluct","w_fluct") to results-detailed-*.csv for
    # every run, so the calibration subset below can be changed afterwards without
    # re-running OpenFOAM (see module docstring, --only_bal_mode).
    'extraction_quantities': ["U_x", "U_y", "U_z", "TKE", "ALPHA_WATER"],

    # Quantities used for BAL calibration - must match columns in measurements.csv.
    # Can be overridden per run with --calibration_quantities; combine with
    # --only_bal_mode True to re-calibrate on a different subset from stored runs.
    'calibration_quantities': ["U_x", "U_y", "U_z"],

    # Three relative error terms, each a fraction of the measured value, added to
    # the observation variance alongside the absolute <target>_ERROR column. Each is
    # one number for every calibration target, or a dict with one per target, e.g.
    # 'measurement_error': {'WATER DEPTH': 0.10, 'SCALAR VELOCITY': 0.15}
    # (a target the dict does not name gets 0). A number is not applied to targets
    # measured from a datum (FREE SURFACE, WATER LEVEL, BOTTOM, BED ELEVATION,
    # TEMPERATURE): 0.10 of 816 m a.s.l. would be 82 m. Their error comes from the
    # <target>_ERROR column alone.
    #   measurement_error       the instrument/campaign is imprecise.
    #   gpe_error               flat stand-in for the emulator's own uncertainty.
    #                           Leave at 0.0 while include_surrogate_error is True:
    #                           the inference then uses the real per-prediction GPE
    #                           standard deviation, and a value here would count the
    #                           same uncertainty twice.
    #   model_structural_error  the solver itself is an imperfect description of the
    #                           site (unresolved processes, geometry, boundary
    #                           conditions). Independent of the emulator and NOT
    #                           supplied by include_surrogate_error. Set it only if
    #                           you can defend a value.
    'measurement_error':      0.10,
    'gpe_error':              0.0,
    'model_structural_error': 0.0,

    # Optional name of this calibration case. The results go to <res_dir>/auto-saved-results-HydroBayesCal_<calibration_case>, so that several calibrations of one model keep their results and restart data apart. None (default): <res_dir>/auto-saved-results-HydroBayesCal.
    'calibration_case': None,
    'dict_output_name': "extraction-data",
}

# ============================================================================
# SAMPLING AND BAL SETTINGS
# ============================================================================
sampling = {
    'n_cpus':    8,     # CPUs available to the BAL/surrogate layer
    'init_runs': 30,    # Number of initial parameter samples
    'max_runs':  50,    # Total runs (initial + BAL iterations)

    # Experimental design. Sobol is the default: a low-discrepancy sequence covers the
    # parameter space far more evenly than random or Latin hypercube sampling at the
    # same cost, and it is extensible, so the staged design below can grow along it.
    # Valid: random, latin_hypercube, sobol, halton, hammersley, chebyshev, grid, user.
    'parameter_distribution':    "uniform",
    'parameter_sampling_method': "sobol",

    # Grow the initial design in Sobol blocks and stop as soon as it is measurably
    # sufficient, instead of always running all init_runs. init_runs stays the ceiling,
    # so this can only ever save simulations; the ones it saves go to BAL iterations.
    # Set to False for the fixed-size initial design of earlier versions.
    'adaptive_init_runs': True,
    'init_runs_min':      None,    # first block; None -> 2**ceil(log2(4 * n_parameters))
    'tp_selection_criteria':     "dkl",

    # BAL specific
    'eval_steps':     1,      # Save surrogate and evaluate every iteration
    'prior_samples':  25000,
    'mc_samples_al':  2000,
    'mc_exploration': 1000,
    'gp_library':     "gpy",
    # Scale every calibration parameter to [0, 1] before a gpytorch emulator (gp_library "gpy") is trained. On by default since 1.14: without it, the emulators predicted far less reliably for parameters with small ranges (a roughness of a few hundredths) and could not be trained consistently. False reproduces the emulators of 1.13. The scikit-learn emulator ("skl") is not affected.
    'tp_normalization': True,
    # Mean function of a gpytorch emulator. "constant" (default): the mean function of 1.13. "hydraulic": a trend whose shape follows the physics of every calibration parameter (bed friction: h ~ n^(3/5), U ~ n^(-3/5); wall roughness: ln(ks); k-epsilon: TKE ~ Cmu^(-1/2)) and is linear in the other parameters; on analytic channel and k-epsilon test models it cut the emulator error by factors of 1.2 to 8. "linear": a linear trend in all parameters. A trend switches on tp_normalization. The scikit-learn emulator ("skl") is not affected.
    'gp_mean': "constant",

    # Feed the GPE predictive standard deviation into the Bayesian inference rather
    # than treating the surrogate predictions as exact. On by default: the emulator's
    # uncertainty is genuine uncertainty, and the BAL utility already accounts for
    # it. Keep calibration['gpe_error'] at 0.0 while this is True.
    'include_surrogate_error': True,

    # Exploration/exploitation of the BAL point selection. 'auto' (default) exploits the
    # posterior until the per-iteration diagnostic finds more than one well-separated
    # mode, then adds exploration for the remaining iterations: pure exploitation keeps
    # refining the mode it started in, which is how a local maximum survives to the end
    # of a calibration. True or False force the behaviour.
    'bal_exploration_tradeoff': 'auto',

    # Seed of every random draw of the calibration: a 'random' or 'latin_hypercube'
    # initial design (Sobol has a fixed seed of its own), and the prior sample, the
    # random parameter sets from the prior ranges on which the surrogate is evaluated,
    # out of which the posterior is accepted and the active-learning runs are picked.
    # None draws a new seed and logs it ("Random seed N ..."); put that number here to
    # repeat a calibration, or a fixed one from the start. A restart (only_bal_mode)
    # without a seed reuses the one stored in BAL_dictionary.pkl. An integer in [0, 2**32).
    'random_seed': None,
}

# ============================================================================
# EXECUTION MODES
# ============================================================================
execution = {
    'complete_bal_mode':      True,
    'only_bal_mode':          False,
    'delete_complex_outputs': False,
    'validation':             False,
    'user_param_values':      False,
}
