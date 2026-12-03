"""
TELEMAC configuration for HydroBayesCal (TELEMAC-2D + GAIA morphodynamics).

Example: Ering case, surrogate-assisted Bayesian calibration of bed-friction
zones and GAIA critical Shields parameters against measured water depth.

Consumed by ``bal_telemac.py`` via ``--config`` (default: this file); see the
dictionaries below (``paths``, ``hydrodynamic_simulation``,
``morphodynamic_simulation``, ``calibration``, ``sampling``, ``execution``) for
the configurable fields. The OpenFOAM analogue is ``config_OpenFOAM.py``.

Calibration / extraction quantity names refer to TELEMAC SELAFIN variables,
e.g. "WATER DEPTH", "SCALAR VELOCITY", "TURBULENT ENERG", "VELOCITY U/V",
"CUMUL BED EVOL".
"""

import os

# Base directory
BASE_DIR = "/home/user/hydrobayescal/examples/Telemac/Hydromorphodynamic/Ering/"

# ============================================================================
# PATHS AND DIRECTORIES
# ============================================================================
paths = {
    'case_template_dir': os.path.join(BASE_DIR, ""),
    'model_dir':         os.path.join(BASE_DIR, "simulationFiles"),
    'res_dir':           os.path.join(BASE_DIR),
    'calibration_pts_file_path': os.path.join(BASE_DIR, "measuredData", "measurements-calibration-EringCalib.csv"),
}

# ============================================================================
# SIMULATION SETTINGS
# ============================================================================
hydrodynamic_simulation = {
    'solver_name':           "Telemac2d",
    'n_processors':          16,
    'results_filename_base': "results2m3",
    'control_file':          "tel_ering_initial_NIKU.cas",
    'friction_file':         "friction_ering_MU_initial_NIKU.tbl", #Telemac friction file (if needed)
    'fortran_file':          None
}
morphodynamic_simulation= {
    'gaia_cas':                     "gaia_ering_initial_NIKU.cas",
    'gaia_results_filename_base':   "results2m3",
}

# ============================================================================
# CALIBRATION PARAMETERS - TELEMAC FRICTION ZONES + GAIA SHIELDS PARAMETERS
# ============================================================================
calibration = {
    # GAIA critical Shields parameters (per sediment class) and TELEMAC
    # bed-friction zones; names must match update_model_controls / the .cas.
    'parameters': ["gaiaCLASSES SHIELDS PARAMETERS 1",
                                    "gaiaCLASSES SHIELDS PARAMETERS 2",
                                    "zone2", # Pool
                                    "zone3", # Slackwater
                                    "zone4", # Glide
                                    "zone5", # Riffle
                                    "zone6"], # Run,

    # Parameter ranges [min, max] in the same order as 'parameters' above.
    'param_values': [[0.047, 0.070],  # critical shields parameter class 1
                          [0.047, 0.070],  # critical shields parameter class 2
                          [0.002, 0.6],  # zone2
                          [0.002, 0.6],  # zone3
                          [0.002, 0.6],  # zone4
                          [0.002, 0.6],  # zone5
                          [0.002, 0.6]],

    # Quantities to extract from simulation - USE STANDARD NAMES
    'extraction_quantities': ["WATER DEPTH", "SCALAR VELOCITY", "TURBULENT ENERG", "VELOCITY U", "VELOCITY V","CUMUL BED EVOL"],

    # Quantities used for BAL calibration - must match columns in measurements.csv
    'calibration_quantities': ["WATER DEPTH"],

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
    'init_runs': 100,   # Number of initial parameter samples
    'max_runs':  101,   # Total runs (initial + BAL iterations)

    # Experimental design. Sobol is the default: a low-discrepancy sequence covers the
    # parameter space far more evenly than random or Latin hypercube sampling at the
    # same cost, and it is extensible, so the staged design below can grow along it.
    # Valid: random, latin_hypercube, sobol, halton, hammersley, chebyshev, grid, user.
    'parameter_distribution':   "uniform",
    'parameter_sampling_method': "sobol",

    # Grow the initial design in Sobol blocks and stop as soon as it is measurably
    # sufficient, instead of always running all init_runs. init_runs stays the ceiling,
    # so this can only ever save simulations; the ones it saves go to BAL iterations.
    # Set to False for the fixed-size initial design of earlier versions.
    'adaptive_init_runs': True,
    'init_runs_min':      None,    # first block; None -> 2**ceil(log2(4 * n_parameters))
    'tp_selection_criteria':    "dkl",

    # BAL specific
    'eval_steps':    5,      # Save surrogate and evaluate every iteration
    'prior_samples': 25000,
    'mc_samples_al': 2000,
    'mc_exploration': 1000,
    'gp_library':    "gpy",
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

    # How the posterior sample is drawn from the prior samples once the likelihood
    # has been computed. Both target the same distribution; they differ in how many
    # samples come back.
    #   'rejection_sampling' (default)  keeps a prior sample with probability
    #       likelihood/max(likelihood). The samples are distinct, but their NUMBER
    #       falls as the likelihood sharpens - so a well-constrained calibration can
    #       end with a posterior too small to estimate a density from. Raising
    #       prior_samples compensates at the cost of one surrogate evaluation and one
    #       likelihood per sample; time and memory grow in proportion to their number.
    #   'bayesian_weighting'            resamples the prior with replacement in
    #       proportion to the likelihood weights, returning a full-size posterior
    #       from the same likelihoods at no extra model cost. The samples repeat, so
    #       read the effective sample size it logs alongside the count.
    # Switch to 'bayesian_weighting' if a run reports the low_posterior_sample verdict:
    # the weights use the likelihoods of all prior samples, which is worth more than the
    # few samples that rejection sampling keeps. The verdict judges the effective sample
    # size, not the number of rows, so it can persist; then only more prior_samples help.
    'posterior_sampling_method': 'rejection_sampling',
}

# ============================================================================
# OUTPUT EXTRACTION
# ============================================================================
extraction = {
    # When to read the model outputs: "mean_last" averages the last n_last time
    # steps (steady state), "last" takes the final one, "index" a fixed index.
    'output_extraction_time': "mean_last",
    'n_last':                 80,
    # Optional: name of a column of the calibration points file that gives an extraction time per point, in seconds on the time axis of the result files (for samples taken at different times). At a point with a time, "mean_last" averages the n_last output steps that end at that time, "last" and "index" take the step written at that time; an empty cell uses the mode above. None (default): every point is extracted with output_extraction_time.
    'point_time_column':      None,
}

# ============================================================================
# EXECUTION MODES
# ============================================================================
execution = {
    'complete_bal_mode':      True,
    'only_bal_mode':          False,
    'delete_complex_outputs': True,
    'validation':             False,
    'user_param_values':      False,
}
# ============================================================================
# PLOTTING AND REPORTING SETTINGS
# ============================================================================
plotting = {

    # Used for plotting and reporting - must be in same order as 'parameters'
    'parameter_names': [
        r"$\tau_{*,\mathrm{cr},1}$",
        r"$\tau_{*,\mathrm{cr},2}$",
        r"$k_{\mathrm{s,pool}}$",
        r"$k_{\mathrm{s,slack}}$",
        r"$k_{\mathrm{s,glide}}$",
        r"$k_{\mathrm{s,riff}}$",
        r"$k_{\mathrm{s,run}}$"
    ],
    # Units for reporting and plotting - must be in same order as 'parameters'
    'parameter_units': ["-", "-", "m", "m", "m", "m", "m"],
    # Order of parameters in the BAL posterior arrays - must be in same order as 'parameters', used for plotting selected parameters.
    # When all parameters are plotted all indices must be included.
    'parameter_indices': [0, 1, 2, 3, 4, 5, 6],
    # BAL iteration(s) to plot (0-based); an iteration without a posterior is replaced by the last one that has one.
    'iterations_to_plot': [11],
    # Estimate marked in the posterior histograms: "posterior_mean", "posterior_marginal_peak" or "joint_posterior_MAP"
    'posterior_plotting_option': "posterior_marginal_peak",
}
