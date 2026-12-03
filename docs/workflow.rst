.. Full complexity model


Bayesian Calibration Workflow
=============================

The workflow describes the use of Bayesian Model Evidence (BME) and Relative Entropy (RE) in conjunction with a Gaussian Process Emulator,
as proposed by `Oladyshkin et al. (2020) <https://doi.org/10.3390/e22080890>`_, to iteratively improve the accuracy of a surrogate model applied
for the calibration of full-complexity hydrodynamic models.

The following steps outline the process for performing a GPE surrogate-assisted calibration of any hydrodynamic model using open-source
hydrodynamic software. Currently, model calibration is supported only with Telemac.

Step 0: Wet your (TELEMAC) Model
--------------------------------

Before the surrogate-assisted calibration can run, it needs an initial model run. The initial model needs to be fully functional with all the required simulation files.
The first model run should start with `dry conditions (read more at hydro-informatics.com) <https://hydro-informatics.com/numerics/telemac2d-steady.html>`_ and
be adapted to `wet (steady or unsteady hotstart) initial conditions <https://hydro-informatics.com/numerics/telemac2d-unsteady.html#hotstart-initial-conditions>`_ for the surrogate-assisted calibration.

.. note:: **Why hotstart the model for the surrogate-assisted calibration?**

    A hotstart simulation involves re-using the output file (.slf) of a previous simulation that began under dry conditions as a file containing the new initial conditions.
    In a typical numerical model of a fluvial ecosystem, it is common to start with dry conditions to prevent filling disconnected terrain depressions with water. However, applying wet initial
    conditions that approximately correspond to the target conditions can significantly speed up convergence.
    To expedite surrogate-assisted calibration, it is recommended to perform one dry model initialization. Afterwards, switch to fast-converging hotstart (wet initial) conditions.


.. _initial-design:

Step 1: Size and sample the initial design
------------------------------------------

Bayesian active learning does not start from nothing. It starts from a Gaussian Process
Emulator trained on an **initial design**, a set of full-complexity runs spread over the
calibration ranges, and everything it does afterwards is a refinement of that emulator.
This step decides whether the calibration can find the global maximum of the posterior at
all, and it is the one step whose cost is paid entirely in solver runs.

Why the initial design decides the outcome
+++++++++++++++++++++++++++++++++++++++++++

BAL picks each new training point where the *current* emulator says the most information
is to be gained. An emulator that has never seen a region of the parameter space cannot
report that anything is missing there, so a region the initial design skipped stays
skipped: the loop keeps refining the likelihood peak it already knows about. If that peak
is an artefact of an emulator that is wrong elsewhere, the calibration converges,
confidently, onto a parameter set the full complexity model does not support. The failure
is silent, because every diagnostic BAL computes is a diagnostic of the emulator.

Too many initial runs are wasteful in the opposite direction. Every initial run is a full
TELEMAC, OpenFOAM or Delft3D simulation, and a run spent covering the prior is a run not
spent on a BAL iteration, which targets the posterior. The initial design therefore has to
be **large enough to make the emulator trustworthy everywhere, and no larger**.

Sobol sampling, and why it is the default
++++++++++++++++++++++++++++++++++++++++++

``sampling['parameter_sampling_method'] = "sobol"`` (the default) draws the collocation
points from a Sobol sequence, a low-discrepancy quasi-random sequence. Compared with the
alternatives at the same number of runs:

* **random** sampling clusters and leaves holes, purely by chance. In five dimensions and
  50 runs the largest empty region is routinely a substantial fraction of the range.
* **latin_hypercube** fixes the one-dimensional projections, so every parameter is evenly
  covered on its own, but says nothing about the joint coverage: a Latin hypercube design
  can still leave a whole corner of the joint space empty.
* **sobol**, **halton** and **hammersley** control the *joint* discrepancy, which is
  exactly the property a Gaussian process needs, since its prediction error at a point is
  governed by the distance to the nearest training points in the full space.

Sobol has one further property the workflow depends on: it is **extensible**. The first
:math:`n` points of a Sobol sequence of length :math:`2n` are exactly the sequence of
length :math:`n`, so the design can be grown without discarding a single simulation that
has already been run. Latin hypercube and random designs have no such guarantee.

HydroBayesCal uses a scrambled Sobol sequence that starts at its first point. Of a design of :math:`2^m` runs, exactly one run then falls into each :math:`1/2^m` of the range of every calibration parameter: 16 runs test each parameter once in every sixteenth of its range. The scrambling shifts the points at random within these slices, with a fixed seed, so that the same configuration always yields the same design and no run sits on the bounds of the prior. Up to version 1.12.0 the design came from the unscrambled sequence of chaospy, which skips the first point; a 16-run design then never tried the lowest sixteenth of any range and tried another sixteenth twice.

``chebyshev`` and ``grid`` place their nodes as a tensor product, that is, every combination of a set of nodes per calibration parameter. A complete design therefore has :math:`k^d` runs for :math:`k` nodes per parameter and :math:`d` parameters. HydroBayesCal builds the smallest such product that holds ``init_runs`` points and keeps ``init_runs`` of its nodes, chosen to spread over the parameter space; the log names the size of the complete design. Set ``init_runs`` to that size (for example 16 for a 4 x 4 grid over two parameters) to run the complete grid. Beyond two or three calibration parameters, a tensor product is a poor design for a Gaussian process emulator, and ``sobol`` is the better choice.

In a staged initial design (``adaptive_init_runs``, see below), a ``random`` or ``latin_hypercube`` design is therefore grown by a fresh block of the same rule. The nodes of ``chebyshev`` and ``grid`` depend on the size of the design, so a second set of nodes neither continues nor complements the first; their later blocks are drawn as a Latin hypercube, with a warning in the log. ``initial-design.json`` records the rule every block was drawn with.

The full list of accepted methods is ``random``, ``latin_hypercube``, ``sobol``,
``halton``, ``hammersley``, ``chebyshev``, ``grid`` and ``user``. Invalid values are
rejected before the first simulation starts rather than several minutes into the run.

.. note::

   Older configurations used ``"chebyshev(FT)"`` and ``"grid(FT)"``. Those spellings are
   not rules that the underlying sampler knows; they are accepted with a warning and
   mapped to ``chebyshev`` and ``grid``.

How many initial runs are needed
+++++++++++++++++++++++++++++++++

The a-priori rule is **ten runs per calibration parameter, rounded up to a power of two**,
with an absolute floor of 16:

.. math::

   n_\mathrm{init} = 2^{\left\lceil \log_2 \max(10\,d,\ 16) \right\rceil}

where :math:`d` is the number of calibration parameters. Ten runs per dimension is the
established rule of thumb for an initial design a Gaussian process is to be fitted to. The
rounding to a power of two is not cosmetic: a Sobol sequence is balanced at
:math:`n = 2^m`, so 128 points cover the space measurably better than 100 do.

.. table:: Recommended number of initial runs

   ========================== =================== ============================
   **calibration parameters**  **10 d**            **recommended init_runs**
   ========================== =================== ============================
   2                          20                  32
   3                          30                  32
   5                          50                  64
   7                          70                  128
   10                         100                 128
   ========================== =================== ============================

:func:`~hydroBayesCal.surrogate.initial_design.recommended_init_runs` computes this and
compares it against the configured ``sampling['init_runs']`` **before the first
simulation starts**. An undersized design is logged as a warning, with the reason and the
recommended value. It is never enforced and never silently raised: spending days of
additional CPU time is the modeller's decision, not the code's.

Meeting the requirement without paying for it: the staged ladder
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

The rule above is a rule of thumb, and how many runs a *particular* calibration needs
depends on how non-linear the solver's response is, how many calibration points there are
and how precise the measurements are. None of that is known in advance, but all of it can
be measured once some runs exist. With ``sampling['adaptive_init_runs'] = True`` (the
default) the initial design is therefore run in **blocks along the same Sobol sequence**,
and measured in between:

.. code-block:: text

   block 1: runs   1-32   ->  Q2 = 0.71,  posterior samples 95    ->  insufficient
   block 2: runs  33-64   ->  Q2 = 0.89,  posterior samples 410   ->  marginal
   block 3: runs  65-128  ->  Q2 = 0.96,  posterior samples 980   ->  SUFFICIENT
                                                                      start BAL

Runs 33 to 64 are Sobol points 33 to 64 of the *same* sequence, so block 2 extends block 1
instead of replacing it and no simulation is ever wasted. The ladder starts at
:math:`2^{\lceil \log_2 4d \rceil}` runs (override with ``sampling['init_runs_min']``),
doubles, and is **capped by** ``init_runs``, so a staged design can only ever run fewer
simulations than the configuration authorises, never more. Runs saved by stopping early
are not lost either: ``max_runs`` is the total budget, so they become BAL iterations,
which target the posterior instead of covering the whole prior.

What "sufficient" means
++++++++++++++++++++++++

"Sufficient" is not a judgement call. After every block,
:func:`~hydroBayesCal.surrogate.initial_design.initial_design_sufficiency` fits an
independent Gaussian process to the runs carried out so far and evaluates the seven
measurements below. Each of them breaks Bayesian active learning in a different way when
it fails. The names in the first column are the keys under which the run reports them.

.. list-table::
   :header-rows: 1
   :widths: 22 20 58

   * - Criterion
     - Passes when
     - What it measures, and what its failure means
   * - ``predictivity``
     - median :math:`Q^2 \ge` 0.90
     - Leave-one-out predictivity of the fitted Gaussian process, per output column.
       Below the threshold the emulator cannot predict a parameter set it has not been
       trained on, so the likelihood surface BAL refines is not the solver's.
       :math:`Q^2` is measured at points the emulator did *not* see; the training fit
       itself is always perfect for an interpolating GP and says nothing.
   * - ``worst_column``
     - lowest :math:`Q^2 \ge` 0.70
     - The same score for the worst-predicted calibration point. It gets its own
       criterion because that point enters the joint likelihood with the same weight as
       every other, so a good median cannot compensate for it.
   * - ``error_bars``
     - :math:`\ge` 0.85
     - Fraction of standardised leave-one-out residuals inside the 95 % predictive
       interval. Below that the emulator is overconfident, and the active-learning
       utility is an expectation over exactly those error bars.
   * - ``posterior_resolution``
     - :math:`\ge \max(200,\ 25\,d)`
     - Accepted posterior samples. Everything downstream, the maximum included, is
       estimated from the accepted rejection sample; a handful of samples is noise and
       its maximum is a random draw. The check enlarges its own prior sample first, so
       this measures the design and not ``prior_samples``.
   * - ``data_driven``
     - :math:`\le` 0.50
     - Median emulator standard deviation over the observation standard deviation, at the
       accepted samples. Above that, the posterior is a picture of what the emulator does
       not know rather than of what the measurements say.
   * - ``stability``
     - :math:`\le` 0.25
     - Movement of the posterior mean since the previous block, in posterior standard
       deviations. Measured on the *mean*, not on the maximum: with a few hundred
       accepted samples the maximum wanders by a third of a standard deviation between
       two rejection samplings of the same emulator, so a criterion built on it would
       test the random number generator instead of the design.
   * - ``evidence_stability``
     - :math:`|\Delta \log \mathrm{BME}| \le` 1
     - Change of the log evidence since the previous block. Together with ``stability``
       this is the only pair that asks the question the ladder actually needs answered,
       namely whether adding runs still changes the answer.

The first four form the **core**: they describe the emulator and the posterior it
implies, and they can be evaluated on a single block. The last three are **refinements**,
and the two stability criteria need a previous block to compare against.

The verdict follows from that:

* ``sufficient`` when **all seven** pass. This, and only this, stops the ladder.
* ``marginal`` when the core four pass but a refinement does not. The design is usable
  but has not settled, so the ladder runs the next block.
* ``insufficient`` when any of the core four fails.

A criterion that cannot yet be evaluated counts as **not passed**, never as passed. The
first block therefore can never be ``sufficient``, and the ladder always runs at least two
blocks. That is deliberate: one block can only tell you that the emulator fits the runs it
has, not that adding runs would stop moving the answer.

When the ladder reaches the ``init_runs`` ceiling while still short of ``sufficient``, the
calibration proceeds and says so: the posterior maximum it eventually reports has to be
treated as provisional. The thresholds themselves live in
:data:`~hydroBayesCal.surrogate.initial_design.DEFAULT_THRESHOLDS` and can be overridden
per call.

Configuration
++++++++++++++

.. code-block:: python

   sampling = {
       'init_runs':                 128,      # ceiling, from the table above
       'max_runs':                  180,      # total budget: initial runs plus BAL
       'parameter_sampling_method': "sobol",
       'adaptive_init_runs':        True,     # grow in blocks, stop when sufficient
       'init_runs_min':             None,     # first block; None -> 2**ceil(log2(4 d))
   }

Set ``adaptive_init_runs = False`` for the fixed-size initial design of earlier versions,
in which all ``init_runs`` simulations are run in one block and no gate is applied.

Two kinds of design are never staged, whatever ``adaptive_init_runs`` is set to. A design supplied by the user is run exactly as given, because no sampling rule regenerates it and the ladder could not extend it; the number of supplied parameter sets has to equal ``init_runs``, otherwise the calibration stops before the first simulation. Validation runs (``validation = True``) are also run in one block, because a validation set that stops as soon as an emulator of it is sufficient no longer has the size that was asked for.

.. warning::

   When the ladder stops early, the number of initial runs actually carried out is
   smaller than the configured ``init_runs``. That number is written to
   ``restart_data/initial-design.json`` and logged, and it is the value to put into
   ``sampling['init_runs']`` before restarting the calibration with ``only_bal_mode``,
   which reads exactly ``init_runs`` rows from ``initial-collocation-points.csv``.


Step 2: Assign the calibration settings
---------------------------------------

As it was mentioned before the calibration process involves two well defined parts in the code. Both processes depend on the user-defined settings, i.e. the calibration parameters to adjust
and the calibration targets to fit against (see :ref:`terminology`), which are essential
to run the code properly.
Firstly, the initialization of all settings must be done in the ``src/hydroBayesCal/drivers/bal_telemac.py`` Python script. ``bal_telemac.py`` is the main script that runs the calibration process and
calls the necessary instances of the classes that run the hydrodynamic model, creation of surrogate models and BAL.


.. _HydroSimulations_class:

Functioning of the HydroSimulations Class
+++++++++++++++++++++++++++++++++++++++++

The **HydroSimulations** class manages and runs hydrodynamic simulations within the context of Bayesian Calibration using a Gaussian Process Emulator (GPE). The class is designed to handle simulation setup,
execution, and result storage while managing calibration parameters and Bayesian Active Learning (BAL) iterations.

This class contains the general attributes that a hydrodynamic simulation requires to run. The attributes are:

* **control_file**: Name of the file that controls the full complexity model simulation (default is "control.cas" as an example for Telemac).

* **model_dir**: Full complexity model directory where all simulation files (mesh, control file, boundary conditions) are located.

* **res_dir**: Directory where a subfolder called "auto-saved-results-HydroBayesCal" will be created to store all the result files.
  Additionally, subfolders for plots, surrogate models, and restart data will be created. The log files ``logfile.log``, ``warnings.log`` and ``errors.log`` are written into this folder as well and appended to, so that a restart with ``only_bal_mode`` keeps the log of the runs it builds on.

* **calibration_case** (optional, ``calibration['calibration_case']`` in a configuration, default ``None``): name of the calibration case. The results then go to ``auto-saved-results-HydroBayesCal_<calibration_case>``, so that several calibrations of one model, for instance on other calibration parameters or targets, keep their results, surrogates, restart data and logs apart. Without a name the folder keeps the name of earlier releases, and their results remain restartable.

* **calibration_pts_file_path**: File path to the calibration points data file. Please check documentation for further details of the file format.

.. table:: Measurement Data

   ======================= ================== ================== ====================== =============== ====================== ===============
   Point                   X                  Y                  MEASUREMENT 1           ERROR 1        MEASUREMENT 2           ERROR 2
   ======================= ================== ================== ====================== =============== ====================== ===============
   [Point data row 1]      [X value]          [Y value]          [Measurement 1 value]  [Error 1 value]  [Measurement 2 value]  [Error 2 value]
   [Point data row 2]      [X value]          [Y value]          [Measurement 1 value]  [Error 1 value]  [Measurement 2 value]  [Error 2 value]
   [Point data row 3]      [X value]          [Y value]          [Measurement 1 value]  [Error 1 value]  [Measurement 2 value]  [Error 2 value]
   ======================= ================== ================== ====================== =============== ====================== ===============

* **n_cpus**: Number of CPUs to be used for parallel processing (if available).

* **init_runs**: Initial runs of the full complexity model (before Bayesian Active Learning).

* **calibration_parameters**: Names of the considered calibration parameters (e.g., roughness coefficients, empirical constants, turbulent viscosity, etc.),
  any uncertain parameter that can be introduced in the numerical model for calibration purposes.

  * **Notes**:

    * No limit in the number of calibration parameters.
    * For Telemac users, the calibration parameters **MUST** coincide with the **KEYWORD** in Telemac found in the `.cas` file.
      The notation should be BOTTOM FRICTION = 0.025 in the `.cas` file. **IMPORTANT: (with ' = ' not with ' : ')**
      You can find more details in the `Telemac User Manuals <https://wiki.opentelemac.org/doku.php#principal_documentation>`_.

    .. code-block:: python

       calibration_parameters = ["LAW OF FRICTION ON LATERAL BOUNDARIES", "INITIAL ELEVATION", "BOTTOM FRICTION"]  # Correspond to KEYWORDS in TELEMAC .cas file

    * If you want to calibrate different values of roughness coefficients in roughness zones, the roughness zones description MUST be indicated in the .tbl file.
    * The friction zone name **MUST** be indicated in the friction file .tbl. More information on friction zones in Telemac in `Friction (Roughness) Zones <https://hydro-informatics.com/numerics/telemac/roughness.html>`_
    * The calibration zone **MUST** contain the word zone,ZONE or Zone as a prefix in the calib_parameter field.

    .. code-block:: python

       calibration_parameters = ['zone1', 'zone2', 'Zone3','ZONE99999100']  # 3 friction zones numbered as 1, 2, and 3

* **param_values**: Value ranges considered for parameter sampling.

    .. code-block:: python

       param_values = [[min1, max1], [min2, max2], ...]

* **calibration_quantities**: Names of the calibration targets, i.e. the measured variables
  the model is fitted against (see :ref:`terminology`).

    .. code-block:: python

       calibration_quantities = ['WATER DEPTH']  # Single calibration target
       calibration_quantities = ['WATER DEPTH', 'SCALAR VELOCITY']  # Multiple calibration targets


* **extraction_quantities**: Variables to be extracted from the model output files. Generally the same as, or more than, the calibration targets. Any extracted variable can be promoted to a calibration target when restarting with ``only_bal_mode = True``, without re-running the model.

    .. code-block:: python

      calibration_quantities = ['WATER DEPTH'] # WATER DEPTH as the calibration target.
      extraction_quantities = ['WATER DEPTH', 'SCALAR VELOCITY', 'TURBULENT ENERG', 'VELOCITY U', 'VELOCITY V'] # Calibration and additional variables to be extracted.

    Any of these additional extracted variables can be used for calibration purposes.
* **dict_output_name**: Base name for output dictionary files where the outputs are saved as `.json` files.

* **user_param_values**: (Default: ``False``). Boolean variable that enables the use of user-defined collocation points taken from a .csv file located in the restart folder. In the TELEMAC drivers, selecting ``"user"`` as ``parameter_sampling_method`` has the same effect.

  - If ``True``: Collocation points are taken from the user-defined .csv file.
  - If ``False``: Sampling methods from BayesValidRox according to the available sampling options.

    Available options:

  * **"sobol"** - Sobol sequence sampling (default, see :ref:`initial-design`).
  * **"random"** - Random sampling.
  * **"latin_hypercube"** - Latin Hypercube Sampling (LHS).
  * **"halton"** - Halton sequence sampling.
  * **"hammersley"** - Hammersley sequence sampling.
  * **"chebyshev"** - Chebyshev nodes, as a tensor product (see :ref:`initial-design`).
  * **"grid"** - Grid-based sampling, as a tensor product (see :ref:`initial-design`).
  * **"user"** - User-defined sampling.

    If "user" is selected, a ``.csv`` file containing user-defined collocation points must be provided
    in the restart data folder. The file should follow this format:

.. table:: User-Defined Collocation Points

   ================== ================== ================== ================== ==================
   **param1**          **param2**        **param3**         **param4**         **param5**
   ================== ================== ================== ================== ==================
   0.148              0.770               0.014              0.014              0.700
   0.066              0.066               0.066              0.066              0.066
   ================== ================== ================== ================== ==================

* **max_runs**: Maximum (total) number of model simulations, including initial runs and Bayesian Active Learning iterations.

* **complete_bal_mode**: (Default: ``True``). Boolean variable to select a complete BAL calibration or not.

  - If ``True``: Bayesian Active Learning (BAL) is performed after the initial runs, enabling a complete surrogate-assisted calibration process.
    **This option MUST be selected if you choose to perform only BAL** (i.e., when ``only_bal_mode = True``).
  - If ``False``: Only the initial runs of the full complexity model are executed, and the model outputs are stored as ``.json`` and ``.csv`` files.

* **only_bal_mode**: (Default: ``False``). Boolean variable to select the BAL or not.

  - If ``False``: The process will either execute a complete surrogate-assisted calibration or only the initial runs, depending on the value of ``complete_bal_mode``.
  - If ``True``: Only the surrogate model construction and Bayesian Active Learning of preexisting model outputs at predefined collocation points are performed.
    **This mode can be executed only if either a complete process has already been performed** (``complete_bal_mode = True`` and ``only_bal_mode = True``)
    **or if only the initial runs have been executed** (``complete_bal_mode = False`` and ``only_bal_mode = False``). It is possible also to build the surrogate model with either **ALL** the restart data or just a **PART** of it. To use only a part of it, initialize the ``initial_runs`` accordingly.

* **validation**: (Default: ``False``). Boolean variable to select the creation of a independent set of collocation points and outputs for surrogate validation purposes.
  If ``True``, creates output files (inputs and outputs) for validation of the surrogate model. If it is True, the validation data is saved in the restart data folder. In the TELEMAC binding every validation experiment is stored under its own number (``collocation-points-validation_<n>.csv``, ``model-results-validation_<n>.json``), so a repeated validation does not overwrite or extend the previous one.

* **extraction** (optional block of a TELEMAC configuration): defines when the model outputs are read from the result files.

    .. code-block:: python

       extraction = {
           'output_extraction_time': "mean_last",  # "mean_last", "last" or "index"
           'n_last':                 80,           # time steps averaged by "mean_last"
       }

  ``"mean_last"`` averages the last ``n_last`` printout time steps, which suits a simulation that has reached a steady state, ``"last"`` takes the final time step. The same setting applies to the runs of the initial design and to every run selected by Bayesian active learning, so that the surrogate is trained on one consistently defined quantity. Without the block, the last 80 time steps are averaged.

  Measurements taken at different times, for instance bed samples of several surveys or gauge readings during a flood, are compared with the model output at their own time when ``extraction['point_time_column']`` names a column of the calibration points file that holds the time of every point, in seconds on the time axis of the result files (TELEMAC and GAIA write the simulated time, which a hot start continues). At a point with a time, ``"mean_last"`` averages the ``n_last`` printout steps that end at that time, and ``"last"`` and ``"index"`` take the step written at that time; a point with an empty cell is extracted with ``output_extraction_time``. The result files therefore have to hold an output at every measurement time (``GRAPHIC PRINTOUT PERIOD``). A time without output, a window that starts before the first output, or a value that is not a number of seconds (a date, for instance) is refused with the point named, the last one when the model is constructed. Without the key (the default) every point is extracted with ``output_extraction_time``, also if the calibration points file has a column called ``time``. ``hbc.extract_results(..., point_time=...)`` takes the same per-point times.

* **Shortcut Combinations and Their Corresponding Tasks**:


.. table:: Task Descriptions

   ===================== =================================== ============================================================================
   **complete_bal_mode**  **only_bal_mode**                   **Task Description**
   ===================== =================================== ============================================================================
   True                  False                                Complete surrogate-assisted calibration
   False                 False                                Only initial runs (no surrogate model)
   False                 False, with ``validation=True``      Only initial runs (for validation data)
   True                  True, with ``init_runs = max_runs``  Only surrogate construction with a set of predefined runs (no BAL)
   True                  True, with ``init_runs > max_runs``  Surrogate model construction and Bayesian Active Learning (BAL) applied
   ===================== =================================== ============================================================================



TelemacModel Class (Telemac specific parameters)
++++++++++++++++++++++++++++++++++++++++++++++++

For telemac simulations, the following parameters should be defined in the **TelemacModel** class if necesarry:

* **friction_file** :
  Name of the friction file .tbl to be used in Telemac simulations (should end with ``.tbl``); do not include the directory path.

* **tm_xd** :
  Specifies the Telemac hydrodynamic solver, either ``Telemac2d`` or ``Telemac3d``.

.. code-block:: text

   tm_xd = "1"  # Telemac 2D
   tm_xd = "2"  # Telemac 3D

* **gaia_steering_file**:
  Name of the GAIA steering file of a coupled hydro-morphodynamic simulation; ``None`` for a hydrodynamic simulation.

* **gaia_layer_average** (optional, ``morphodynamic_simulation['gaia_layer_average']`` in a configuration):
  Sand ratios averaged over several GAIA bed layers, as derived extraction quantities that can serve as calibration targets, see :ref:`gaia-layer-average`.

* **results_filename_base** :
  Base name for the results file, which will be iteratively updated in the ``.cas`` file.
  This indicates the base name of the results file. In each run, the results file changes so
  it is used for data extraction.

.. code-block:: text

    results_filename_base="results"


.. note:: **Pre-BAL check: is roughness the identifiable calibration knob?**

    After the initial full-complexity runs (and before BAL), HydroBayesCal reports a
    physics-based *roughness-identifiability* diagnostic whenever the calibration
    targets include both a depth-like and a velocity-like target
    (``diagnose_roughness_identifiability`` / ``log_roughness_identifiability`` in
    ``hydroBayesCal.function_pool``). Since 1.8.0 it runs automatically in
    ``bal_telemac.py`` and ``bal_telemac_multiflow.py``, on the initial design and before
    the BAL loop, so an ordinary calibration reports it with no extra step;
    ``src/hydroBayesCal/drivers/prebal_telemac_error_analysis.py`` still runs it
    standalone. At a fixed discharge
    (:math:`Q = U\,A`), raising the bottom roughness slows the flow, so the water
    deepens to keep passing :math:`Q` -- depth goes up, velocity goes down. Hence the
    sign pattern of the depth-vs-velocity residuals (simulated minus observed) at the
    calibration points is diagnostic:

    * **Anti-correlated** residuals (one target simulated too high while the other
      is too low) are the fingerprint of a *roughness* error, and roughness
      calibration will converge -- the signs even tell you which way to move it:
      too deep **and** too slow means roughness is too high; too shallow **and** too
      fast means it is too low.
    * **Correlated** residuals (both targets too high, or both too low) *cannot*
      be produced by roughness alone. Roughness calibration then fights itself and
      its optimum tends to pin at a prior bound. The diagnostic logs a **warning**
      recommending a second calibration parameter -- e.g. ``VELOCITY DIFFUSIVITY``,
      the boundary friction, or the turbulence closure.

    The check is **report-only**: it never alters the sampling or the parameter set.
    It is model-agnostic (TELEMAC, OpenFOAM, ...) and works for single- and
    multi-flow calibrations. Heed the warning before committing solver hours to BAL:
    calibrating a non-identifiable roughness wastes runs and yields a bound-pinned,
    physically meaningless optimum.


Step 3: Bayesian model optimization
-----------------------------------

With the initial model setup and the measurement points, the Bayesian model optimization process has everything it needs for its iterative score calculation. The number of iterations corresponds to the user-defined limit in **``max_runs``** and the following tasks are performed in every iteration:

1. Initial surrogate model with the initial collocation points and the corresponding model outputs:

    * **Training a initial metamodel** using single or multitask Gaussian Process Regression. To train a GP metamodel, a coviariance function (kernel) must be defined.

        - `Single GP Regression  <https://docs.gpytorch.ai/en/v1.13/examples/01_Exact_GPs/Simple_GP_Regression.html>`_
        - `Multi-task GP Regression <https://docs.gpytorch.ai/en/v1.13/examples/03_Multitask_Exact_GPs/Multitask_GP_Regression.html>`_
        - `Gaussian Process Kernels <https://docs.gpytorch.ai/en/v1.13/kernels.html>`_

      How the emulator treats several outputs is set by ``sampling['multitask_selection']``:

      .. list-table::
         :header-rows: 1
         :widths: 20 80

         * - Value
           - Gaussian process emulator
         * - ``"variables"`` (default)
           - One multitask emulator per calibration point, whose tasks are the calibration targets. It learns the correlation between the targets, e.g. between water depth and flow velocity, at each point. With one calibration target it reduces to one independent emulator per calibration point.
         * - ``"locations"``
           - One multitask emulator per calibration target, whose tasks are the calibration points. It learns the correlation between the points. No correlation between the targets is modeled.
         * - ``"all"``
           - One multitask emulator whose tasks are all outputs. Its memory demand grows with the square of the number of outputs, so it suits small problems only.
         * - ``"SO_sequential"``
           - Independent single-output emulators for all calibration targets, each set up as for a calibration on that target alone. No correlation is modeled. It serves as the reference a multitask emulator has to improve on.

      The gpytorch emulators compute in double precision. Single precision, which releases up to 1.10.1 used, resolves about seven digits, and a Gaussian process needs more in two places. Its training factorizes the covariance matrix of the training runs, whose condition number grows with the number of runs and with the smoothness of the model response; with the emulator settings of the drivers and a smooth analytic response, the training failed with ``NotPSDError`` in 6 of 20 attempts at 40 training runs and in all 20 at 80. Its posterior variance is a small difference of large terms, which is lost in round-off where the emulator is nearly certain. An emulator pickled by an earlier release keeps predicting in single precision, and ``precision="single"`` in the constructor of an emulator class reproduces the earlier arithmetic. The predictions over the prior sample are evaluated in pieces, so that time and memory grow in proportion to ``prior_samples``: in a test with six outputs, 100,000 prior samples took a few seconds and kept the process at about one gigabyte.

      ``sampling['tp_normalization']`` (default ``True`` since 1.14) scales every calibration parameter to [0, 1] over the range of the training runs before an emulator is trained, and the prediction inputs with the same scale. The kernel length scales of the emulators start at about 0.7, which suits parameters of order one. On an analytic test model with a roughness in m, a Shields parameter and a discharge between 100 and 1000 m\ :sup:`3`/s (30 training runs), the emulators without scaling barely improved on the mean of the training outputs (normalized validation error 0.7 to 1.0), and with scaling reached 0.04 to 0.23. Parameters with small ranges suffer as well: for Manning's :math:`n` between 0.02 and 0.06 the 95 % interval of the emulators covered only 7 to 18 % of the test points without scaling and 92 to 100 % with it, and on a k-ε test model the single-output and multitask emulators trained on the same runs disagreed by up to 74 % of the output spread without scaling and by 9 % with it. ``False`` reproduces the emulators of releases up to 1.13; an emulator pickled by an earlier release predicts as it was trained. The option applies to the gpytorch emulators (``gp_library = "gpy"``); the scikit-learn emulator sets its RBF length scales from the physical parameter ranges.

      The single-output emulator (one calibration target, and ``"SO_sequential"``) trains its kernel hyperparameters with 300 iterations at a constant learning rate of 0.1 in all drivers (``SINGLE_OUTPUT_ITERATIONS`` and ``SINGLE_OUTPUT_LEARNING_RATE`` in :mod:`~hydroBayesCal.surrogate.gpe_gpytorch`). Up to 1.13, its learning rate halved every 5 iterations (150 at 0.07 in the TELEMAC driver and ``"SO_sequential"``, 100 at 0.5 in the OpenFOAM and Delft3D drivers), so the hyperparameters stayed near their initial values: on the k-ε test model with scaled parameters, the length scales ended at 0.4 to 1.1 where training to convergence gave 10 to 24, and the validation error of the velocity was 0.17, 0.11 and 0.040 with 8, 16 and 32 runs (converged: 0.059, 0.027 and 0.0096). Release 1.14.0 kept the drivers' settings with a constant rate: 0.079, 0.031 and 0.013 at 0.07, while 0.5 gave a different emulator for the same calibration and, without input scaling, errors of 0.6 to 0.9. Since 1.14.1 the error is 0.065, 0.028 and 0.011, in all drivers, close to that of the multitask ``"variables"`` emulator trained on the same runs (0.095, 0.033 and 0.014): in essence, both report the same values.

      ``sampling['gp_mean']`` (default ``"constant"``) sets the mean function of the gpytorch emulators (:mod:`~hydroBayesCal.surrogate.hydraulic_mean`). With the constant mean, a prediction far from the training runs returns to their average. ``"hydraulic"`` adds a trend :math:`m(\theta) = a + \sum_k b_k f_k(\theta_k)`, so that the Gaussian process learns only the departure of the model response from it, with a feature :math:`f_k` per calibration parameter whose shape follows the physics of that parameter and of the calibration target. ``"linear"`` uses :math:`f_k(\theta_k) = \theta_k` for every parameter. Either trend trains the emulators on calibration parameters scaled to [0, 1], as ``tp_normalization = True`` does: the trend acts on the physical values, and without the scaling the single-output OpenFOAM emulator with the trend had 1.1 to 11 times the error of the constant mean in the k-ε test below. The coefficients :math:`a` and :math:`b_k` start from their least-squares estimate and are trained with the kernel hyperparameters, so their sign is free: the roughness of one zone may lower the velocity in another. Kept fixed at the least-squares estimate, the trend was less accurate in most cases. With fewer than :math:`2(n_p + 1)` training runs, or when the trend does not match the output columns of the training data, the emulator keeps the constant mean. A power or logarithm needs a positive parameter: a parameter whose uniform prior range or whose training values reach zero gets the linear trend, and below a hundredth of the smallest training value the feature is held constant, so that a prior sample at or below zero (normal prior) gets a finite prediction.

      * **Bed friction** (TELEMAC, Delft3D). In the normal flow of a wide channel at constant unit discharge, the water depth (and the water-surface elevation) scales with :math:`n^{3/5}`, :math:`k_{St}^{-3/5}` or :math:`C^{-2/3}` (Manning, Strickler, Chezy), the depth-averaged velocity with the inverse power, and the turbulent kinetic energy like the depth (:math:`u_*^2 = g h S`). An equivalent sand roughness :math:`k_s` (Nikuradse, Haaland, log wall, Colebrook-White) enters through :math:`\ln k_s`. The law of a TELEMAC friction zone ``zone<id>`` is read from the friction data file (``.tbl``), the law of a ``FRICTION COEFFICIENT`` (TELEMAC-2D) or ``FRICTION COEFFICIENT FOR THE BOTTOM`` (TELEMAC-3D, default Nikuradse) parameter from ``LAW OF BOTTOM FRICTION``, and the Delft3D one from ``roughness_formulation``.
      * **Wall roughness and k-ε coefficients** (OpenFOAM). The wall roughness ``ks`` enters velocities and turbulence quantities through the log law, :math:`\ln k_s`. In the equilibrium (log) layer, the turbulent kinetic energy is :math:`k = u_*^2 / \sqrt{C_\mu}`, so ``Cmu`` enters ``TKE`` as :math:`C_\mu^{-1/2}` and the velocity fluctuations as :math:`C_\mu^{-1/4}`. The other k-ε coefficients, and ``Cmu`` for the velocities, get a linear trend. Since :math:`u_*` depends on :math:`k_s`, the turbulent kinetic energy is a product of a function of :math:`C_\mu` and one of :math:`k_s`; a product feature made the emulators less accurate in the test below and is not used.
      * All other parameters and calibration targets (e.g., ``ALPHA_WATER``) get a linear trend.

      The k-ε test is a fully developed open-channel flow at fixed discharge, solved in the vertical with the standard k-ε model, a rough-wall log law with :math:`\kappa = 0.41` at the bed and the calibrated coefficients in the flow, as an OpenFOAM flume with wall functions; the calibration targets were ``U_x`` and ``TKE`` at three heights (300 test parameter sets), the emulators were set up as in the OpenFOAM driver. With ``Cmu`` in [0.06, 0.12] and ``ks`` in [0.001, 0.05] m (the shipped configuration) and 8, 16 and 32 training runs, the hydraulic mean reduced the normalized validation error of the velocity from 0.090, 0.042 and 0.015 to 0.022, 0.0070 and 0.0027 (single output) and from 0.13, 0.054 and 0.027 to 0.030, 0.0092 and 0.0036 (``"variables"``), and that of the turbulent kinetic energy from 0.073, 0.023 and 0.0095 to 0.043, 0.012 and 0.0040 (single output) and from 0.099, 0.035 and 0.019 to 0.040, 0.010 and 0.0050 (``"variables"``). With ``C1``, ``C2`` and ``sigmaEps`` calibrated as well (16 and 32 runs), the error of the velocity fell by a factor of 1.6 to 2.3 and that of the turbulent kinetic energy by a factor of 1.2 to 1.5.

      For bed friction, an analytic compound channel served as test (main channel and floodplain with their own roughness, water depth and velocity at a point in each, 2,000 test parameter sets). Single-output emulators with scaled parameters reached the following normalized validation errors with 8, 16 and 32 training runs: for Manning's :math:`n`, 0.17, 0.062 and 0.018 with the constant mean and 0.050, 0.018 and 0.010 with the hydraulic mean; for :math:`k_s` between 0.002 and 0.6 m, 0.41, 0.28 and 0.18 against 0.049, 0.042 and 0.026. The linear trend improved the constant mean by 14 to 40 %. The gain is not universal: for a single channel with Manning's :math:`n` between 0.02 and 0.06 and a discharge factor between 0.8 and 1.2 (10 training runs), where the depth scales with the product :math:`(nQ)^{3/5}` that an additive trend cannot represent, the ``"variables"`` emulator with the hydraulic mean had 0.9 to 1.6 times the error of the one with the constant mean (errors of 1 to 5 % of the output spread in both cases). The trend pays off most where a parameter spans an order of magnitude or more, as a sand roughness usually does: with :math:`k_s` between 0.002 and 0.6 m in the same channel, its error was 6 to 42 % of that of the constant mean in both layouts. In the compound-channel test, the 95 % interval of the emulator with the constant mean covered only 7 to 18 % of the Manning test points without ``tp_normalization`` and 92 to 100 % with it; the interval is what the Bayesian active learning relies on, which is why input scaling is on by default since 1.14.

      The noise terms of the multitask likelihoods (global and per task) start at 1e-5 with 1e-6 as lower bound in every layout (:func:`~hydroBayesCal.surrogate.gpe_gpytorch.multitask_likelihood`), because a deterministic model carries no noise. Up to 1.11, ``"locations"`` and ``"all"`` started from gpytorch's initial value of about 0.7 with a bound of 1e-3, and the per-task noise of ``"variables"`` from 0.7 as well; on the analytic test model this made the validation error of those emulators 1.5 to 2.5 times larger.

      An unknown value is rejected when the model is constructed, before any simulation. ``sampling['bal_n_jobs']`` (default ``-1``, all cores) sets the number of processes that score the candidate parameter sets of the Bayesian active learning; ``1`` scores them in the calling process.

    *  **Surrogate model predictions**  using the trained metamodel to predict the model outputs at  Monte Carlo collocation points according to the user-defined prior samples (taken from a uniform distribution).
2. Bayesian Inference in light of measured data
    *  **Bayesian Inference** through the calculation of likelihood functions based on surrogate model predictions , measurements and the errors. Note that the errors are taken from the calibration points file (.csv) in **calibration_pts_file_path**. Those errors must include measurement and surrogate errors :math:`{\varepsilon}^2=({\varepsilon}^2_{measured} + {\varepsilon}^2_{surrogate})`
    *  **Uncertainty quantification** of calibration parameters by estimating their posterior distributions using rejection sampling.
3. Bayesian Active Learning (BAL) iterations (**heavy computation load**).
   In each BAL iteration, the following steps are performed:

   * From the original prior sample pool (``prior_samples``), the code selects the MC samples using their indices (i.e. collocation points) that have not been used in previous steps, according to the number set in ``mc_samples_al``.
   * Instantiate an active-learning output space as a function of a user-defined size (``mc_samples_al``) and the computed surrogate prediction and standard-deviation arrays.
   * Calculate Bayesian model evidence (BME) and relative entropy (RE) according to the user-defined ``mc_exploration``:

     - **Bayesian model evidence** rates the model quality compared with available measured data (`Bayesian Model Evidence <https://en.wikipedia.org/wiki/Marginal_likelihood>`_).
     - **Relative entropy**, also known as `Kullback-Leibler divergence <https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence>`_, measures the **information geometry** in moving from the prior :math:`p(\omega)` to the posterior :math:`p(\omega | D)` (`Oladyshkin et al. (2020) <https://doi.org/10.3390/e22080890>`_).

   * Find the best-performing calibration parameter values (maximum BME/RE scores) and set them as the new parameter set for the deterministic (TELEMAC) model.
   * Run the complex model (i.e., TELEMAC) with the best-performing calibration parameter values.
4.  Repeat the process until the maximum number of iterations or a convergence in BME/RE is reached. Consider trying more iteration steps, other calibration parameters, or other value ranges if the calibration results in physical non-sense combinations.

Where the parameter sets come from
++++++++++++++++++++++++++++++++++

* **Initial runs** of the full model: the design of ``parameter_sampling_method`` over the prior ranges (by default a scrambled Sobol sequence), or the user's collocation points.
* **Prior sample**: ``prior_samples`` random parameter sets from the prior distribution, drawn once per start of the driver with the seed ``sampling['random_seed']`` (which also seeds a ``random`` or ``latin_hypercube`` initial design). The surrogate is evaluated on it.
* **Posterior**: the part of the prior sample that rejection sampling accepts (with ``'bayesian_weighting'``, a weighted resample of it). New full-model runs are never drawn from it.
* **Active-learning runs** of the full model: each one is the best of the first ``mc_samples_al`` unused points of the prior sample. By default (``bal_exploration_tradeoff = 'auto'``) the best is the one with the highest utility; once the posterior shows more than one mode, half of the score is the utility and half the distance from the runs already made. If the utility cannot tell the candidates apart (it is zero for all of them, or could not be computed), the candidate farthest from the runs already made is taken. The runs gather where the posterior is because the utility favors parameter sets whose predictions come close to the measurements, not because they are drawn from the posterior.

The log names the source of each: one line ``Prior sample: ... random seed N`` and one line ``Next full-model run: ...`` per iteration. With ``max_runs`` equal to ``init_runs`` there is no active learning, and the log says so. Without ``random_seed``, every calibration draws another prior sample, so the posterior, its credible intervals and the next runs differ by the sampling noise. The seed that was drawn is logged (``Random seed N ...``) and stored as ``random_seed`` in ``BAL_dictionary.pkl``; setting it repeats the calibration, whatever ``bal_n_jobs`` is, because every group of candidates that a worker process scores gets a seed of its own drawn from it. A restart (``only_bal_mode``) without ``random_seed`` reuses the seed stored in ``BAL_dictionary.pkl``, so it works on the prior sample of the calibration it continues; set ``random_seed`` to draw another one. A seed has to be an integer in ``[0, 2**32)`` and is checked before any simulation runs.

The closing agreement check compares two different things with the measurements: "before calibration" are the full-model runs of the initial design over the prior ranges, "after calibration" are surrogate predictions at the posterior samples. A target agrees when its mean residual and its RMSE stay within the larger of the deadband (2 % of the mean measured value) and the mean measurement uncertainty, which includes ``calibration['measurement_error']`` times the measured value.

Staying out of a local maximum
+++++++++++++++++++++++++++++++

Every training point above is chosen by exploiting the current posterior, which is the
efficient thing to do while the posterior has a single maximum: the runs go where the
answer is. It stops being the right thing to do as soon as the posterior turns out to have
more than one mode, because pure exploitation keeps refining whichever mode the design
started in, and a mode that is never sampled again cannot overtake it. The calibration
then converges cleanly onto a local maximum.

With ``sampling['bal_exploration_tradeoff'] = 'auto'`` (the default), the per-iteration
posterior diagnostic counts the well-separated modes, and from the first iteration that
finds more than one, the point selection balances exploitation against exploration of the
parameter space for the remaining iterations. The switch is logged, and recorded per
iteration in ``BAL_dictionary.pkl`` so an archived result shows which points were chosen
under which regime. Setting the key to ``True`` or ``False`` forces one behaviour for the
whole calibration.

Exploration is scored by the distance of a candidate parameter set from the parameter sets that have been simulated, measured in the unit hypercube of the calibration ranges so that parameters with different units count alike. The exploration score and the utility, each normalized to a sum of one over the candidates, enter the ranking with equal weight. A candidate whose utility cannot be computed is ranked last. If the utility says nothing at all, because it failed or is zero for every candidate, the next point is the one farthest from the simulated ones, and the iteration is recorded as ``global_mc``.

.. note::

    Up to release 1.10.1 the exploration score was zero in all drivers. The switch was logged and recorded, but the points were selected by exploitation alone. An archived ``BAL_dictionary.pkl`` of such a version with ``exploration_tradeoff_active = True`` therefore holds points that were chosen without exploration.

.. warning::

    The last training point of the calibration is **not** the calibrated parameter set.
    Bayesian active learning selects every training point by *information gain*: the
    parameter combination that most reduces uncertainty about the posterior, which is
    not the combination that best reproduces the measurements. The calibrated
    parameter sets are derived from the posterior itself, see
    :ref:`calibrated-parameters`.


Step 4: Post-calibration data
------------------------------

The Bayesian Active Learning (BAL) process runs iteratively until the specified ``max_runs`` limit is reached.
After completion, the post-calibration data is automatically saved in a directory named
**auto-saved-results-HydroBayesCal**.

Inside this directory, you will find four subfolders containing all the necessary information
for analyzing the calibration process, including the trained GPR metamodels.

For a detailed explanation of the saved data, please refer to :ref:`outputs-folder`.


.. _calibrated-parameters:

Step 5: Derive the calibrated parameter sets
--------------------------------------------

The BAL loop stores, for every iteration, a **joint** posterior sample in
``BAL_dictionary.pkl``: the prior samples accepted by rejection sampling against the
joint likelihood over all calibration points and calibration targets. That sample, not any
single training point, is the calibration result.

Since 1.13.0 the calibrated parameter set is the vector of **per-parameter posterior
maxima**: the peak of each parameter's own posterior marginal, which is what a modeler
reads off the posterior of, for example, one roughness zone and reports with its credible
interval. The **maximum of the joint posterior probability density function**, the single
combination the measurements support most strongly once all parameters are considered
together, is still computed and reported next to it, and the diagnostics below say when
the two disagree and both should be run with the full complexity model. Up to 1.12.2 the
joint maximum was the default (``--estimate joint`` restores that rule).

Run the derivation on a finished calibration:

.. code-block:: bash

   python src/hydroBayesCal/drivers/derive_calibrated_parameters.py --config config_Telemac.py \
       --surrogate <path/to/a/pickled/gpe.pkl> --refine

It reports, for every calibration parameter:

* the **peak of that parameter's own posterior marginal**, with the credible interval.
  The peak is read directly off histograms of the accepted posterior samples (the
  most populated bin, refined to the mean of the samples inside it; adjacent bins with
  the same count are one plateau), with no smoothing, so the reported optimum is a
  property of the posterior rather than of a fitted curve. The number of bins follows
  from the sample size and the spread of the posterior instead of being fixed in
  advance, see :func:`~hydroBayesCal.surrogate.posterior_analysis.marginal_bin_count`.
  Because the modal bin of a flat-topped marginal moves with every shift of the bin
  edges, the peak is the median over 200 bootstrap resamples of the sample, and the
  standard deviation of those resampled peaks is reported as its spread
  (:func:`~hydroBayesCal.surrogate.posterior_analysis.bagged_marginal_peak`);
* the **variance reduction** relative to the prior, i.e. how strongly the measurements
  constrain that parameter at all;
* flags for parameters whose optimum is **pinned at a prior bound** (the range is too
  narrow, or that parameter alone cannot compensate the model error), whose marginal is
  **multimodal**, or that are **not identifiable** from the calibration targets.

Why the per-parameter optima are not automatically a parameter set
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

Each calibration parameter has its own posterior marginal and therefore its own
optimum. Stacking those optima into one vector, however, implicitly assumes the
parameters are independent. Under equifinality they are not: a friction zone and a
critical Shields parameter can trade off along a ridge in parameter space, so the
combination of their individual peaks falls in the empty middle of that ridge, a
parameter set the posterior considers implausible even though each component is
individually optimal.

The marginal is a *projection* of the joint posterior, and a projection loses exactly the
information that says which combinations are allowed. That is why the joint posterior is
the object of inference here and the marginals are a summary of it, never a substitute.

Locating the maximum of the joint posterior
++++++++++++++++++++++++++++++++++++++++++++

The joint maximum is found in three stages, each of which removes a specific way of
getting the wrong answer:

1. **Density ranking over the accepted samples.** The joint posterior density is estimated
   at every accepted sample from nearest-neighbour distances, and the densest sample is
   taken. Being an actual posterior sample, it is jointly consistent by construction. No
   smoothing is applied: a kernel density estimate would return the peak of the smoothed
   curve rather than of the posterior, and would pull the peak away from a prior bound.
2. **Mode detection.** A Gaussian mixture over the accepted samples, pruned by weight,
   separation and *level-set connectivity*, reports how many genuinely distinct solutions
   the posterior has. A continuous trade-off ridge counts as one mode, since every
   combination along it is about as good; only solutions separated by a real drop in
   density between them count as separate.
3. **Multi-start local refinement** (``--refine``, needs ``--surrogate``). The emulator's
   joint posterior is maximised over the continuous calibration ranges with a bounded
   quasi-Newton method, started from the highest-density samples **and from one
   representative of every detected mode**. The likelihood is the one of the calibration: it includes the variance of the emulator unless the calibration was run with ``include_surrogate_error = False``, a setting that is read from ``BAL_dictionary.pkl``. The search runs in the unit hypercube of the calibration ranges and takes the slope of the likelihood over a step of 1e-3 of each range, which also an emulator pickled in single precision by an earlier release can resolve.

Stage 3 is what makes the reported optimum both precise and global:

* Without it, the answer is the best of finitely many prior draws. With 10 000 draws in
  five dimensions the nearest draw to the true maximum is typically several percent of the
  calibration range away, and it moves from one rejection sampling to the next.
* Seeding every mode is what makes the search *global*. A local optimiser started only in
  the densest basin climbs to the top of that basin however much deeper another one is,
  and the accepted sample is densest where the emulator happens to have been sampled most,
  which is not necessarily where the best fit is. One start per basin removes that.

The agreement between the starts is reported: when all of them converge to the same
parameter set, the maximum is global over the basins the posterior exhibits; when they do
not, the posterior has several local maxima, the reported one is the highest of those
found, and the run says so.

Vetting the marginal optima against the joint optimum
++++++++++++++++++++++++++++++++++++++++++++++++++++++

Whether the marginal peaks may be reported as a parameter set is decided, not guessed,
from three measurements on the accepted sample:

* the **posterior correlation** between the parameters, i.e. whether the independence
  assumption behind stacking the marginals holds at all;
* the **Mahalanobis distance** of the marginal-peak vector under the posterior covariance,
  i.e. how unusual that combination is compared with the accepted samples themselves;
* the **joint posterior density** at that vector, as a percentile of the density at the
  accepted samples, i.e. whether the posterior puts any mass there.

Those give the **equifinality verdict**: ``consistent`` (the parameters are effectively
independent), ``acceptable`` (mildly coupled, the vector is in the posterior bulk),
``coupled`` (in the bulk, but the parameters trade off so tightly that the marginals do
not determine the combination) and ``inconsistent`` (the vector sits in a low-density
region and is not a valid parameter set at all).

How the calibrated optima are chosen
+++++++++++++++++++++++++++++++++++++

:func:`~hydroBayesCal.surrogate.posterior_analysis.select_calibrated_parameters` turns
those measurements into one decision. By default (``estimate="marginal"``) the reported set
is the marginal-peak vector unless the posterior has several well-separated modes; where the
verdict is ``coupled`` or ``inconsistent``, or the vector differs from the joint maximum,
the message says so and lists both vectors for a run of the full complexity model. With
``estimate="joint"`` (``--estimate joint``), the rule of 1.5.0 to 1.12.2 applies, in which
the joint maximum is the default and the marginal peaks have to earn their promotion:

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Posterior situation
     - Reported calibrated parameter set
   * - More than one well-separated mode
     - **None.** Several different parameter combinations reproduce the measurements
       comparably well and the posterior cannot tell them apart. Every mode
       representative is reported for the full complexity model to arbitrate.
   * - ``inconsistent``
     - **Joint maximum.** The marginal-peak vector is explicitly rejected as a parameter
       set; the marginal peaks remain valid as a per-parameter summary.
   * - ``coupled``
     - **Joint maximum.** The marginals do not determine the combination, and that they
       happen to be compatible here is a coincidence rather than a confirmation.
   * - ``consistent`` **and** every marginal peak within 0.25 posterior standard
       deviations of the joint maximum
     - **Marginal-peak vector**, confirmed by the joint maximum: both readings of the
       posterior give the same answer, and the marginals additionally carry credible
       intervals per parameter.
   * - anything else (``acceptable``)
     - **Joint maximum**, with the marginal-peak vector to be checked against it by
       running the solver at both.

Parameters flagged **non-identifiable** are marked: any value in their range fits about
as well, so the number is a placeholder the data does not support, whichever vector it
came from.

The decision, its reasoning and the parameter sets it asks to be verified are logged and
written to the ``selected`` column of ``calibrated-parameter-candidates.csv``
(``calibrated`` for the reported set, ``verify`` for the ones to run).

Running the full complexity model at the candidates
+++++++++++++++++++++++++++++++++++++++++++++++++++

With ``--write-csv`` the candidate parameter sets (marginal peaks, joint optimum,
posterior mean and one representative per posterior mode) are written to
``restart_data/user-collocation-points.csv``, together with two labelled report files
that carry the diagnostics. Then set in the configuration:

.. code-block:: python

   execution['user_param_values']  = True
   execution['complete_bal_mode']  = False
   execution['only_bal_mode']      = False
   sampling['init_runs']           = <number of candidates>

``init_runs`` matters: the run loop is bounded by it, not by the number of rows in the
CSV file. Then run the full complexity model at each candidate and compare the outputs
against the measurements:

.. code-block:: bash

   python src/hydroBayesCal/drivers/bal_telemac.py --config config_Telemac.py
   python src/hydroBayesCal/drivers/assess_calibration.py --config config_Telemac.py

Letting the full complexity model arbitrate between a handful of labelled candidates is
the honest way to close a calibration whose posterior is equifinal.

Watching the optima converge
+++++++++++++++++++++++++++++

The same diagnostics are recorded at every BAL iteration, so
``src/hydroBayesCal/drivers/plot_posteriors.py`` produces two additional figures:

* ``parameter_optimum_convergence``: each parameter's own optimum **and the joint
  maximum** against the number of training points, with the credible interval and the
  calibration range. A trace still drifting at the end means the calibration has not
  converged for that parameter; a trace sitting on a bound means it is pinned. Where the
  two traces converge onto each other, reading the posterior per parameter and reading it
  jointly give the same answer; where they stay apart, only the joint trace is a
  parameter set that can be run.
* ``marginal_vs_joint``: where the combination of the per-parameter optima sits in the
  joint posterior density, per iteration. A trace that stays low is a quantitative
  equifinality warning.

Both are reconstructed from the stored posteriors when a result file predates these
diagnostics, so archived calibrations can be analysed without being re-run.

.. note::

   All figures are rendered through LaTeX, which needs a few system packages that
   ``pip`` cannot install. If a plotting call fails with a ``RuntimeError`` quoting a
   LaTeX error, see :ref:`latex-for-plots`.

Accounting for the surrogate uncertainty
+++++++++++++++++++++++++++++++++++++++++

The Bayesian inference accounts for the emulator's own predictive uncertainty by
default (``sampling['include_surrogate_error'] = True``): the GPE standard deviation at
each predicted point is added to the observation variance, so a parameter set the
emulator is unsure about is not treated as if it had been simulated exactly. This is
also what the active-learning utility has always done, so the inference and the point
selection now make the same assumption.

The observation variance is built from three *relative* terms, each a fraction of the
measured value, plus the absolute ``<target>_ERROR`` column of the calibration-points
file:

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Setting
     - Default
     - Represents
   * - ``calibration['measurement_error']``
     - 0.10
     - The instrument or campaign is imprecise.
   * - ``calibration['gpe_error']``
     - 0.0
     - Flat stand-in for the emulator's uncertainty. Zero because
       ``include_surrogate_error`` now supplies the real per-prediction value; a
       non-zero value here would count the same uncertainty twice.
   * - ``calibration['model_structural_error']``
     - 0.0
     - The solver itself is an imperfect description of the site: unresolved
       processes, geometry, boundary conditions. Independent of the emulator and
       **not** supplied by ``include_surrogate_error``, which only ever accounts for
       the surrogate's approximation of the solver, never for the solver's own error.
       Set it if you can defend a value.

Each relative term is one number for every calibration target, or a dict with one share
per target:

.. code-block:: python

   calibration['measurement_error'] = {'WATER DEPTH': 0.10, 'SCALAR VELOCITY': 0.15}

The keys are matched without regard to case, underscores and a trailing period, a target
the dict does not name gets 0, and a key that names neither a calibration nor an
extraction quantity is refused before the first simulation, so a misspelt target cannot
silently lose its error.

A share of the measured value is an error only for a target measured from a natural zero
(water depth, velocity, turbulent kinetic energy). A target measured from a datum has
none: 0.10 of a water level of 816 m a.s.l. is 82 m, which takes the water level out of
the calibration, and a temperature near 0 degrees Celsius would get no error at all. A
single number is therefore **not applied** to ``FREE SURFACE``, ``WATER LEVEL``,
``BOTTOM``, ``BED ELEVATION``, ``BED LEVEL``, ``ELEVATION Z``, ``TEMPERATURE`` and
``WATER TEMPERATURE`` (``hysim.INTERVAL_SCALE_TARGETS``); their error comes from the
``<target>_ERROR`` column alone, in physical units, and a warning says so. Releases up to
1.15 applied it. A dict can still give such a target a share, with a warning. The log
line ``Bayesian inference: ...`` of every run lists the shares, and the targets whose
share differs from the others.

A measured value of zero has no relative error, so it needs a non-zero ``<target>_ERROR``; an observation without variance is refused before the first simulation. A calibration target that comes out the same in every run at a calibration point, such as the water depth at a point that stays dry, does not stop the emulator: the emulator returns that value there without emulator uncertainty, and the log names the point once. Such a point carries no information on the calibration parameters and is better removed from the calibration-points file.

.. warning::

   Expect the posterior to become **sharper**, not broader, relative to earlier
   versions. The old defaults added a flat 10 % emulator term on top of the 10 %
   measurement term, i.e. 14.1 % of each measured value before any site-specific
   error. A trained GPE is usually a good deal tighter than 10 %, so the total
   variance typically falls. Turning the flag on *while holding* ``gpe_error`` at 0.10
   would broaden the posterior, but that is the double-counted combination.

To reproduce the behaviour of earlier versions exactly, set **both**:

.. code-block:: python

   sampling['include_surrogate_error'] = False
   calibration['gpe_error']            = 0.10

Setting only the first leaves the emulator uncertainty represented nowhere at all,
which gives the sharpest and least defensible posterior of the four combinations. The
drivers warn about that case, and log the effective settings on every run so an
archived ``logfile.log`` records which convention produced its numbers.

.. note::

   ``RE`` (relative entropy) is the score to compare across runs: it is invariant to a
   sample-independent rescaling of the likelihood. ``BME`` and ``ELPD`` are on a
   different scale depending on whether a model error was included, so compare those
   only within a run. The stored ``log_BME`` is the exact evidence; ``BME`` is kept for
   backward compatibility and can reach ``0.0`` or ``inf`` on large problems.

.. _target-agreement:

Step 6: Check the calibrated model against its calibration targets
-------------------------------------------------------------------

Steps 4 and 5 report the calibration in *parameter* space: posterior optima, credible
intervals, evidence, relative entropy. None of them answers the question a modeller asks
first, which lives in *observation* space: does the calibrated model reproduce the
measurements, and if it does not, what kind of mismatch is left?

Every ``bal_*`` driver answers it when the BAL loop finishes, writing
``plots/<targets>/calibration-target-agreement.png`` (and ``.svg``) and logging the same
verdicts to ``logfile.log``. The figure carries one row per calibration target and one
column per calibration state:

* **before calibration**: the initial-design ensemble of full-complexity runs, i.e. the
  model across the prior ranges of the calibration parameters;
* **after calibration**: the posterior predictive, i.e. the surrogate at the parameter
  sets that rejection sampling accepted.

Each panel scatters the modeled values (y-axis) against the measured ones (x-axis) as
open black circles, with the measurement uncertainty as horizontal error bars, against
the 45-degree line of perfect agreement. The error bar is the quadratic sum of the
relative ``calibration['measurement_error']`` (the share of that target) and the absolute ``<target>_ERROR`` column
of the calibration-points file, i.e. the measurement side of the error budget only:
``gpe_error`` and ``model_structural_error`` describe the model and have no business on
a measured value.

Reading the figure:

* **Points consistently above the line** - the model overestimates that calibration
  target; **consistently below** - it underestimates it. A systematic offset is still a
  calibration-parameter problem. If the roughness reading in the column title says
  roughness is identifiable, check whether its posterior optimum pins at a prior bound
  (see :ref:`calibrated-parameters`) and widen the bound.
* **A cloud straddling the line** - the residuals change sign from point to point. No
  single value of any calibration parameter can remove that, and the figure is telling
  you to look at the mesh, the boundary conditions, the model structure or the
  measurements instead.
* **Circles on the line, error bars crossing it** - agreement within the measurement
  uncertainty. The annotation reports the share of calibration points whose error bar
  reaches the 1:1 line.

An offset counts as *systematic* only when it exceeds both a 2 % deadband and the
standard error of the mean measurement uncertainty, **and** at least 60 % of the
calibration points fall on the same side of the line. Below that it is reported as
agreement or as scatter, because sending a modeller after a calibration parameter that
is already right is the more expensive mistake.

The column titles carry the roughness reading of that state, from the same physics as
the pre-calibration diagnostic (:ref:`initial-design`): at fixed discharge, raising the
roughness deepens and slows the flow, so a roughness error shows up as **anti-correlated**
depth and velocity residuals, while **correlated** residuals (both too high, or both too
low) cannot be produced by roughness at all. Comparing the two columns therefore states
whether roughness was the identifiable calibration parameter and whether the calibration
actually moved it, or whether roughness was never the issue.

The figure can be reproduced from archived results, with different thresholds or units:

.. code-block:: bash

   python src/hydroBayesCal/drivers/plot_target_agreement.py --config config_Telemac.py \
       --units "m,m/s" --deadband 0.05

   # solver-agnostic, without a configuration:
   python src/hydroBayesCal/drivers/plot_target_agreement.py \
       --bal-dictionary <res_dir>/auto-saved-results-HydroBayesCal/calibration-data/<targets>/BAL_dictionary.pkl

The series it needs are stored in ``BAL_dictionary.pkl`` under the ``target_agreement``
key when the calibration finishes; result files written before this diagnostic existed do
not carry them, and a re-run in ``only_bal_mode`` rebuilds the surrogate from the stored
runs and writes the key without re-running the solver.

Like every other diagnostic in this package, the step is report-only: it changes no
sampling, no parameter and no result, and a failure inside it (a missing LaTeX
installation, an unwritable folder) is logged as a warning and never costs a finished
calibration.
