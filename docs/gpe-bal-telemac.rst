.. BAL Telemac

TELEMAC & OpenFOAM Bindings
===========================

A complete surrogate-assisted calibration using Gaussian Process and Bayesian Active Learning (BAL) is performed for a hydrodynamic model using Telemac or OpenFOAM and is launched with the main script as follows:

.. image:: _static/UML-bal-reduced.png
   :alt: UML complete surrogate assisted calibration
   :width: 80%
   :align: center

TELEMAC simulation folder
-------------------------

To run HydroBayesCal using Telemac, you need to have Telemac installed in your PC and all the necessary files to run a hydrodynamic model.
First, create a folder called **telemac_simulation** and copy the necessary files for a Telemac simulation into it:
For example, for a hydrodynamic numerical model you might require:

- **telemac.cas:** Numerical configuration of the hydrodynamic model.
- **liquid.liq:** Liquid boundary condition (flow inflow/outflow) (in case of unsteady flow, a .liq file is needed)
- **boundary-conditions.cli:** File that defines the type and location of the boundary conditions.
- **geometry.slf:** File that defines the mesh structure for the hydrodynamic model.
- **zones.tbl:** File that defines the roughness zones of the mesh.
- **rating-curve.txt:** File that defines the stage-discharge rating curve of the outlet boundary condition.

.. admonition:: Note

    - *Please, before starting any BAL calibration, check that your hydrodynamic model runs properly.*
    - *Until now, the code cannot run sediment transport model with GAIA. Only hydrodynamic simulations are possible.*

OpenFOAM simulation folder
--------------------------

To run HydroBayesCal using OpenFOAM, you need a working OpenFOAM installation (the binding is developed with OpenFOAM v2412) with ``interFoam``, ``decomposePar``, ``reconstructPar`` and ``foamToVTK`` on the ``PATH``. First, create a folder called ``case_template`` that contains a complete ``interFoam`` case. HydroBayesCal copies this folder for every simulation (into ``model_dir``) and modifies the calibration parameters in the copy. For example, a free-surface flow model requires:

- ``0/``: Initial and boundary conditions (``U``, ``p_rgh``, ``alpha.water``, ``k``, ``epsilon``, ``nut``). The bed patch in ``nut`` defines the bed roughness that HydroBayesCal changes during calibration (see :ref:`usage-openfoam`).
- ``constant/``: Mesh (``polyMesh``), gravity (``g``), fluid properties (``transportProperties``) and turbulence model (``turbulenceProperties``, including the ``kEpsilonCoeffs`` subdictionary if k-ε coefficients are calibrated).
- ``system/``: Simulation control (``controlDict``), numerical schemes (``fvSchemes``), solver settings (``fvSolution``) and domain decomposition for the parallel run (``decomposeParDict``).
- ``<start time>/`` (optional): A developed flow field (e.g., ``300/``) to hot-start every simulation. Set ``startFrom startTime`` and ``startTime`` in ``controlDict`` accordingly. HydroBayesCal also updates the roughness in this time directory, so that each simulation starts from the developed flow with its own parameter values.

The ``controlDict`` must write the fields needed for the calibration targets:

- ``k`` must be written (e.g., with a ``writeObjects`` function object), otherwise TKE is ``NaN``.
- For unsteady (URANS) simulations, a ``fieldAverage`` function object with ``U`` (``mean on; prime2Mean on;``) adds the resolved velocity fluctuations to the TKE. Start the averaging (``timeStart``) after the flow has adjusted to the new parameter values.
- HydroBayesCal averages the last ``n_avg_timesteps`` written time steps, so ``writeInterval`` and ``n_avg_timesteps`` together define the averaging window.

The measured data are stored in a ``.csv`` file with one row per measurement point, the coordinates ``x``, ``y`` and ``z`` (column names are not case-sensitive; all three are required), and one ``<QUANTITY>_DATA`` and ``<QUANTITY>_ERROR`` column for each quantity (e.g., ``U_MAG_DATA``, ``U_MAG_ERROR``, ``TKE_DATA``, ``TKE_ERROR``). The available quantities are listed in :ref:`usage-openfoam`.

.. note::

    - *Please, before starting any BAL calibration, check that your case template runs properly with OpenFOAM.*
    - *Each simulation writes its full output. Set* ``delete_complex_outputs=True`` *if disk space is limited.*


HydroBayesCal parameters
-------------------------

A complete surrogate assisted calibration of a hydrodynamic model requires the definition of some parameters corresponding to the complex model (e.g. Telemac or OpenFOAM) and parameters for the metamodel construction based on Gaussian Process.

Example of a Telemac ``complex_model`` instance:

.. code-block:: python

    complex_model = initialize_model(
        TelemacModel(
            friction_file="/path/to/friction_file.tbl",
            tm_xd="1",
            gaia_steering_file="",
            results_filename_base="results",
            control_file="control_file.cas",
            model_dir="/path/to/model_directory/telemac_simulation",
            res_dir="/path/to/results_directory/",
            calibration_pts_file_path="/path/to/calibration_points.csv",
            n_cpus=8,
            init_runs=15,
            calibration_parameters=["zone1", "zone2", "zone3", "ROUGHNESS COEFFICIENT OF BOUNDARIES", ],
            param_values=[[0.011, 0.79], [0.011, 0.79], [0.0016, 0.060], [0.018, 0.028]],
            extraction_quantities=["WATER DEPTH", "SCALAR VELOCITY", "TURBULENT ENERGY", "VELOCITY U", "VELOCITY V"],
            calibration_quantities=["WATER DEPTH", "SCALAR VELOCITY"]
            dict_output_name="output-data",
            user_param_values=False,
            max_runs=30,
            complete_bal_mode=True,
            only_bal_mode=False,
            delete_complex_outputs=True,
            validation=False
        )
    )


In this example, the **Telemac** files are saved in **telemac_simulation** folder. The path to this folder is defined in ``model_dir``:

.. code::

    model_dir="/path/to/model_directory/telemac_simulation".

The prior assumptions for these uncertain calibration parameters are defined as four ranges in ``param_values`` following a uniform distribution limited by the minimum and maximum limits. The model is calibrated for three roughness zones and the roughness coefficients of the boundaries:

.. code::

    param_values=[[0.011, 0.79], [0.011, 0.79], [0.0016, 0.060], [0.018, 0.028]].

The measured data, stored in a `.csv` file, should consist of water depth and scalar velocity. Each of these quantities has a measurement error which is also assigned in the corresponding column in the .csv file. These quantities will be the calibration targets and are extracted from the model. The user-specified ``calibration_quantities`` are ["WATER DEPTH", "SCALAR VELOCITY"].

.. code::

    calibration_quantities=["WATER DEPTH", "SCALAR VELOCITY"]

For more details on the assignment of calibration parameters, please refer to the section :ref:`HydroSimulations_class`.

Example of an OpenFOAM ``complex_model`` instance:

.. code-block:: python

    from hydroBayesCal.openfoam.control_openfoam import OpenFOAMModel

    complex_model = OpenFOAMModel(
        case_template_dir="/path/to/case_template",
        solver_name="interFoam",
        n_processors=8,
        results_filename_base="results",
        control_file="system/controlDict",
        alpha_water_name="alpha.water",
        water_surface_alpha=0.5,
        reference_z=0.0,
        n_avg_timesteps=10,
        model_dir="/path/to/model_directory",
        res_dir="/path/to/results_directory",
        calibration_pts_file_path="/path/to/calibration_points.csv",
        n_cpus=8,
        init_runs=10,
        max_runs=20,
        calibration_parameters=["ks", "Cmu"],
        param_values=[[0.001, 0.1], [0.06, 0.12]],
        extraction_quantities=["U_x", "U_y", "U_z", "U_MAG", "TKE"],
        calibration_quantities=["U_MAG"],
        dict_output_name="output-data",
        user_param_values=False,
        complete_bal_mode=True,
        only_bal_mode=False,
        delete_complex_outputs=True,
        validation=False
    )

In this example, the OpenFOAM case is saved in the folder defined in ``case_template_dir``, which is copied into ``model_dir`` for every simulation. Each simulation runs in parallel on ``n_processors`` subdomains.

The prior assumptions for the calibration parameters are defined as ranges in ``param_values`` following a uniform distribution. The model is calibrated for the bed roughness ``ks`` (in m) and the k-ε coefficient ``Cmu``:

``param_values=[[0.001, 0.1], [0.06, 0.12]]``.

All quantities in ``extraction_quantities`` are extracted at the measurement points for every simulation, while only the quantities in ``calibration_quantities`` are used as calibration targets. Other targets can be chosen afterwards without new simulations, see :ref:`usage-openfoam`. The fields are time-averaged over the last ``n_avg_timesteps`` written time steps, and only the water phase (``alpha.water`` above ``water_surface_alpha``) is considered.

Experiment Design Definition
----------------------------

The calibration parameters are associated with uncertainty and are described as probability distributions.
To define the value ranges of the calibration parameters, **HydroBayesCal** uses the classes `ExpDesigns` and `Input` from BayesValidRox:
`Priors, input space and experimental design <https://pages.iws.uni-stuttgart.de/inversemodeling/bayesvalidrox/input_description.html>`_

If the calibration parameters are defined as distribution types, they must be specified as follows:

Example Usage
+++++++++++++

.. code-block:: python

    exp_design = setup_experiment_design(
        complex_model=full_complexity_model,
        tp_selection_criteria='dkl',
        parameter_distribution='uniform',
        parameter_sampling_method='sobol'
    )

This function returns an instance of the ``ExpDesigns`` class from BayesValidRox,
which will be used in subsequent steps.

The attribute ``exp_design.X`` stores the collocation points for the initial execution of the complex model.

Parameters
^^^^^^^^^^

**complex_model** : object
    An instance representing the hydrodynamic model to be used in the experiment.

**tp_selection_criteria** : str, optional
    The criteria for selecting new training points (TP) during the Bayesian Active Learning process.
    Default: ``'dkl'`` (relative entropy).

    Available options:
    * **"dkl"** - Relative Entropy (Kullback–Leibler divergence).
    * **"bme"** - Bayesian Model Evidence (LHS).

**parameter_distribution** : str, optional
    The criteria for selecting the parameter distribution.
    Default: ``'uniform'`` (uniform distribution).

**parameter_sampling_method** : str, optional
    The criteria for selecting the parameter sampling method.
    Default: ``'sobol'``.

   Available options:

   * **"sobol"** - Sobol sequence sampling (default; see :ref:`initial-design` for why).
   * **"random"** - Random sampling.
   * **"latin_hypercube"** - Latin Hypercube Sampling (LHS).
   * **"halton"** - Halton sequence sampling.
   * **"hammersley"** - Hammersley sequence sampling.
   * **"chebyshev"** - Chebyshev nodes, as a tensor product (see :ref:`initial-design`).
   * **"grid"** - Grid-based sampling, as a tensor product (see :ref:`initial-design`).
   * **"user"** - User-defined sampling. (Requires a user-defined .csv file with the sampling points.)

Returns
^^^^^^^

**exp_design** : object
    An instance of the experiment design object configured with the specified model and selection criteria.

Run Numerical Model with Experiment Design
-------------------------------------------

This step executes the hydrodynamic model for a given experiment design and returns
the collocation points (previously obtained in the experiment design) and the model outputs.
The collocation points are the calibration parameter sets used for the initial model runs.

Example Usage
+++++++++++++

.. code-block:: python

    init_collocation_points, model_evaluations = run_complex_model(
        complex_model=complex_model,
        experiment_design=exp_design,
    )

Parameters
^^^^^^^^^^

**complex_model** : obj
    Instance representing the hydrodynamic model to be evaluated.

**experiment_design** : obj
    Instance of the experiment design object that specifies the settings for the experimental runs.

Returns
^^^^^^^^

**collocation_points** : array
    Contains the collocation points (parameter combination sets) with shape
    ``[number of runs x number of calibration parameters]`` used for model evaluations.

**model_outputs** : array
    Contains the model outputs. The shape of the array depends on the number of calibration targets:

    - **For 1 calibration target**: ``[number of runs x number of locations]``
    - **For 2 calibration targets**: ``[number of runs x 2 * number of locations]``
      *(Each pair of columns contains the two calibration targets for each location.)*

Run BAL Calibration
-------------------

This step performs **stochastic calibration** of the hydrodynamic model using
**Surrogate-Assisted Bayesian Inversion**. The surrogate model is constructed with
**Gaussian Process Regression (GPR)**, supporting both **Single-Output GP** and **Multi-Output GP** formulations.

This approach enables:

- **Bayesian Model Inversion**, allowing uncertainty quantification of the calibration parameters
  through **Bayesian Inference**.
- **Iterative surrogate training**, where the GP metamodel is refined dynamically by adding new training points using
  **Bayesian Active Learning (BAL)** to improve calibration efficiency. The criteria for adding new training points is selected from **DKL (relative entropy)**, **BME (Bayesian Model Evidence)**
- **Methods by:** `Oladyshkin et al. (2020) <https://doi.org/10.3390/e22080890>`_.

Example Usage
+++++++++++++

.. code-block:: python

    run_bal_model(
        collocation_points=init_collocation_points,
        model_outputs=model_evaluations,
        complex_model=complex_model,
        experiment_design=exp_design,
        eval_steps=20,
        prior_samples=15000,
        mc_samples_al=2000,
        mc_exploration=1000,
        gp_library="gpy"
    )

Parameters
^^^^^^^^^^

**collocation_points** : array
    An array containing the collocation points used for model evaluations, with shape
    ``[number of initial runs x number of calibration parameters]``.

**model_outputs** : array
    Contains the outputs from the hydrodynamic model, with shape dependent on the number of calibration targets and locations.

**complex_model** : obj
    An instance representing the hydrodynamic model instance to be evaluated.

**experiment_design** : obj
    Contains the experiment design object.

**eval_steps** : int, optional
    Specifies how often the surrogate model is evaluated and saved in the surrogate model folder.
    Default is ``1`` (evaluates the surrogate model at every BAL iteration).
    Example: if 10 the surrogate model is evaluated every 10 BAL iterations.

**prior_samples** : int, optional
    The number of samples drawn from the prior distribution (prior pool).
    Default is ``10,000``.

**random_seed** : int or None, optional
    Seed of the prior sample and of the other random draws (a ``random`` or ``latin_hypercube`` initial design, rejection sampling, Bayesian weighting, the utility of the candidates), ``sampling['random_seed']``. An integer in ``[0, 2**32)``, checked before any simulation runs.
    Default is ``None``: a new seed is drawn, logged and stored as ``random_seed`` in ``BAL_dictionary.pkl``. Give that value to repeat a calibration, with any ``bal_n_jobs``. A restart (``only_bal_mode``) without a seed reuses the stored one.

**mc_samples_al** : int, optional
    The number of Monte Carlo samples used for the Bayesian inference process (taken from prior pool).
    Default is ``5,000``.

**mc_exploration** : int, optional
    The number of samples used for exploring the parameter space during the Bayesian Active Learning process. (from mc_samples_al)
    Default is ``1,000``.

**gp_library** : str, optional
    The Gaussian Process library to be used for modeling. Options include ``"gpy"`` (for GPyTorch) or ``"skl"`` (for SciKitLearn).
    Default is ``gpy``.

Returns
^^^^^^^

**None**

The following files are saved in the user-defined results directory ``res_dir`` under
the name **auto-saved-results-HydroBayesCal**:

- **BAL_dictionary**: Dictionary and ``.pkl`` file containing the data from Bayesian Active Learning.
- **updated_collocation_points**: Array and ``.csv`` file containing all the collocation points (Initial + BAL-added).
- **model_outputs**: Files ``.csv`` and ``.json`` containing all model outputs obtained from the
  collocation points and required model variables.

.. _outputs-folder:

Surrogate-Assisted BAL Calibration Outputs
++++++++++++++++++++++++++++++++++++++++++

The surrogate-assisted Bayesian Active Learning (BAL) calibration runs iteratively until the specified ``max_runs`` limit is reached.
Once the calibration process is completed, the output files are generated and organized into separate folders based on the type of data.

.. image:: _static/output-folders.png
   :alt: Post-calibration output folders
   :width: 100%
   :align: center

Each folder contains essential data that can be extracted or used for further analysis.
The generated folders and their contents are as follows:

**1. Calibration Data**
   Contains all calibration-related data for the specified calibration target(s).

   - **``BAL_dictionary.pkl``**:
     Stores Bayesian Active Learning data after iterations, including prior/posterior distributions, observations, errors,
     Bayesian Model Evidence (BME), and Relative Entropy (RE).

   - **``collocation-points-<CALIBRATION_TARGET>.csv``**:
     Lists the collocation points used during calibration, including both initial and BAL-added points for the specified ``<CALIBRATION_TARGET>``.

   - **``extraction-data-detailed.json``**:
     A JSON dictionary containing the output data from the complex model simulations for all collocation points
     and the variables in ``extraction_quantities``.

   - **``model-results-calibration-<CALIBRATION_TARGET>.csv``**:
     A CSV file storing model results for all collocation points and the specified ``<CALIBRATION_TARGET>``.

   - **``model-results-extraction.csv``**:
     Extracted model results from simulations for the variables defined in ``extraction_quantities``.

   - **``<CALIBRATION_TARGET>-detailed.json``**:
     A detailed JSON file containing extracted data for ``<CALIBRATION_TARGET>`` at each collocation point and location.

**2. Plots**
   This folder stores plots generated after the calibration process.
   The ``hydroBayesCal.visualize`` package is used to create these plots.

**3. Surrogate Models**
   Contains surrogate models developed during the calibration process. Inside this folder a subfolder will be created depending on the training point selection criteria.
   Inside the corresponding folder the surrogate models are saved as **pickle** files for further use.

   - **bal_bme**: Folder that stores the surrogate models trained with BME criteria.
   - **bal_dkl**: Folder that stores the surrogate models trained with DKL criteria.

**4. Restart Data**
   Stores data necessary for resuming the calibration process or stores independent sets of parameters with their respective outputs for surrogate validation.
   The following files are typically included:

    For resuming BAL calibration process:

    These files allow the continuation of the BAL calibration process. This is the training data for the initial surrogate model before BAL iterations.
    It is possible also to build the surrogate model with either **ALL** the restart data or just a **PART** of it. To use only a part of it, initialize the ``initial_runs`` with the desired number of initial training ponts.

   - **``initial-collocation-points.csv``**:
     Contains the initial parameter combinations used for surrogate training and further BAL calibration.
     The number of collocation points corresponds to the value assigned in ``init_runs``.

   - **``initial-outputs.json``**:
     A JSON dictionary storing initial outputs (defined in ``extraction_quantities``) from the full-complexity model at the collocation points.

   - **user-collocation-points.csv**:
     Contains the initial user-defined parameter combinations used for surrogate training and further BAL calibration.

     For validating surrogate model with independent collocation points:

   Every validation experiment is stored under its own number ``<n>``, starting at 1, so that repeating a validation does not mix its results with those of the previous one:

   - **``collocation-points-validation_<n>.csv``**: Contains the parameter combinations used for surrogate validation, independent of the training data.
   - **``model-results-validation_<n>.json``**: Stores the corresponding model outputs associated with the validation collocation points.
   - **``model-results-validation_<n>.csv``**: Contains the model outputs obtained from evaluating the validation collocation points, used for assessing the surrogate model's accuracy.

   ``TelemacModel.validation_paths()`` returns the three paths of the latest attempt, or of a given one. The unnumbered files written by versions up to 1.9.0 are read when no numbered attempt exists.


---

These organized outputs ensure a structured post-processing workflow for analyzing the calibration process.

Methods by:
Oladyshkin, S., Mohammadi, F., Kroeker, I., & Nowak, W. (2020). Bayesian3 Active Learning for the Gaussian Process Emulator Using Information Theory. Entropy, 22(8), 890.

---


#external_libraries Folder:
The library pputils-master by Pat Prodanovic (https://github.com/pprodano/pputils) is used to extract the results of the simulation file (.slf) into a .txt file, which is then stored in the results Folder.

#scripts Folder:
-auxiliary_fuctions_BAL: Auxiliary functions for the stochastic calibration of model using Surrogate-Assisted Bayesian inversion
- auxiliary_functions_telemac: Contains auxiliary functions used to modify the input and output of the telemac files. These functions are specific to the parameters that wanted to be changed at the time, but they can be used as a base on how to modify Telemac's input and output files
-init.py: Reference other folders.
