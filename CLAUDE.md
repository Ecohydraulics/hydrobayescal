# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

HydroBayesCal performs surrogate-assisted Bayesian calibration of expensive hydro- and morphodynamic
models. A Gaussian Process Emulator (GPE) is trained on a small initial design of full-complexity
simulations, then refined by Bayesian Active Learning (BAL), which iteratively picks the next
parameter set that maximises relative entropy (dkl) or Bayesian model evidence (bme). Solver
bindings exist for TELEMAC (2D/3D, incl. GAIA and multi-discharge), OpenFOAM and Delft3D-FLOW.

`src` layout, single `pyproject.toml`, no `setup.py`. Experimental design and prior sampling are
delegated to `bayesvalidrox`; the GPEs and the BAL logic are in-tree.

## Commands

```bash
pip install -e ".[dev,docs,mesh]"       # editable dev install (Python >= 3.10, tested 3.10-3.12)
pre-commit install                       # once per clone (20 MB file-size gate)
pytest                                   # test runner of record; the suite in tests/ runs without any solver
python env-scripts/sync-example-drivers.py  # after editing drivers/bal_telemac.py: regenerate its example copies
sphinx-build -b html -W docs docs/_build/html
ruff check src                           # linter declared in the dev extra
ruff check --target-version py310 --select E9,F63,F7,F82 src tests examples env-scripts docs/conf.py   # the error-only gate CI enforces
python -m build && twine check dist/*    # local release sanity check
```

Running a calibration (drivers ship WITH the installed package as data; copy one next to your config with `hydroBayesCal.copy_driver`, or run a source checkout's copy directly):

```bash
python src/hydroBayesCal/drivers/bal_telemac.py           --config src/hydroBayesCal/drivers/config_Telemac.py
python src/hydroBayesCal/drivers/bal_telemac_multiflow.py --config <config with a `multiflow` block>
python src/hydroBayesCal/drivers/bal_openfoam.py          --config src/hydroBayesCal/drivers/config_OpenFOAM.py
python src/hydroBayesCal/drivers/bal_openfoam_multiflow.py --config <config with a `multiflow` block>
python src/hydroBayesCal/drivers/bal_delft3d.py           --config src/hydroBayesCal/drivers/config_Delft3D.py
python src/hydroBayesCal/drivers/prebal_telemac_error_analysis.py --config <config>   # pre-BAL diagnostics only
```

TELEMAC must be on `PATH` before a TELEMAC run: the binding shells out to `telemac2d.py` /
`telemac3d.py`. Source `/home/modelling/telemac-v911/telemac-mascaret/configs/pysource.debian12.sh`
(or adapt `env-scripts/activateHBCtelemac.sh`, which sources the TELEMAC config plus a venv).

Releases are automated: bump `version` in `pyproject.toml` (and `release`/`version` in
`docs/conf.py`), then publish a GitHub Release tagged `vX.Y.Z`; `.github/workflows/publish.yml`
uploads to PyPI via Trusted Publishing. Never re-use a version, PyPI uploads are immutable.

## Architecture

### The abstract binding layer

`src/hydroBayesCal/hysim.py` defines `HydroSimulations(ABC)`, the single contract every solver
binding implements. It owns everything solver-independent: parsing the calibration-points CSV into
`observations` / `variances` / `measurement_errors`, the parameter dictionary and `ndim`, and the
results-folder layout. Subclasses must implement `run_multiple_simulations()` and
`output_processing()`; `extract_data_point()`, `run_single_simulation()` and
`update_model_controls()` are optional overrides that raise `NotImplementedError` by default.

Concrete bindings: `telemac/control_telemac.py` (`TelemacModel`, by far the most complete),
`openfoam/control_openfoam.py`, `delft3d/control_delft3d.py`. `multiflow.py` (`MultiflowModel`) is deliberately *not* a `HydroSimulations` subclass: it composes one single-flow model per steady discharge and re-exposes the same attribute surface the driver reads, concatenating per-flow observations and outputs into one combined space. `telemac/multiflow_telemac.py` (`MultiflowTelemacModel`) and `openfoam/multiflow_openfoam.py` (`MultiflowOpenFOAMModel`) subclass it and name their single-flow class (`model_class`), the keys every flow must give (`required_keys`) and the keys that must differ between flows (`distinct_keys`).

`HydroSimulations` also owns the result bookkeeping of the bindings that do not have their own (OpenFOAM, Delft3D): `_save_all_results()` writes the stored runs, merges the detailed results table by run index, and derives from the merged `restart_data/detailed-model-outputs.csv` the file `initial-model-outputs.json` in the per-point layout of the TELEMAC binding, `{point_id: [{quantity: value} per run]}` with every quantity (flat matrix only when no detailed rows are given). `_load_stored_outputs()` reads it back for `only_bal_mode` for any configured targets, and still reads the flat file of releases up to 1.11 (rebuilding from the detailed table when its targets differ). Both bindings forward their remaining `**kwargs` to the base class; Delft3D used to drop the three error terms. The bindings call `_save_all_results()` with all rows of the current block after every run, so it has to stay idempotent per run.

Key data contract, assumed everywhere downstream: `model_evaluations` is a 2D array of shape
`[num_runs, nloc * num_calibration_quantities]`, with quantities interleaved per location (two
quantities, two locations => columns 1-2 are location 1, columns 3-4 are location 2). Keep this
ordering when touching extraction, `rearrange_array()` or the surrogate code.

The calibration-points CSV must carry `Point, X, Y` plus a `<TARGET>_DATA` and `<TARGET>_ERROR`
column per calibration target (resolved case-insensitively). TELEMAC only: `extraction['point_time_column']` (default `None`) names an optional column with an extraction time per point in seconds on the SLF time axis (`config_telemac.point_times` / `point_time_index`); at such a point `"mean_last"` becomes the internal mode `config_telemac.MEAN_WINDOW` (the `n` steps ending there) and `"last"`/`"index"` become `"index"`. The mode is called `"mean_last"`, never `"last_mean"`. Total variance is
`measurement_error**2 + gpe_error**2 + model_structural_error**2 + site_specific_error**2`. The
three relative terms default to 0.10 / 0.0 / 0.0 as fractions of the measured value; the last comes
from the `_ERROR` column in physical units. Each relative term is a number or a dict with one share per
calibration target (`hysim.relative_error_shares`, resolved into `relative_error_shares` on the model);
a number is not applied to targets measured from a datum (`hysim.INTERVAL_SCALE_TARGETS`: water level,
bed elevation, temperature), because 0.10 of 816 m a.s.l. is 82 m. Drivers log and test the terms
through `relative_error_summary` / `largest_relative_share`, never by formatting the raw config value. `gpe_error` is 0.0 because the drivers default to
`include_surrogate_error=True`, which feeds the real GPE predictive standard deviation into the
likelihood as `model_error`; a non-zero `gpe_error` would count that twice.

Terminology in the docs: **calibration parameters** are the model parameters being adjusted,
**calibration targets** are the measured variables fitted against. The config keys keep the older
`calibration_quantities` / `extraction_quantities` names.

### The driver scripts

`src/hydroBayesCal/drivers/bal_*.py` are the orchestrators, not library code. Each one does the same four steps and
they are near-duplicates across solvers, so a change to the workflow usually has to be mirrored:

1. `load_config()` imports the `--config` Python file as a module (dicts `paths`,
   `hydrodynamic_simulation`, `morphodynamic_simulation`, `calibration`, `sampling`, `execution`).
2. `setup_experiment_design()` builds a `bayesvalidrox` `Input`/`ExpDesigns` and samples the initial
   collocation points (`sobol`, `latin_hypercube`, `halton`, `random`, ..., or user-supplied CSV).
3. `run_complex_model()` runs the initial full-complexity simulations (or reloads stored outputs in
   `only_bal_mode`).
4. `run_bal_model()` is the BAL loop: train GPE, pickle it, predict over the prior, run
   `BayesianInference` (rejection sampling for BME/RE/ELPD/IE), pick the next training point with
   `SequentialDesign`, run the model there, append, repeat.

`bal_telemac_multiflow.py` imports `setup_experiment_design`, `run_complex_model` and
`run_bal_model` from `bal_telemac.py` verbatim and only swaps in `MultiflowTelemacModel`, so
`bal_telemac.py` is the canonical driver, keep the two in sync. `bal_openfoam_multiflow.py` does the same with `bal_openfoam.py` and `MultiflowOpenFOAMModel`.

The copies of `bal_telemac.py` in `examples/Telemac/**` are generated from it by `env-scripts/sync-example-drivers.py` and may differ in their header line and default config only; `tests/test_shipped_defaults.py` enforces that. Workflow changes go into the canonical driver, never into a copy. The same test module pins the `.get()` fallbacks of optional config keys, and `tests/test_driver_end_to_end.py` runs the three `run_bal_model` on an analytic model for every emulator layout.

### Execution modes

`complete_bal_mode` and `only_bal_mode` (from the `execution` config block) select the task:

| complete_bal_mode | only_bal_mode | task |
|---|---|---|
| True | False | full surrogate-assisted calibration |
| False | False | initial full-complexity runs only, outputs stored as JSON |
| True | True, `init_runs == max_runs` | rebuild surrogate from stored runs, no BAL |
| True | True, `init_runs < max_runs` | rebuild surrogate from stored runs, then continue BAL |

`only_bal_mode` reads `restart_data/initial-collocation-points.csv` and the stored
`initial-model-outputs.json`, which is why `extraction_quantities` should be a superset of
`calibration_quantities`: any extracted quantity can become the calibration target on restart
without re-running the solver.
TELEMAC filters the stored JSON for the new targets; OpenFOAM (every extractable quantity) and Delft3D (`extraction_quantities`) rebuild from `restart_data/detailed-model-outputs.csv`.

A user-supplied design (`user_param_values`, or `'user'` as sampling method in the TELEMAC drivers) and validation runs are never staged: `run_staged_initial_design` runs them in one block.

### Surrogate and BAL internals

* `surrogate/gpe_gpytorch.py`: `GPyTraining` (single quantity, one independent GP per output column)
  and `MultiGPyTraining` (multitask). `multitask_selection` picks the task axis: `"variables"`
  (tasks = calibration quantities, the default), `"locations"`, or `"all"`.
  `"SO_sequential"` uses `SOSequentialGPyTraining` instead, independent `GPyTraining` models per calibration quantity behind the same `predict_` interface. The value comes from `sampling['multitask_selection']` in all four drivers and is validated in `HydroSimulations.__init__` (`hysim.MULTITASK_SELECTIONS`). `MultiGPyTraining.predict_(multitask_cov=True)` returns the posterior predictive covariance between the quantities per location (`_posterior_task_blocks`), which is what BAL samples from. The emulators train in double precision (`precision="double"`, the default of `GPyTraining`, `MultiGPyTraining` and `SOSequentialGPyTraining.from_training_data`; kernel and likelihood arrive from the drivers in torch's default single precision and are converted). Single precision, the only one up to 1.10.1, could not factorize the training covariance of some 30 to 80 runs of a smooth response (`NotPSDError`) and lost the posterior covariance in round-off where the emulator is nearly certain. Prediction follows the type of the stored model (`_model_dtype`), so an emulator pickled by an earlier release still predicts, in single precision; for such models a covariance block can come out indefinite, which the BAL sampler refuses, so every block passes through `bal_functions.project_to_psd` as the last operation on it. `predict_` of both classes evaluates its inputs in pieces (`PREDICTION_BUDGET`): gpytorch returns the joint distribution of all points it is given, whose covariance needed 15 GB for 25,000 prior samples, while only per-point quantities are used.
  The drivers build every multitask likelihood with `multitask_likelihood(num_tasks)` (global and per-task noise start at 1e-5, bound 1e-6). `sampling['tp_normalization']` (default `True` since 1.14; the emulator classes default to it as well, and a trend mean `sampling['gp_mean']` forces it) scales the calibration parameters to [0, 1] over the training runs (`x_min`, `x_range` on the emulator); an emulator without `x_min` (pickled before 1.12) predicts unscaled. The single-output emulator (`GPyTraining`, also inside `SO_sequential`) trains with `SINGLE_OUTPUT_ITERATIONS` at a constant `SINGLE_OUTPUT_LEARNING_RATE` in every driver; up to 1.13 a StepLR schedule froze its hyperparameters.
  Every output column is normalized by its spread over the training runs (`_output_normalization`); a column that is the same in every run (a dry calibration point) is trained on zeros and returned with its value and zero emulator uncertainty, and non-finite training outputs are refused up front (`_require_finite_outputs`).
* `surrogate/gpe_skl.py`: `SklTraining`, the scikit-learn alternative (`gp_library="skl"`).
* `surrogate/validation_metrics.py`: `validation_error` and `save_valid_criteria`, shared by both emulator modules, which re-export them.
* `surrogate/bal_functions.py`: `BayesianInference` (likelihood, rejection sampling, BME/RE/ELPD/IE)
  and `SequentialDesign` (candidate exploration plus the `dkl`/`bme` utility functions).
  `BayesianInference.calculate_prior_likelihood()` is the one place that chooses the form of the likelihood (with or without a model error); anything that has to agree with the calibration calls it. In `SequentialDesign.run_sequential_design`, the candidates come from the prior sample, the exploration half of the trade-off is `space_filling_scores` (distances in the unit hypercube of the prior sample), utilities are normalized over the finite scores so that a failed candidate (`-inf`) ranks last, and a utility that says nothing falls back to the space-filling score (`global_mc`).
* `surrogate/exploration.py`, `doepy/`: candidate generation and design-of-experiments helpers. The criteria of `Exploration` expect coordinates scaled to the unit hypercube.
* `surrogate/posterior_analysis.py`: report-only analysis of the posterior (marginal peaks, joint optimum, equifinality, modes, refinement). A posterior from `bayesian_weighting` repeats rows, so everything that depends on the sample size uses `effective_sample_size`, and the joint density works on the distinct rows with their multiplicity. `refine_joint_optimum` searches in the unit hypercube with a finite-difference step of `REFINEMENT_STEP`, which also an emulator in single precision can resolve (the default step of the optimizer is below its resolution).
* `surrogate/target_agreement.py`: the report-only closing step every `bal_*` driver runs
  after the BAL loop. Modeled vs. measured calibration targets before calibration (the
  initial-design ensemble) and after it (the posterior predictive, i.e.
  `BayesianInference.posterior_output` of the last iteration), the verdict that separates
  a systematic over-/underestimation from scatter, and the figure in
  `visualize/agreement_plots.py`. Stores its series in `BAL_dictionary.pkl` under
  `target_agreement`; `drivers/plot_target_agreement.py` replots them. Never raises.

### Output layout

Everything is written under `<res_dir>/auto-saved-results-HydroBayesCal/`, or `<res_dir>/auto-saved-results-HydroBayesCal_<calibration_case>/` when `calibration['calibration_case']` is set (`hysim.results_folder_name`; the default `None` keeps the old name so that earlier results stay restartable):
`calibration-data/<quantities joined by _>/` (BAL_dictionary.pkl, model outputs),
`restart_data/` (collocation points, initial-model-outputs.json), `surrogate-gpe/<exploit>_<util>/`
(pickled GPEs per iteration), `plots/`. In multiflow runs each flow additionally gets its own
`<res_dir>/flow-<name>/` tree.

### Shared helpers

`function_pool.py` is imported with `from ... import *` by the bindings and drivers, so it also
supplies `os`, `subprocess`, `np`, `math`, `pickle` and `logger` to them. Adding or renaming a
symbol there can silently shadow names in those modules. It holds JSON/CSV output bookkeeping
(`update_json_file`, `update_collocation_pts_file`, `filter_model_outputs`, `rearrange_array`),
raster/mesh utilities, and the report-only roughness-identifiability diagnostic
(`diagnose_roughness_identifiability` / `log_roughness_identifiability`).

Logging goes through `utils/config_logging.py`, which exposes `logger` (named `HydroBayesCal`), `logger_warn` and
`logger_error`. Messages go to the console from the import on; `logfile.log`, `warnings.log`, `errors.log` are written into `asr_dir`, because `HydroSimulations.__init__` (and `MultiflowModel` for its combined folder) calls `setup_file_logging(asr_dir)`. That call is idempotent per folder, closes the files of an earlier folder and appends, so an `only_bal_mode` restart keeps the log of its runs.

`extract.py` is the only public API surface (`hbc.extract_results(...)`): standalone point
extraction from SELAFIN (2D/3D, with height-above-bed selection via `ELEVATION Z`) or OpenFOAM VTK,
with no model instance or folder conventions involved.

## Conventions

* Solver-facing strings are load-bearing and must survive refactors: TELEMAC `.cas` keywords (matched
  as both `KEYWORD = value` and `KEYWORD : value`), friction-zone names in the `.tbl` file (a
  calibration parameter naming a friction zone must be prefixed `zone`/`Zone`/`ZONE`), GAIA
  `CLASSES SHIELDS PARAMETERS n` (prefixed `gaia` in the config), SELAFIN variable names (16-char,
  e.g. `TURBULENT ENERG.`), GAIA layer ratios `LAY<layer> SAND RAT<class>` (layer first, sand class last; built by `config_telemac.gaia_sand_ratio_variable`, used by the `gaia_layer_average` extraction), OpenFOAM `system/controlDict`, Delft3D `.mdf` keywords. The Python
  attribute names are shared across bindings, the software-facing values are not.
  `telemac/config_telemac.py` maps variable names to TELEMAC vs GAIA and holds the parameter CSVs
  shipped as package data.
* NumPy-style docstrings on public classes and functions (rendered by Sphinx + napoleon).
* Do not commit files larger than 20 MB. Example folders are tracked but their large data files are
  excluded through the auto-generated tail of `.gitignore`; after adding example data run
  `bash env-scripts/update-large-file-ignores.sh` and commit the updated `.gitignore`. Enforced by
  pre-commit locally and by `.github/workflows/check-file-size.yml` server-side.
* Branch off `main` and open a pull request rather than pushing to `main`.
* `.github/workflows/tests.yml` runs on every push to any branch and on every pull request: the error-only ruff gate, `pytest` on Python 3.10 and 3.12 (CPU build of torch), and the documentation build with the Read the Docs inputs (`docs/requirements-docs.txt`, mocked heavy imports, `-W`). A workflow runs for a push only if the pushed branch contains the workflow file.
* Update `CHANGELOG.md` (Keep a Changelog format) for user-visible changes.
