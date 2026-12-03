"""
TO DO: ADD DESCRIPTION
"""

import contextlib
import pickle

import numpy as np
import scipy.stats as stats
from scipy.linalg import block_diag
from scipy.special import logsumexp
import math
from joblib import Parallel, delayed
from tqdm import tqdm

from hydroBayesCal.surrogate.exploration import Exploration
from hydroBayesCal.utils.config_logging import logger, logger_warn

#: Seeds of NumPy's global generator (``np.random.seed``) are integers in ``[0, SEED_LIMIT)``.
SEED_LIMIT = 2 ** 32


#: Set once the clipping of an indefinite emulator covariance has been reported (SequentialDesign.bayesian_active_learning).
_WARNED_INDEFINITE_COVARIANCE = False


def project_to_psd(matrix, relative_floor=1e-9, return_ratio=False):
    """Clip the negative eigenvalues of a covariance matrix that round-off has made indefinite.

    A covariance computed as a difference of nearly equal terms carries the round-off error of those terms. The posterior covariance of a Gaussian process is such a difference, of the prior covariance and the part explained by the training data. Where the emulator is nearly certain, the result is orders of magnitude smaller than both, and in single precision its error can reach the size of the result. The matrix can then come out with a negative eigenvalue, and a sampler refuses it as a covariance. The matrix is symmetrized and its eigenvalues are clipped at ``relative_floor`` times the largest one, which yields a valid covariance but does not restore the digits lost to round-off. A matrix that is positive semidefinite already is returned unchanged.

    Parameters
    ----------
    matrix : array_like
        Symmetric matrix, shape ``[n, n]``, or a stack of matrices ``[..., n, n]``.
    relative_floor : float
        Smallest eigenvalue allowed, as a fraction of the largest eigenvalue of the same matrix.
    return_ratio : bool
        Also return the most negative ratio found between the smallest eigenvalue of a matrix and its largest eigenvalue in magnitude, between ``-1.0`` and ``0.0``; ``0.0`` if nothing was clipped. It measures how far the input was from a covariance. It does not tell round-off from a faulty input: a covariance below the resolution of the arithmetic it was computed in can come out with any ratio down to ``-1.0``.

    Returns
    -------
    numpy.ndarray or tuple
        The projected matrix or stack, and the ratio if requested.

    Raises
    ------
    ValueError
        If the matrix contains non-finite entries, which no clipping can repair.
    """
    matrix = np.asarray(matrix, dtype=float)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("The covariance matrix contains non-finite entries.")
    symmetric = 0.5 * (matrix + np.swapaxes(matrix, -1, -2))
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    largest = np.maximum(eigenvalues[..., -1], 0.0)
    indefinite = eigenvalues[..., 0] < 0.0
    if not np.any(indefinite):
        return (symmetric, 0.0) if return_ratio else symmetric

    magnitude = np.maximum(np.abs(eigenvalues[..., 0]), np.abs(eigenvalues[..., -1]))
    ratio = float(np.min(eigenvalues[..., 0][indefinite] / magnitude[indefinite]))
    clipped = np.maximum(eigenvalues, relative_floor * largest[..., None])
    rebuilt = (eigenvectors * clipped[..., None, :]) @ np.swapaxes(eigenvectors, -1, -2)
    rebuilt = 0.5 * (rebuilt + np.swapaxes(rebuilt, -1, -2))
    projected = np.where(indefinite[..., None, None], rebuilt, symmetric)
    return (projected, ratio) if return_ratio else projected


class BayesianInference:
    """Bayesian inference of model parameters from surrogate predictions.

    Computes the likelihood of the observations under the surrogate-model
    predictions, the Bayesian model evidence (BME) and relative entropy (RE),
    and draws a posterior parameter sample.

    Parameters
    ----------
    model_predictions : numpy.ndarray
        Array of shape ``[MC_size, n_observations]`` with the surrogate-model
        predictions.
    observations : numpy.ndarray
        Array of shape ``[1, n_observations]`` with the measured observations.
    error : numpy.ndarray
        Array of shape ``[n_observations]`` with the error/noise variances,
        inserted as-is on the diagonal of the covariance matrix.
    prior : numpy.ndarray, optional
        Array of shape ``[MC_size, n_parameters]`` with the prior parameter
        sets. If ``None``, no posterior parameter set is saved.
    prior_log_pdf : numpy.ndarray, optional
        Array of shape ``[MC_size]`` with the prior log-probabilities of each
        parameter sample in ``prior``. If ``None`` (default), the information
        entropy (IE) is not estimated. May be supplied with or without
        ``prior``.
    model_error : numpy.ndarray, optional
        Array of shape ``[MC_size, n_observations]`` with the **standard deviation**
        of each model prediction, typically the surrogate predictive standard
        deviation ``surrogate_output['std']``. Note the asymmetry with ``error``,
        which is a **variance** vector: they are combined as
        ``error + model_error ** 2``. When given, the likelihood accounts for the
        surrogate's own uncertainty instead of treating its predictions as exact,
        which broadens the posterior. Default ``None``.
    sampling_method : str, optional
        Method used to sample from the posterior distribution, one of
        ``"rejection_sampling"`` (default) or ``"bayesian_weighting"``.

        ``rejection_sampling`` accepts a prior sample with probability
        ``likelihood / max(likelihood)``, so the number of posterior samples it
        returns is roughly ``MC_size * mean(L) / max(L)``. For a sharply peaked
        likelihood - a well-constrained parameter, or many observations - that ratio
        collapses and the posterior can end up with too few samples to estimate a
        density from, however large ``MC_size`` is.

        ``bayesian_weighting`` instead resamples the prior *with replacement* in
        proportion to the normalised likelihood weights (sampling-importance
        resampling), so it returns a full-size posterior from the same likelihoods at
        no extra model cost. The trade is that the samples are no longer distinct;
        see :attr:`ess` for how much independent information they carry.
    sampling_size : int, optional
        Number of posterior samples drawn by ``bayesian_weighting``. Default
        ``None`` = as many as there are prior samples. Ignored by rejection sampling,
        whose size is set by the acceptance rate.

    Attributes
    ----------
    likelihood : numpy.ndarray
        Prior likelihood values (shape ``[MC_size]``) under a multivariate
        Gaussian distribution.
    cov_mat : numpy.ndarray
        Covariance matrix of shape ``[n_observations, n_observations]`` with the
        variances on the diagonal.
    post_likelihood : numpy.ndarray
        Likelihood values of the posterior samples.
    posterior : numpy.ndarray
        Posterior parameter sets.
    BME : float
        Bayesian model evidence, computed from prior Monte Carlo sampling.
    ELPD : float
        Expected log-predictive density (expected value of the posterior
        likelihoods).
    RE : float
        Relative entropy between prior and posterior.
    IE : float
        Information entropy (not currently computed).

    Notes
    -----
    Posterior sampling options:

    * **Bayesian weighting** weights the prior samples by their normalised
      likelihood and resamples them with replacement, so the posterior is the size
      asked for however peaked the likelihood is. The samples repeat, so read
      :attr:`ess` alongside the count.
    * **Rejection sampling** divides all likelihoods by the maximum and accepts
      sample ``i`` when ``likelihood(i) / max(likelihood) > U[0, 1]``. It yields
      distinct samples, but their number falls as the likelihood sharpens, so it
      needs a larger Monte Carlo sample when the output dimension is large.

    .. todo:: Add posterior MCMC sampling methods.
    """
    def __init__(self, model_predictions, observations, error, prior=None, prior_log_pdf=None, model_error=None,
                 sampling_method='rejection_sampling', sampling_size=None):

        self.use_log = True
        self.observations = observations
        self.error = error
        self.model_predictions = model_predictions
        self.model_error = model_error
        self.prior = prior
        self.post_sampling_method = sampling_method
        self.sampling_size = sampling_size

        self.prior_logpdf = prior_log_pdf

        self.cov_mat = None
        self.likelihood = None
        self.log_likelihood = None

        self.post_likelihood = None
        self.posterior = None
        self.posterior_output = None
        self.post_logpdf = None
        # Rows of the prior the posterior sampler selected - accepted by rejection
        # sampling, or drawn by weighted resampling. Both are stochastic, so the
        # selection cannot be reconstructed from the likelihood afterwards; callers
        # that need per-sample quantities of that set (e.g. the emulator standard
        # deviation there) have to read it from here. Weighted resampling draws with
        # replacement, so this may repeat a row.
        self.post_index = None
        # Kish effective sample size of the weighted resampling, 1 / sum(w^2): how
        # many independent samples the weights are worth. Far below the drawn size
        # means one prior sample carries the posterior and the density is thin,
        # however many rows came back. None for rejection sampling, whose samples
        # are distinct by construction.
        self.ess = None

        self.BME = None
        self.log_BME = None
        self.ELPD = None
        self.RE = None
        self.IE = None

        self.calculate_constants()

    def calculate_constants(self):
        """
        Calculates the covariance matrix based on the input variable "error", which is a vector of variances, one for
        each observation point.

        :return: None
        """
        # self.cov_mat = np.array([np.diag(self.error[:, var]) for var in range(self.observations.shape[0])])
        if type(self.error) is not np.ndarray:
            self.error = np.array([self.error])
        # Every likelihood path divides by these and takes their logarithm, so a
        # non-positive entry is fatal. It is reachable: a measured value of exactly
        # 0.0 with a 0.0 `_ERROR` column and no relative error terms gives variance
        # 0, which used to surface as an opaque LinAlgError from the matrix inverse.
        non_positive = np.flatnonzero(np.asarray(self.error, dtype=float) <= 0.0)
        if non_positive.size:
            raise ValueError(
                f"Observation variance must be positive, but entries {non_positive.tolist()} "
                f"are <= 0. This usually means a measured value of 0 with a 0 "
                f"'<target>_ERROR' column while measurement_error, gpe_error and "
                f"model_structural_error are all 0.")
        self.cov_mat = np.diag(self.error)
        if self.model_predictions.ndim == 1:
            self.model_predictions = np.reshape(self.model_predictions, (-1, 1))

    def calculate_likelihood(self):
        """
        Function calculates likelihood between measured data and the model output using the stats module equations.

        Notes:
        * Generates likelihood array with size [MCx1].
        * Likelihood function is multivariate normal distribution, considering independent and Gaussian-distributed
        errors.
        """

        self.likelihood = stats.multivariate_normal.pdf(self.model_predictions, cov=self.cov_mat,
                                                        mean=self.observations[0, :])


    def calculate_likelihood_manual(self):
        """
        Function calculates likelihood between observations and the model output manually, using numpy calculations.

        Notes:
        * Generates likelihood array with size [MCxN], where N is the number of measurement data sets.
        * Likelihood function is multivariate normal distribution, considering independent and Gaussian-distributed
        errors.
        * Method is faster than using stats module ('calculate_likelihood' function).
        """
        # Calculate constants:
        invR = np.linalg.inv(self.cov_mat)
        # The normalising constant is deliberately not formed here: this likelihood is
        # referenced against the observation covariance, so the constant is 1 by
        # construction (see calculate_likelihood_with_error_diagonal). Computing it
        # anyway used to crash with ZeroDivisionError, because np.linalg.det of a few
        # hundred small variances underflows to exactly 0.0, and the value was then
        # discarded unused.

        # vectorize means:
        means_vect = self.observations[:, np.newaxis]  # ############

        # Calculate differences and convert to 4D array (and its transpose):
        diff = means_vect - self.model_predictions  # Shape: # means
        diff_4d = diff[:, :, np.newaxis]
        transpose_diff_4d = diff_4d.transpose(0, 1, 3, 2)

        # Calculate values inside the exponent
        inside_1 = np.einsum("abcd, dd->abcd", diff_4d, invR)
        inside_2 = np.einsum("abcd, abdc->abc", inside_1, transpose_diff_4d)
        total_inside_exponent = inside_2.transpose(2, 1, 0)
        total_inside_exponent = np.reshape(total_inside_exponent,
                                           (total_inside_exponent.shape[1], total_inside_exponent.shape[2]))

        with np.errstate(under="ignore"):
            likelihood = np.exp(-0.5 * total_inside_exponent)
        log_likelihood = -0.5 * total_inside_exponent

        # Convert likelihoods to vector:
        if log_likelihood.shape[1] == 1:
            likelihood = likelihood[:, 0]
            log_likelihood = log_likelihood[:, 0]
        self.log_likelihood = log_likelihood
        self.likelihood = likelihood


    def _has_diagonal_augmented_covariance(self):
        """True when the augmented covariance is diagonal, i.e. the fast path applies.

        ``cov_mat`` is built with ``np.diag`` in :meth:`calculate_constants`, and
        ``model_error`` holds one standard deviation per output, so the augmented
        covariance is diagonal for every call the drivers make. It is checked anyway
        in case a caller supplied a full covariance matrix.
        """
        if self.model_error is None:
            return False
        model_error = np.asarray(self.model_error)
        if model_error.shape != np.shape(self.model_predictions):
            return False
        return not np.any(self.cov_mat - np.diag(np.diagonal(self.cov_mat)))

    def calculate_likelihood_with_error_diagonal(self):
        """Augmented-covariance likelihood for a diagonal observation covariance.

        Mathematically identical to :meth:`calculate_likelihood_with_error` for the
        (always satisfied) case of a diagonal ``cov_mat`` and one surrogate standard
        deviation per model output, but O(MC x n_obs) in both time and memory instead
        of O(MC x n_obs^2) memory and O(MC x n_obs^3) time.

        The dense version materialises four ``[MC, n_obs, n_obs]`` arrays and inverts
        one matrix per Monte Carlo sample. At the shipped ``prior_samples = 25000``
        and a calibration with 37 points and 3 quantities that is several gigabytes
        per array, so the dense path is not usable on a realistic case.

        Notes
        -----
        ``error`` holds variances while ``model_error`` holds standard deviations,
        matching :meth:`calculate_likelihood_with_error`.
        """
        reference = np.diagonal(self.cov_mat)[np.newaxis, :]
        variances = reference + np.asarray(self.model_error, dtype=float) ** 2
        difference = self.observations[0, :][np.newaxis, :] - self.model_predictions

        # Normalised against the observation covariance rather than against 1, see
        # the note above: the 2*pi cancels, the sample-dependent log(v/e) is kept.
        self.log_likelihood = -0.5 * np.sum(
            difference ** 2 / variances + np.log(variances / reference), axis=1)
        with np.errstate(under="ignore"):
            self.likelihood = np.exp(self.log_likelihood)

    def calculate_likelihood_with_error(self):
        """
        Function calculates likelihood between observations and the model output manually, using numpy calculations. It
        considers model error, with an error associated to each model prediction.

        Notes
        -----
        * Generates likelihood array with size [MCxN], where N is the number of
          measurement data sets.
        * Likelihood function is multivariate normal distribution, considering
          independent and Gaussian-distributed errors.
        * Method is faster than using stats module ('calculate_likelihood' function).
        * Unlike ``calculate_likelihood_manual``, this keeps the normalising constant,
          which is required because the augmented covariance differs per sample. BME
          values are therefore not comparable between runs with and without a model
          error; RE is, since the constant cancels.
        * Materialises ``[MC, n_obs, n_obs]`` arrays. Prefer
          :meth:`calculate_likelihood_with_error_diagonal` whenever it applies.
        """
        # Calculate augmented covariance:
        mc_size = self.model_predictions.shape[0]
        cov_3d = np.tile(self.cov_mat[np.newaxis, :, :], (mc_size, 1, 1))   # make 3D (1 cov per MC run)
        std_3d = np.array([np.diag(row) for row in self.model_error])     # make 3D matrix for std
        self.augmented_cov = cov_3d + std_3d**2                           # combine covariances

        invR = np.linalg.inv(self.augmented_cov)
        # slogdet, not det: the determinant of a 150x150 diagonal of 0.0025 underflows
        # to exactly 0.0, which made log(det) = -inf and the log-likelihood +inf.
        _, log_det = np.linalg.slogdet(self.augmented_cov)
        _, log_det_reference = np.linalg.slogdet(self.cov_mat)
        # Normalised against the observation covariance (see the diagonal fast path),
        # so the 2*pi cancels and only the sample-dependent part of the determinant
        # term survives.
        log_constant = (log_det.reshape(-1, 1) - log_det_reference)
        const_mvn = np.exp(-0.5 * log_constant)

        # vectorize means:
        means_vect = self.observations[:, np.newaxis]  # ############

        # Calculate differences and convert to 4D array (and its transpose):
        diff = means_vect - self.model_predictions  # Shape: # means
        diff_4d = diff[:, :, np.newaxis]
        transpose_diff_4d = diff_4d.transpose(0, 1, 3, 2)

        # Calculate values inside the exponent
        inside_1 = np.einsum("abcd, bdd->abcd", diff_4d, invR)
        inside_2 = np.einsum("abcd, abdc->abc", inside_1, transpose_diff_4d)
        total_inside_exponent = inside_2.transpose(2, 1, 0)
        total_inside_exponent = np.reshape(total_inside_exponent,
                                           (total_inside_exponent.shape[1], total_inside_exponent.shape[2]))

        with np.errstate(under="ignore"):
            likelihood = const_mvn * np.exp(-0.5 * total_inside_exponent)
        log_likelihood = -0.5*(log_constant + total_inside_exponent)

        # Convert likelihoods to vector:
        if log_likelihood.shape[1] == 1:
            log_likelihood = log_likelihood[:, 0]
            likelihood = likelihood[:, 0]
        self.log_likelihood = log_likelihood
        self.likelihood = likelihood

    def weighted_resampling(self):
        """Draw the posterior by sampling-importance resampling of the prior.

        Rejection sampling keeps a prior sample with probability
        ``likelihood / max(likelihood)``, so the posterior it returns has roughly
        ``MC_size * mean(L) / max(L)`` samples. That ratio is small exactly when the
        calibration went well - a peaked likelihood - so a well-constrained problem
        can end up with a posterior too small to estimate a density from. Raising
        ``MC_size`` compensates at the cost of one surrogate evaluation and one
        likelihood per prior sample. (Up to release 1.10.1 the emulators built a
        covariance between all prior samples, which grew with the square of their
        number; they predict in pieces now.)

        This instead uses every likelihood already computed. The normalised weights
        ``w_i = L_i / sum(L)`` define the posterior over the prior samples exactly,
        so drawing indices with replacement in proportion to ``w`` targets the same
        distribution and returns as many samples as asked for, at no extra model cost.

        The samples are no longer distinct, so the *number* of rows overstates how
        much independent information is present. :attr:`ess` (Kish, ``1 / sum(w^2)``)
        reports what they are actually worth and is logged, so a posterior carried by
        a handful of prior samples stays visible rather than hiding behind a
        full-looking array.

        Notes
        -----
        * Sets the same attributes as :meth:`rejection_sampling`, so the two are
          interchangeable downstream.
        * Weights are computed in log space; non-finite log-likelihoods are dropped
          before normalising, and indices are mapped back to rows of the *original*
          prior.
        * If no weight is positive (or every likelihood is non-finite) there is no
          posterior to draw and the attributes are left as ``None``.
        """
        n_prior = self.model_predictions.shape[0]
        size = int(self.sampling_size) if self.sampling_size else n_prior

        if self.log_likelihood is not None and self.use_log:
            log_like = np.ravel(self.log_likelihood)
            finite = np.isfinite(log_like)
            if not finite.any():
                logger_warn.warning("weighted resampling: every log-likelihood is "
                               "non-finite; no posterior drawn.")
                return
            # subtract the max before exponentiating: the raw values underflow to
            # exactly 0 for a few hundred observations
            source = np.flatnonzero(finite)
            shifted = log_like[finite] - np.max(log_like[finite])
            weights = np.exp(shifted)
        else:
            like = np.ravel(self.likelihood)
            finite = np.isfinite(like) & (like >= 0)
            if not finite.any():
                logger_warn.warning("weighted resampling: no finite likelihood; "
                               "no posterior drawn.")
                return
            source = np.flatnonzero(finite)
            weights = like[finite]

        total = float(np.sum(weights))
        if not np.isfinite(total) or total <= 0:
            logger_warn.warning("weighted resampling: likelihood weights sum to %r; "
                           "no posterior drawn.", total)
            return
        weights = weights / total

        self.ess = float(1.0 / np.sum(weights ** 2))
        if self.ess < 0.05 * size:
            logger_warn.warning(
                "weighted resampling: effective sample size %.1f from %d prior "
                "samples - the posterior rests on very few of them, so treat the "
                "density as indicative. Widen the priors or add prior samples.",
                self.ess, len(source))
        else:
            logger.info("weighted resampling: %d posterior samples, effective "
                        "sample size %.1f", size, self.ess)

        # map the drawn positions back onto rows of the original prior
        # From the global generator, which draw_prior_sample seeds, so a seeded calibration repeats.
        drawn = np.random.default_rng(np.random.randint(0, 2 ** 31)).choice(source.size, size=size, replace=True,
                                               p=weights)
        post_index = source[drawn]

        self.post_index = post_index
        self.posterior_output = np.take(self.model_predictions, post_index, axis=0)
        if self.prior is not None:
            self.posterior = np.take(self.prior, post_index, axis=0)
        if self.log_likelihood is not None and self.use_log:
            self.post_loglikelihood = np.take(np.ravel(self.log_likelihood),
                                              post_index, axis=0)
        else:
            self.post_likelihood = np.take(np.ravel(self.likelihood), post_index,
                                           axis=0)
            self.post_loglikelihood = np.log(self.post_likelihood)
        if self.prior_logpdf is not None:
            self.post_logpdf = self.prior_logpdf[post_index]

    def rejection_sampling(self):
        """Run rejection sampling.

        Generates ``MC`` uniformly distributed random numbers (RN). If the
        normalised likelihood ``likelihood / max(likelihood)`` is smaller than
        the corresponding RN, the prior sample is rejected; the remaining
        samples form the posterior.

        Notes
        -----
        * Generates the posterior likelihood, posterior values and posterior
          density arrays.
        * If ``max(likelihood) == 0`` there is no posterior distribution, or the
          posterior equals the prior.
        """
        # Generate MC number of random values between 1 and 0 (uniform dist)
        rn = stats.uniform.rvs(size=self.model_predictions.shape[0])  # random numbers

        if self.log_likelihood is not None and self.use_log:
            log_rn = np.log(rn)
            max_likelihood = np.max(self.log_likelihood)
            # post_index = np.array(np.where(np.exp(self.log_likelihoodlikelihood - max_likelihood) > rn)[0])  # using
            post_index = np.array(np.where(self.log_likelihood - max_likelihood > log_rn)[0])

            # 2. Get posterior distributions:
            self.post_loglikelihood = np.take(self.log_likelihood, post_index, axis=0)
        else:
            max_likelihood = np.max(self.likelihood)  # Max likelihood
            post_index = np.array(np.where(self.likelihood / max_likelihood > rn)[0])
            self.post_likelihood = np.take(self.likelihood, post_index, axis=0)
            self.post_loglikelihood = np.log(self.post_likelihood)

        # Get posterior samples
        self.post_index = post_index
        self.posterior_output = np.take(self.model_predictions, post_index, axis=0)
        if self.prior is not None:
            self.posterior = np.take(self.prior, post_index, axis=0)
        # 4. Get posterior log-pdf values:
        if self.prior_logpdf is not None:
            self.post_logpdf = self.prior_logpdf[post_index]

    def calculate_prior_likelihood(self):
        """Likelihood of every model prediction, in the form this object was set up for.

        Without a model error the likelihood uses the observation variances alone. With one, e.g. the standard deviation of the emulator, it is added to them per prediction. This is the likelihood of the calibration; anything that has to agree with the calibration, such as the refinement of the joint optimum, calls this method instead of choosing a form itself.
        """
        if self.model_error is None:
            self.calculate_likelihood_manual()
        elif self._has_diagonal_augmented_covariance():
            self.calculate_likelihood_with_error_diagonal()
        else:
            self.calculate_likelihood_with_error()

    def estimate_bme(self):
        """
        Function calculates likelihood and BME (prior based) and then, based on the given posterior sampling criteria,
        obtains a posterior likelihood, ELPD and RE.

        :return:

        Note:
            If BME = 0, then it means that the model was not able to reproduce the observed data, and so we assume
            BME = ELPD, and thus RE is also 0, since nothing mas learned.
        """
        # 1. Prior Likelihood
        self.calculate_prior_likelihood()

        # Posterior sampling:
        if 'bayesian_weighting' in self.post_sampling_method.lower():  # Bayesian weighting
            # 3./4. Posterior estimation and scores, in log space. The linear form
            # (mean of the likelihood, weights from the likelihood) silently
            # underflows to zero for a few hundred outputs.
            log_likelihood = np.ravel(self.log_likelihood)
            finite = np.isfinite(log_likelihood)
            self.log_BME = float(logsumexp(log_likelihood[finite])
                                 - np.log(log_likelihood.size))
            weights = np.exp(log_likelihood[finite] - logsumexp(log_likelihood[finite]))
            self.ELPD = float(np.sum(weights * log_likelihood[finite]))
            # 3. Posterior estimation/sampling. Without this the branch computed
            # scores and threw the weights away, leaving `posterior` at None - so
            # every consumer downstream (posterior analysis, plots, the calibrated-
            # parameter derivation) got nothing back from this method.
            self.weighted_resampling()

        elif 'rejection_sampling' in self.post_sampling_method.lower():  # rejection sampling
            # 3. Posterior estimation/sampling
            self.rejection_sampling()

            # 2. prior-based BME, computed in log space. mean(exp(.)) underflows
            # to exactly 0 for a few hundred outputs and overflows to inf when a
            # model error is included, and both used to poison RE.
            if self.log_likelihood is not None and self.use_log:  # estimate using log-likelihoods
                log_likelihood = np.ravel(self.log_likelihood)
                self.log_BME = float(logsumexp(log_likelihood) - np.log(log_likelihood.size))
                self.ELPD = float(np.mean(self.post_loglikelihood))

            else:
                mean_likelihood = float(np.mean(self.likelihood))
                self.log_BME = np.log(mean_likelihood) if mean_likelihood > 0 else -np.inf
                self.ELPD = float(np.mean(np.log(self.post_likelihood)))

        # BME is retained for backward compatibility (it is written to
        # BAL_dictionary.pkl and to bayesian_scores.csv), but it is the lossy view:
        # it may be 0.0 or inf at realistic problem sizes. log_BME is always exact,
        # and is what the scores below are derived from.
        with np.errstate(over="ignore"):
            self.BME = float(np.exp(self.log_BME)) if self.log_BME is not None else None

        if self.log_BME is None or not np.isfinite(self.log_BME):
            self.RE = math.nan
            self.IE = math.nan
        else:
            self.RE = self.ELPD - self.log_BME
            if self.prior_logpdf is not None:
                self.IE = self.log_BME - np.mean(self.post_logpdf) - self.ELPD
            else:
                self.IE = None


def check_random_seed(seed):
    """``sampling['random_seed']`` as an integer, refused before any simulation runs.

    NumPy refuses a seed outside ``[0, 2**32)`` only when the prior sample is drawn, which is after the initial design has been simulated, and a float such as ``1.5`` was cut to ``1`` without a word. The drivers call this through :func:`seed_calibration` before the initial design is set up.

    Parameters
    ----------
    seed : int or None
        ``sampling['random_seed']``.

    Returns
    -------
    int or None
        The seed as a Python integer, or ``None`` if none is given.

    Raises
    ------
    ValueError
        If the seed is not an integer in ``[0, 2**32)``.
    """
    if seed is None:
        return None
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"sampling['random_seed'] is {seed!r}; it has to be None or an integer in [0, 2**32).")
    seed = int(seed)
    if not 0 <= seed < SEED_LIMIT:
        raise ValueError(f"sampling['random_seed'] is {seed}; it has to be None or an integer in [0, 2**32).")
    return seed


def stored_random_seed(dictionary_path):
    """The random seed stored in the ``BAL_dictionary.pkl`` of an earlier calibration.

    Parameters
    ----------
    dictionary_path : str or path-like
        Path to ``BAL_dictionary.pkl``.

    Returns
    -------
    int or None
        The seed, or ``None`` if the file does not exist, cannot be read, or was written by a release that stored no seed (up to 1.15).
    """
    try:
        with open(dictionary_path, "rb") as handle:
            stored = pickle.load(handle)
        return check_random_seed(stored.get("random_seed"))
    except Exception:
        # Only a convenience for restarts: whatever is wrong with the file, a new seed is drawn and logged instead.
        return None


def seed_calibration(seed=None, restart_dictionary=None):
    """Seed NumPy's global generator for a calibration, before its first random draw.

    The drivers call this before the initial design is set up, so that everything a calibration draws from the global generator repeats with the seed: a ``random`` or ``latin_hypercube`` initial design, the prior sample on which the adaptive gate judges the initial design, and the prior sample of the calibration with the draws that follow it (rejection sampling, Bayesian weighting, the utility of the candidates). :func:`draw_prior_sample` seeds again with the same value, so the prior sample does not depend on how many draws the initial design took, which differs between a first run and a restart.

    Parameters
    ----------
    seed : int or None
        ``sampling['random_seed']``, checked with :func:`check_random_seed`.
    restart_dictionary : str or path-like, optional
        The ``BAL_dictionary.pkl`` of the calibration that a restart (``only_bal_mode``) continues. Without a configured seed, the seed stored there is used again, so that the restart works on the prior sample of that calibration.

    Returns
    -------
    int
        The seed, for ``run_bal_model``.

    Raises
    ------
    ValueError
        If ``seed`` is not ``None`` or an integer in ``[0, 2**32)``.
    """
    seed = check_random_seed(seed)
    if seed is None and restart_dictionary is not None:
        seed = stored_random_seed(restart_dictionary)
        if seed is not None:
            logger.info(f"Random seed {seed}, stored by the calibration this restart continues ({restart_dictionary}), "
                        f"so the restart works on the same prior sample. Set sampling['random_seed'] to draw another one.")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % SEED_LIMIT)
        logger.info(f"Random seed {seed}, drawn because sampling['random_seed'] is None. "
                    f"Set sampling['random_seed'] = {seed} to repeat this calibration.")
    np.random.seed(seed)
    return seed


def draw_prior_sample(experiment_design, n_samples, seed=None):
    """The prior sample of a calibration and the seed it was drawn with.

    The prior sample is ``n_samples`` random parameter sets from the prior ranges (``bayesvalidrox`` draws them with chaospy's ``random`` rule, from NumPy's global generator). It is not the initial design: the surrogate is evaluated on it, the posterior is the part of it that rejection sampling (or Bayesian weighting) keeps, and every active-learning run is one of its points. Without a seed, a repeated calibration draws another sample, and its posterior, credible intervals and next runs differ by the sampling noise.

    The global generator is seeded here on purpose, so that what draws from it afterwards repeats as well: rejection sampling, Bayesian weighting and the random choice between two utility functions. The utility of the candidates, which worker processes compute when ``sampling['bal_n_jobs']`` is not 1, is drawn with one seed per group of candidates taken from this generator (:meth:`SequentialDesign.run_sequential_design`), so the active-learning runs repeat for any ``bal_n_jobs``. A program that calls this function and relies on its own state of the global generator has to save it with ``np.random.get_state()`` before the call.

    Parameters
    ----------
    experiment_design : object
        ``bayesvalidrox`` ``ExpDesigns`` instance.
    n_samples : int
        Size of the prior sample, ``sampling['prior_samples']``.
    seed : int or None
        Seed from :func:`seed_calibration`. ``None`` draws a new seed, which is returned and logged, so the calibration can be repeated.

    Returns
    -------
    tuple
        ``(samples [n_samples, ndim], seed)``.

    Raises
    ------
    ValueError
        If ``seed`` is not ``None`` or an integer in ``[0, 2**32)``.
    """
    seed = check_random_seed(seed)
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % SEED_LIMIT)
    np.random.seed(seed)
    samples = experiment_design.generate_samples(n_samples)
    logger.info(
        f"Prior sample: {int(n_samples)} random parameter sets from the prior ranges, random seed {seed} "
        f"(sampling['random_seed']). The posterior is the part of this sample that the inference accepts, "
        f"and every active-learning run is one of its points; the full-model runs of the initial design "
        f"come from the {getattr(experiment_design, 'sampling_method', 'configured')} design instead.")
    return samples, seed


@contextlib.contextmanager
def _seeded_global_generator(seed):
    """Seed NumPy's global generator for the block, and give the caller its own state back afterwards.

    Used for the utility of a group of candidates. In a worker process the restored state is never used; in the main process (``bal_n_jobs = 1``) restoring it keeps the draws after the sequential design the same as with workers, so that ``bal_n_jobs`` does not change the calibration.
    """
    if seed is None:
        yield
        return
    state = np.random.get_state()
    np.random.seed(int(seed))
    try:
        yield
    finally:
        np.random.set_state(state)


def new_point_message(sequential_design, new_tp, util_fun):
    """Where the next full-model run of the sequential design comes from, in one log line.

    Parameters
    ----------
    sequential_design : SequentialDesign
        The sequential design after :meth:`SequentialDesign.run_sequential_design`; its ``candidates`` and ``do_tradeoff`` are read.
    new_tp : array-like
        The selected parameter set(s), ``[n_new_samples, ndim]``.
    util_fun : str
        The utility that selected it, as returned by ``run_sequential_design``: a utility name such as ``'dkl'``, ``'global_mc'`` for the space-filling fallback, or ``''`` for the next point of the Sobol sequence.

    Returns
    -------
    str
        The log line, naming the candidate pool and the criterion.
    """
    point = np.array2string(np.asarray(new_tp), precision=6, separator=", ")
    candidates = getattr(sequential_design, "candidates", None)
    n_candidates = 0 if candidates is None else int(np.asarray(candidates).shape[0])
    if util_fun == "":
        return f"Next full-model run: {point}, the next point of the Sobol sequence over the prior ranges."
    if util_fun == "global_mc":
        return (f"Next full-model run: {point}, the one of {n_candidates} candidate parameter sets of the prior "
                f"sample that lies farthest from the runs already made.")
    mode = ("half utility, half distance from the runs already made"
            if getattr(sequential_design, "do_tradeoff", False) else "utility only")
    return (f"Next full-model run: {point}, the best of {n_candidates} candidate parameter sets of the prior "
            f"sample by the utility '{util_fun}' ({mode}). Candidates are taken from the prior sample, not from "
            f"the posterior.")


class SequentialDesign:
    """
    Class runs the optimal design of experiments (sequential design) to select the new training points, to add to the
    existing training points for surrogate model training.

    TO DO: DOUBLE-CHECK WITH DOEPY CLASSES AND FUNCTIONS

    Args:
        exp_design: ExpDesign object
            Used to sample from the prior distribution, and extract exploit and explore methods.
        sm_object: object
            surrogate model class object, either SklTraining, GPyTraining,  must have a 'self.predict_(input_params)'
            function to evaluate surrogate.
        n_cand_groups: int
            in how many lists to split the candidate set, to do MultiProcessing.
        multiprocessing: bool
            True to use multiprocessing (parallelize) tasks. False to set n_cand_groups=1

        obs : array [n_obs, ]     (ToDo: dict, with a key for each output type )
            array with observation values
        errors: array  [n_obs, ]  (ToDo: dict, with a key for each output type)
            array with measurement error for each observation. Default is None

        do_tradeoff : bool
            True to consider the total score a combination of exploration and exploitation score. False to just use
            either, depending on the exploitation method.

        secondary_sm: object
            surrogate model class object, either SklTraining, GPyTraining,  must have a 'self.predict_(input_params)'
            function to evaluate surrogate. It corresponds to the secondary, or error model, which is added to the
            sm_object main surrogate.
        gaussian_assumption: bool
            True to assume a Gaussian prior and likelihood, so analytical equations for BAl are used. False to
            follow the traditional sampling approach.

    Attributes:

    """
    def __init__(self, exp_design, sm_object, obs, n_cand_groups=4, secondary_sm=None,
                 parallel=True, n_jobs=-1, backend='loky',
                 errors=None,
                 do_tradeoff=False,
                 gaussian_assumption=False,
                 mc_samples =  1000 ,
                 mc_exploration=10000,
                 multitask=False
                 ):

        self.ExpDesign = exp_design
        self.SM = sm_object
        self.EM = secondary_sm

        self.observations = obs
        self.m_error = errors

        self.n_cand_groups = n_cand_groups
        self.parallel = parallel
        self.n_jobs = n_jobs
        self.backend= backend

        self.do_tradeoff = do_tradeoff
        self.gaussian_assumption = gaussian_assumption

        self.candidates = None
        self.exploit_score = None        # exploitation score (non-normalized values)
        self.exploit_score_norm = None   # normalized exploitation score
        self.explore_score = None        # Normalized exploration score
        self.total_score = None          # Total score, either weighted sum of both norm score
        self.selected_criteria = None    # value(s) of selected TP(s) utility function

        self.mc_samples =  mc_samples# Number of parameter sets to sample and explore
        self.mc_exploration = mc_exploration   # number of output sets to sample during posterior exploration
        self.multitask = multitask

        self.check_inputs()

    def check_inputs(self):
        if self.observations.ndim != 1 and self.gaussian_assumption:
            self.observations = self.observations.reshape(-1)
            print(f'The observations input was changed to a 1D vector with size {self.observations.shape}')
        if self.m_error.ndim != 1 and self.gaussian_assumption:
            self.m_error = self.m_error.reshape(-1)
            print(f'The error input was changed to a 1D vector with size {self.m_error.shape}')

    def run_sequential_design(self, prior_samples=None):

        exp_design = self.ExpDesign
        explore_method = exp_design.explore_method
        exploit_method = exp_design.exploit_method
        util_fun = exp_design.util_func

        # Sample the candidate parameter sets, to evaluate in the surrogate model and use for sequential design -->
        # to select the new training point
        if prior_samples is not None:
            candidate_idx = self.select_indexes(prior_samples=prior_samples,
                                                collocation_points=self.SM.training_points)
            all_candidates = prior_samples[candidate_idx, :]
            # One score per candidate that is evaluated: the prior sample can hold fewer unused parameter sets than mc_samples. The space-filling score costs a distance evaluation per candidate and is computed only where it is used.
            if self.do_tradeoff:
                score_exploration = self.space_filling_scores(all_candidates, prior_samples)
            else:
                score_exploration = np.zeros(all_candidates.shape[0])
        else:
            explore = Exploration(n_candidate=self.mc_samples,
                                  old_tp=self.SM.training_points,
                                  exp_design=exp_design,
                                  mc_criterion='mc-intersite-proj'  # mc-intersite-proj-th, mc-intersite-proj
                                  )

            all_candidates, score_exploration = explore.get_exploration_samples()

        self.explore_score = score_exploration
        self.candidates = all_candidates

        # Implement the sequential design method
        if 'bal' in exp_design.exploit_method.lower():  # for BAL and AL methods
            # Split the candidates in groups for multiprocessing

            if 'dkl' in util_fun.lower() and 'post_bme' in util_fun.lower():
                # randomly select whether we use bme or dkl, with a 50-50 chance each
                rand_n = stats.uniform.rvs(size=1)  # random numbers
                if rand_n < 0.5:
                    util_fun = 'post_bme'
                else:
                    util_fun = 'dkl'

            elif 'dkl' in util_fun.lower() and 'bme' in util_fun.lower():
                # randomly select whether we use bme or dkl, with a 50-50 chance each
                rand_n = stats.uniform.rvs(size=1)  # random numbers
                if rand_n < 0.5:
                    util_fun = 'bme'
                else:
                    util_fun = 'dkl'

            # for traditional approach, we can't get a posterior logBME
            if 'post_bme' in util_fun.lower() and not self.gaussian_assumption:
                util_fun = 'bme'

            if self.parallel and self.n_cand_groups > 1:
                split_cand = np.array_split(all_candidates, self.n_cand_groups, axis=0)
                # One seed per group of candidates, from the seeded global generator: worker processes have generators of their own, so the utility, which samples the emulator outputs, did not repeat with sampling['random_seed'] unless bal_n_jobs was 1.
                group_seeds = np.random.randint(0, SEED_LIMIT, size=self.n_cand_groups, dtype=np.int64)
                results = Parallel(n_jobs=self.n_jobs, backend=self.backend)(
                    delayed(self.run_al_functions)(exploit_method, split_cand[i], i,
                                                   self.m_error, util_fun, seed=int(group_seeds[i]))
                    for i in range(self.n_cand_groups))

                assert len(results) == self.n_cand_groups, f"Expected {self.n_cand_groups} results, got {len(results)}"
                score_exploit = np.concatenate([results[NofE][1] for NofE in range(self.n_cand_groups)])
                assert score_exploit.shape[0] == all_candidates.shape[0], \
                f"Score count {score_exploit.shape[0]} != candidate count {all_candidates.shape[0]}"
            else:
                results = self.run_al_functions(exploit_method=exploit_method, candidates=all_candidates,
                                                index=1, m_error=self.m_error, utility_func=util_fun)
                score_exploit = results[1]

            # Normalize the exploitation score over the candidates whose utility could be computed. A failed candidate carries -inf (NaN from the closed-form utility) and has to rank last without taking the others with it: divided by a sum that contains an infinite term, every other score became 0, and the sort below returned a candidate that no criterion had chosen.
            score_exploit = np.asarray(score_exploit, dtype=float)
            usable = np.isfinite(score_exploit)
            scale = float(np.sum(np.abs(score_exploit[usable])))
            score_exploit_norm = np.full(score_exploit.shape, np.nan)
            score_exploit_norm[usable] = score_exploit[usable] / scale if scale > 0 else 0.0
            self.exploit_score_norm = score_exploit_norm
            self.exploit_score = score_exploit

            if scale == 0:
                # The utility says nothing: it failed for every candidate, or it promises no information from any of them. The next run then goes where the training runs are farthest away, instead of to whichever candidate the sort returns first.
                if not np.any(usable):
                    logger_warn.warning(
                        f"BAL: the utility '{util_fun}' could not be computed for any of the {score_exploit.size} "
                        f"candidate parameter sets. The next training point is selected by its distance from the "
                        f"existing training runs instead. Check the emulator predictions and the observation errors.")
                if prior_samples is not None and not self.do_tradeoff:
                    score_exploration = self.space_filling_scores(all_candidates, prior_samples)
                    self.explore_score = score_exploration
                total_score = np.asarray(score_exploration, dtype=float)
                self.total_score = total_score
                util_fun = 'global_mc'
            elif self.do_tradeoff:
                # assigning 50-50 score to exploitation and exploration
                total_score = (0.5 * score_exploration) + (0.5 * score_exploit_norm)
                self.total_score = total_score
            else:
                total_score = score_exploit_norm
                self.total_score = score_exploit

            # Order in descending order
            temp = total_score.copy()  # copy
            temp[np.isnan(total_score)] = -np.inf  # make all nan entries -inf
            if 'ie' in util_fun.lower():                         # To maximize -IE
                temp = [val if val != 0 else -np.inf for val in temp]
            sorted_idx = np.argsort(temp)[::-1]  # order from largest to smallest

            # Select new TP(s)
            new_tp = all_candidates[sorted_idx[:exp_design.n_new_samples]]
            self.selected_criteria = self.total_score[sorted_idx[:exp_design.n_new_samples]]

        elif 'space_filling' in exp_design.exploit_method.lower():
            self.total_score = score_exploration
            temp = score_exploration.copy()                      # copy
            temp[np.isnan(score_exploration)] = -np.inf          # make all nan entries -inf
            sorted_idx = np.argsort(temp)[::-1]                  # order from largest to smallest

            # select the requested number of samples
            new_tp = all_candidates[sorted_idx[:exp_design.n_new_samples]]
            self.selected_criteria = self.total_score[sorted_idx[:exp_design.n_new_samples]]
            util_fun = 'global_mc'

        elif 'sobol' in exp_design.exploit_method.lower():
            new_tp_size = self.SM.training_points.shape[0] + exp_design.n_new_samples
            # Sample new TPs
            # The sequence of a Sobol initial design; the one of chaospy lacks its first point.
            from hydroBayesCal.surrogate.initial_design import sobol_samples
            new_tp = sobol_samples(exp_design, new_tp_size)
            self.selected_criteria = 0
            util_fun = ''

        return new_tp, util_fun

    def bayesian_active_learning(self, y_mean, y_std, observations, error, utility_function='dkl'):
        """
        Computes scores based on Bayesian active design criterion (utility_criteria).

        It is based on the following paper:
        Oladyshkin, Sergey, Farid Mohammadi, Ilja Kroeker, and Wolfgang Nowak.
        "Bayesian3 active learning for the gaussian process emulator using
        information theory." Entropy 22, no. 8 (2020): 890.

        Parameters
        ----------
        y_mean : array [n_samples, n_obs]   ToDo: Dictionary, with a key for each output type, each array [mc_size, n_obs]
            Array with surrogate model outputs (mean)
        y_std : array [n_samples, n_obs]   ToDo: Dictionary, with a key for each output type, each array [mc_size, n_obs]
            Array with output standard deviation
        observations : array [n_obs, ] ToDo: Dictionary, with a key for each output type, each array [1, n_obs]
            array with measured observations
        error : array [n_obs]   ToDO: dict A dictionary containing the measurement errors (sigma^2). One dictionary for each output type
            an array with the observation errors associated to each output
        utility_function : string, optional
            BAL design criterion. The default is 'DKL'.

        Returns
        -------
        float
            Score.

        """
          # number of surrogate model outputs
        if hasattr(y_std[0], '__len__') and np.array(y_std[0]).shape[0] > 1:
            n_multi_tasks = np.array(y_std[0]).shape[0]
            cov=block_diag(*y_std)  # block diagonal covariance matrix
        else:
            cov = np.diag(y_std ** 2)
        # else:
        try:
            rv = stats.multivariate_normal(mean=y_mean, cov=cov,allow_singular=True)  # stats object with y_mean, y_var
        except ValueError:
            # The sampler refuses a covariance with a negative eigenvalue. An emulator can hand one over where its posterior variance is at the level of its round-off, and this point of the calibration is reached only after full-complexity simulations have been run, so the round-off is clipped instead of ending the run. A matrix with non-finite entries is not repaired and raises here.
            cov, ratio = project_to_psd(cov, return_ratio=True)
            if ratio == 0.0:
                raise  # nothing to clip: the sampler refused the covariance for another reason, e.g. its size
            global _WARNED_INDEFINITE_COVARIANCE
            if not _WARNED_INDEFINITE_COVARIANCE:
                logger_warn.warning(
                    f"BAL: the emulator covariance of a candidate was not positive semidefinite (smallest eigenvalue "
                    f"{ratio:.1e} times the largest in magnitude). Its negative eigenvalues were clipped. An emulator "
                    f"hands over such a covariance where its variance is at the resolution of its arithmetic. "
                    f"This message is shown once per process.")
                _WARNED_INDEFINITE_COVARIANCE = True
            rv = stats.multivariate_normal(mean=y_mean, cov=cov, allow_singular=True)
        y_mc = rv.rvs(size=self.mc_exploration)                 # outputs drawn from the emulator's predictive distribution at this candidate
        logPriorLikelihoods = rv.logpdf(y_mc)                   # get prior probability

        # No model_error here, deliberately: y_mc is drawn *from* the GP predictive
        # distribution just above, so the emulator uncertainty is already carried by
        # the sampling. Passing model_error as well would count it twice.
        bi_bal = BayesianInference(model_predictions=y_mc, observations=observations, error=error,
                                   prior_log_pdf=logPriorLikelihoods,                    # Needed to estimate IE
                                   sampling_method='rejection_sampling')
        bi_bal.estimate_bme()

        if utility_function.lower() == 'dkl':    # '''ToDo: Make it prior/posterior based'''
            u_j_d = bi_bal.RE           # Max is better: leave as positive
        elif utility_function.lower() == 'bme':  # '''ToDo: Make it prior/posterior based'''
            # log_BME, not BME: the linear evidence underflows to 0.0 for every
            # candidate at a few hundred outputs, which collapses the ranking. log is
            # monotone, so the selection is unchanged wherever BME was representable.
            u_j_d = bi_bal.log_BME      # Max is better: leave as is
        elif utility_function.lower() == 'ie':
            u_j_d = bi_bal.IE * -1      # Min is better: multiply by -1 to maximize
        else:
            print('The selected utility function is not yet available. ')
            # '''ToDO: add BIC, DIC, KIC (from BayesValidRox) and posterior-based criteria.'''

        # Catch if U_j_d is nan or inf. A failed candidate must score worse than
        # every real one, so the replacement is -inf: log_BME is <= 0, and the old
        # 0.0 would have made a failure the best candidate.
        if u_j_d is None or np.isnan(u_j_d) or np.isinf(u_j_d):
            u_j_d = -np.inf

        return u_j_d

    def analytical_bal(self, y_mean, y_std, observations, error, utility_function='dkl'):
        """Function computes the analytical BAL criteria (IE or DKL), when the prior and likelihood are both Gaussian
        distributions. It first estimates the posterior distribution, and then estimates either the Dkl or IE.
        For ill-posed priors, we check if the prior and posterior MG distributions overlap in any dimension, if not,
        then the BAl criteria are not estimated.

        The post logBME equation was obtained from Oladyshkin and Nowak (2019) (doi: 10.3390/e21111081), eq.(28)

        Args:
            y_mean : array [n_samples, n_obs]  array with ith surrogate model outputs (mean)
            y_std : array [n_samples, n_obs]   array with output standard deviation
            observations : array [n_obs, ] array with measured observations
            error : array [n_obs]  array with the observation errors associated to each output
            utility_function : string, optional, BAL design criterion. The default is 'DKL'.

        Returns:
            float: analytical BAL criteria for the given input distribution
        """
        if observations.ndim == 2:
            observations = observations.reshape(-1)

        # An output without emulator uncertainty (e.g., a calibration point that is dry in every training run) has a prior that no observation can change. It adds nothing to the utility and its variance has no inverse, so it is left out of the closed form.
        uncertain = np.asarray(y_std, dtype=float) > 0.0
        if not uncertain.any():
            return 0.0
        if not uncertain.all():
            y_mean, y_std = np.asarray(y_mean)[uncertain], np.asarray(y_std)[uncertain]
            observations, error = observations[uncertain], np.asarray(error)[uncertain]

        n_obs = observations.shape[0]

        # Prior
        prior_cov = np.diag(y_std ** 2)

        # Likelihood: observation info
        error_cov = np.diag(error)

        # Estimate posterior analytically
        posterior_var_mv = np.linalg.inv(np.add(np.linalg.inv(error_cov), np.linalg.inv(prior_cov)))
        posterior_mean_mv = np.dot(posterior_var_mv,
                                   np.dot(np.linalg.inv(prior_cov), y_mean) + np.dot(np.linalg.inv(error_cov),
                                                                                     observations))
        # Check if MG overlap
        if self.gaussian_overlap(mu1=y_mean, cov1=prior_cov, mu2=posterior_mean_mv, cov2=posterior_var_mv):
            if utility_function == 'dkl':
                u_j_d = self.multivariate_gaussian_kl_divergence(mu_p=posterior_mean_mv, cov_p=posterior_var_mv,
                                                                 mu_q=y_mean, cov_q=prior_cov)
            elif utility_function == 'ie':
                u_j_d = 0.5 * np.log(((2 * math.pi * math.e) ** n_obs) * np.linalg.det(posterior_var_mv))
                u_j_d = -1 * u_j_d

            elif utility_function == 'post_bme':  # post log(BME)
                # Sample from posterior
                posterior_mv = stats.multivariate_normal(mean=posterior_mean_mv, cov=posterior_var_mv)
                posterior_samples_mv = posterior_mv.rvs(size=self.mc_exploration)

                IE = 0.5 * np.log(((2 * math.pi * math.e) ** n_obs) * np.linalg.det(posterior_var_mv))
                prior_log_pdf = self.posterior_log_likelihood(samples=posterior_samples_mv.reshape(-1, n_obs),
                                                              mean=y_mean.reshape(1, -1), cov_mat=prior_cov)
                post_log_likelihoods = self.posterior_log_likelihood(samples=posterior_samples_mv.reshape(-1, n_obs),
                                                                     mean=observations.reshape(1, -1),
                                                                     cov_mat=error_cov)
                u_j_d = np.mean(post_log_likelihoods) + np.mean(prior_log_pdf) + IE
        else:
            # If the 99% confidence intervals of the prior and posteior multivariate gaussian doesn't overlap in any
            # dimension, then I cannot calculate RE or IE, so I assign a nan value, so the parameter set is not
            # considered in the BAL
            u_j_d = np.nan  # Used nan instead of 0, so if log-based criteria are negative, 0 can be the best case
                            # or in minimization problems, 0 will always be chosen.

        # Catch if U_j_d is nan or inf, and replace by 0, since we are maximizing
        if np.isnan(u_j_d) or u_j_d == -np.inf or u_j_d == np.inf:
            u_j_d = np.nan  # Used nan instead of 0, so if log-based criteria are negative, 0 can be the best case
                            # or in minimization problems, 0 will always be chosen.

        return u_j_d

    def run_al_functions(self, exploit_method, candidates, index, m_error, utility_func, seed=None):
        """Run the utility (active-learning) function for the given method.

        Parameters
        ----------
        exploit_method : str
            Exploitation method. Currently supported: ``"bal"`` (Bayesian
            active learning).
        candidates : numpy.ndarray
            Array ``[mc_size, n_params]`` of candidate parameter sets to
            explore, each scored by the utility function.
        index : array-like
            Indices of the candidate samples within the prior pool.
        m_error : numpy.ndarray
            Array ``[n_obs]`` with the measurement error of each observation.
        utility_func : str
            Name of the utility function / active-learning criterion used to
            score each candidate set.
        seed : int, optional
            Seed of NumPy's global generator for the draws of the utility. The
            caller's state of the generator is restored afterwards. ``None``
            draws from the generator as it is.

        Returns
        -------
        numpy.ndarray
            Array ``[n_candidates]`` with the score assigned to each candidate,
            in descending order.
        """

        # The same test as in run_sequential_design, which sends every method that contains 'bal' here. An exact comparison with 'bal' let a name such as 'BAL_global' through to the return statement without any score.
        if 'bal' not in exploit_method.lower():
            raise ValueError(
                f"Unknown exploitation method '{exploit_method}'. The utility of candidate parameter sets can be "
                f"evaluated for Bayesian active learning ('bal') only.")

        n_candidate = candidates.shape[0]   # number of candidates
        U_J_d = np.zeros(n_candidate)       # array to save scores for each candidate

        # The utility either samples the emulator outputs (bayesian_active_learning) or uses the closed form of the Gaussian case (analytical_bal). Only the sampling utility can use the covariance between the calibration targets; the closed form takes one standard deviation per output. The covariance is therefore requested exactly where it is consumed.
        sampling_utility = utility_func.lower() == "bme" or not self.gaussian_assumption
        use_task_covariance = self.multitask and sampling_utility

        # Evaluate candidates in surrogate model
        if use_task_covariance:
            output = self.SM.predict_(input_sets=candidates, multitask_cov=True)
            multi_cov = output['multitask_cov']
        else:
            output = self.SM.predict_(input_sets=candidates)
        y_cand = output['output']
        std_cand = output['std']

        if self.EM is not None:
            error_out = self.EM.predict_(input_sets=candidates)

            y_cand = y_cand + error_out['output']
            # The emulator of the model and the emulator of its error are independent, so their variances add, not their standard deviations.
            error_variance = np.asarray(error_out['std'], dtype=float) ** 2
            std_cand = np.sqrt(np.asarray(std_cand, dtype=float) ** 2 + error_variance)
            if use_task_covariance:
                multi_cov = self._add_variance_to_task_blocks(multi_cov, error_variance)

        with _seeded_global_generator(seed):
            for idx, cand in tqdm(enumerate(candidates), ascii=True, desc='Exploring posterior in BAL Design'):
                '''ToDo: When SM output has dictionaries for each output type'''
                # y_mean = {key: items[idx] for key, items in y_cand.items()}
                # y_std = {key: items[idx] for key, items in std_cand.items()}
                y_mean = y_cand[idx, :]
                if use_task_covariance:
                    y_std = multi_cov[idx]
                else:
                    y_std = std_cand[idx, :]

                if sampling_utility:
                    U_J_d[idx] = self.bayesian_active_learning(y_mean=y_mean, y_std=y_std,
                                                               observations=self.observations, error=m_error,
                                                               utility_function=utility_func)
                else:
                    U_J_d[idx] = self.analytical_bal(y_mean=y_mean, y_std=y_std,
                                                     observations=self.observations, error=m_error,
                                                     utility_function=utility_func)

        return index, U_J_d

    @staticmethod
    def _add_variance_to_task_blocks(task_blocks, variance):
        """Add a variance per output to the diagonal of the covariance blocks between the calibration targets.

        Parameters
        ----------
        task_blocks : list
            For every candidate, the list of ``[n_quantities, n_quantities]`` blocks, one per calibration point, as ``predict_(multitask_cov=True)`` returns them.
        variance : numpy.ndarray
            Shape ``[n_candidates, n_obs]``, in the column order of ``model_evaluations`` (quantities interleaved per calibration point).

        Returns
        -------
        list
            New blocks in the same nesting; the input is not modified.
        """
        augmented = []
        for blocks, row in zip(task_blocks, np.atleast_2d(variance)):
            start, new_blocks = 0, []
            for block in blocks:
                block = np.array(block, dtype=float)
                size = block.shape[0]
                new_blocks.append(block + np.diag(row[start:start + size]))
                start += size
            augmented.append(new_blocks)
        return augmented

    def space_filling_scores(self, candidates, reference_sample=None):
        """Exploration score of candidate parameter sets: how far each one lies from the training runs.

        The score is the intersite-projected distance of Crombecq et al. (2011) as implemented in :class:`~hydroBayesCal.surrogate.exploration.Exploration`, normalized to a sum of one like the exploitation score it is combined with. The distances are taken in the unit hypercube spanned by ``reference_sample``, so that calibration parameters with different units and ranges count alike.

        Parameters
        ----------
        candidates : numpy.ndarray
            Shape ``[n_candidates, n_params]``.
        reference_sample : numpy.ndarray, optional
            Sample that spans the parameter ranges, usually the prior sample. Default: the candidates themselves.

        Returns
        -------
        numpy.ndarray
            Shape ``[n_candidates]``; higher means farther from every training run.
        """
        candidates = np.atleast_2d(np.asarray(candidates, dtype=float))
        training_points = np.atleast_2d(np.asarray(self.SM.training_points, dtype=float))
        reference = candidates if reference_sample is None else np.atleast_2d(np.asarray(reference_sample, dtype=float))
        lower = reference.min(axis=0)
        span = np.ptp(reference, axis=0)
        span = np.where(span > 0, span, 1.0)

        explore = Exploration(n_candidate=candidates.shape[0], old_tp=(training_points - lower) / span,
                              exp_design=self.ExpDesign, mc_criterion='mc-intersite-proj')
        _, scores = explore.get_mc_samples(all_candidates=(candidates - lower) / span)
        scores = np.asarray(scores, dtype=float)
        return scores if np.all(np.isfinite(scores)) else np.zeros(candidates.shape[0])

    @staticmethod
    def gaussian_overlap(mu1, cov1, mu2, cov2):
        """Function to determine if 2 multivariate Gaussian distributions overlap in any dimension.
        If they overlap in any dimension, then the analytical posterior-based criteria can be estimated. As overlap
        criteria we arbitrarily selected that, if the 2 distributions overlap anywhere within the 99% confidence
        intervals, then they do overlap.

        Args:
            mu1 (np.array [n_dim, ]): array with mean values for distribution 1 (prior)
            cov1 (np.array [n_dim, n_dim]): diagonal matrix with the variances for distribution 1 (prior)
            mu2 (np.array [n_dim, ]): array with mean values for distribution 2 (posterior)
            cov2 (np.array [n_dim, n_dim]): diagonal matrix with the variances for distribution 2 (posterior)

        Returns:
            bool: True if they overlap, False if they don't.
        """

        # Calculate the standard deviations for each distribution
        std_dev1 = np.sqrt(np.diag(cov1))
        std_dev2 = np.sqrt(np.diag(cov2))

        # Calculate quantiles for the 1% and 99% confidence levels for both distributions
        quantiles1_left = mu1 - stats.norm.ppf(0.99) * std_dev1
        quantiles1_right = mu1 + stats.norm.ppf(0.99) * std_dev1

        quantiles2_left = mu2 - stats.norm.ppf(0.99) * std_dev2
        quantiles2_right = mu2 + stats.norm.ppf(0.99) * std_dev2

        # Check if any dimension overlaps
        overlap = np.any((quantiles1_right >= quantiles2_left) & (quantiles1_left <= quantiles2_right))

        return overlap

    @staticmethod
    def multivariate_gaussian_kl_divergence(mu_p, cov_p, mu_q, cov_q):
        """Function estimates the analytical solution for the Kullback-Leibler divergence when going from the
        prior (q) to the posterior (p) when oth prior and posteriors are Gaussian distributions.

        Args:
            mu_p (np.array [n_obs, ]): array with the mean values for the posterior distribution
            cov_p (np.array [n_obs, n_obs]): diagonal matrix with the variance for the posterior distribution
            mu_q (np.array [n_obs, ]): array with the mean values for the prior distribution
            cov_q (np.array [n_obs, n_obs]): diagonal matrix with the variance for the prior distribution distribution

        Returns:
            float: Kullback-Leibler divergence between prior and posterior
        """
        # Dimensionality of the distributions
        k = len(mu_p)

        # Inverse and determinant of the covariance matrices
        inv_cov_q = np.linalg.inv(cov_q)
        det_cov_q = np.linalg.det(cov_q)
        # inv_cov_p = np.linalg.inv(cov_p)
        det_cov_p = np.linalg.det(cov_p)

        # Terms in the KL divergence formula
        term1 = np.trace(inv_cov_q @ cov_p)
        term2 = (mu_q - mu_p).T @ inv_cov_q @ (mu_q - mu_p)
        term3 = np.log(det_cov_q / det_cov_p)

        # Calculate the KL divergence
        kl_divergence = 0.5 * (term1 + term2 - k + term3)

        return kl_divergence

    @staticmethod
    def posterior_log_likelihood(samples, mean, cov_mat):
        """Function estimates the log pdf of a Gaussian distribution manually (faster than using stats)

        Args:
            samples (np.array [mc_exploration, n_obs]): array with samples to get the pdf from
            mean (np.array [1, n_obs]): mean array of Gaussian distribution
            cov_mat (np.array [n_obs, n_obs]): covariance of the Gaussian distribution

        Returns:
            np.array [mc_exploration, ]: array with pdf value of each sample
        """
        det_R = np.linalg.det(cov_mat)
        invR = np.linalg.inv(cov_mat)
        log_constant = samples.shape[1] * math.log(2 * math.pi) + math.log(det_R)

        # vectorize means:
        means_vect = mean[:, np.newaxis]

        # Calculate differences and convert to 4D array (and its transpose):
        diff = means_vect - samples  # Shape: # means
        diff_4d = diff[:, :, np.newaxis]
        transpose_diff_4d = diff_4d.transpose(0, 1, 3, 2)

        # Calculate values inside the exponent
        inside_1 = np.einsum("abcd, dd->abcd", diff_4d, invR)
        inside_2 = np.einsum("abcd, abdc->abc", inside_1, transpose_diff_4d)
        total_inside_exponent = inside_2.transpose(2, 1, 0)
        total_inside_exponent = np.reshape(total_inside_exponent,
                                           (total_inside_exponent.shape[1], total_inside_exponent.shape[2]))

        log_likelihood = -0.5 * (log_constant + total_inside_exponent)

        # Convert likelihoods to vector:
        if log_likelihood.shape[1] == 1:
            log_likelihood = log_likelihood[:, 0]

        return log_likelihood

    def select_indexes(self, prior_samples, collocation_points):
        """

        Args:
            prior_samples: array [mc_size, n_params]
                Pre-defined samples from the parameter space, out of which the sample sets should be extracted.
            collocation_points: [tp_size, n_params]
                array with training points which were already used to train the surrogate model, and should therefore
                not be re-explored.

        Returns: array[self.mc_size,]
            With indexes of the new candidate parameter sets, to be read from the prior_samples array

        """
        n_tp = collocation_points.shape[0]
        # a) get index of elements that have already been used
        aux1_ = np.where((prior_samples[:self.mc_samples + n_tp, :] == collocation_points[:, None]).all(-1))[1]
        # b) give each element in the prior a True if it has not been used before
        # np.in1d was removed in NumPy 2.0; np.isin is the drop-in replacement
        # (same semantics, available since NumPy 1.13).
        aux2_ = np.invert(np.isin(np.arange(prior_samples[:self.mc_samples + n_tp, :].shape[0]), aux1_))
        # c) Select the first d_size_bal elements in prior_sample that have not been used before
        al_unique_index = np.arange(prior_samples[:self.mc_samples + n_tp, :].shape[0])[aux2_]
        al_unique_index = al_unique_index[:self.mc_samples]

        return al_unique_index

