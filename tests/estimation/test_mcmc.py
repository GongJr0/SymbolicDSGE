# type: ignore
import numpy as np
import pytest

from SymbolicDSGE.estimation import make_prior

_POST82_START = {"psi_pi": 2.0, "rho_r": 0.8}

_MCMC_KW = dict(n_draws=25, burn_in=5, random_state=7)
#: A start the MAP actually walks away from. Most points near the POST82 mode
#: are stationary for L-BFGS-B, which would leave the comparisons below unable
#: to tell a skipped MAP from a MAP that ran and moved nothing.
_OFF_MODE = {"psi_pi": 2.4, "rho_r": 0.85}


def test_mcmc_records_sampler_config(mcmc_estimator):
    out = mcmc_estimator.mcmc(
        n_draws=5, burn_in=2, thin=1, random_state=7, proposal_scale=0.2
    )

    cfg = out.sampler_config
    assert cfg["random_state"] == 7
    assert cfg["proposal_scale"] == 0.2
    assert set(cfg) == {
        "n_chains",
        "n_draws",
        "burn_in",
        "thin",
        "theta0",
        "adapt",
        "adapt_start",
        "adapt_end",
        "adapt_interval",
        "adapt_epsilon",
        "init_scale",
        "proposal_scale",
        "init_at_map",
        "map_options",
        "cov_fd_step_scale",
        "cov_fd_absolute_floor",
        "random_state",
        "n_jobs",
    }
    assert cfg["init_at_map"] is True
    assert out.to_spec().meta["sampler_config"] == cfg


def test_mcmc_rejects_invalid_arguments(mcmc_estimator):
    with pytest.raises(ValueError, match="n_chains must be positive"):
        mcmc_estimator.mcmc(n_chains=0, n_draws=1)
    with pytest.raises(ValueError, match="n_draws must be positive"):
        mcmc_estimator.mcmc(n_draws=0)
    with pytest.raises(ValueError, match="burn_in must be non-negative"):
        mcmc_estimator.mcmc(n_draws=1, burn_in=-1)
    with pytest.raises(ValueError, match="thin must be positive"):
        mcmc_estimator.mcmc(n_draws=1, thin=0)
    with pytest.raises(ValueError, match="proposal_scale must be positive"):
        mcmc_estimator.mcmc(n_draws=1, proposal_scale=0.0)
    with pytest.raises(ValueError, match="finite-difference settings"):
        mcmc_estimator.mcmc(n_draws=1, cov_fd_step_scale=0.0)
    with pytest.raises(ValueError, match="finite-difference settings"):
        mcmc_estimator.mcmc(n_draws=1, cov_fd_absolute_floor=0.0)
    with pytest.raises(ValueError, match="adapt_start must be positive"):
        mcmc_estimator.mcmc(n_draws=1, adapt_start=0)
    with pytest.raises(ValueError, match="must not exceed adapt_end"):
        mcmc_estimator.mcmc(n_draws=10, burn_in=4, adapt_start=9)
    with pytest.raises(ValueError, match="adapt_interval must be positive"):
        mcmc_estimator.mcmc(n_draws=1, adapt_interval=0)
    with pytest.raises(ValueError, match="adapt_epsilon must be non-negative"):
        mcmc_estimator.mcmc(n_draws=1, adapt_epsilon=-1e-8)
    with pytest.raises(ValueError, match="unsupported MAP option"):
        mcmc_estimator.mcmc(n_draws=1, map_options={"nope": 1})


def test_mcmc_precomputed_mode_reproduces_the_internal_map_chain(mcmc_estimator):
    """Skipping the MAP changes who finds the mode, not the chain that follows."""
    found = mcmc_estimator.mcmc(theta0=_OFF_MODE, init_at_map=True, **_MCMC_KW)
    at_theta0 = mcmc_estimator.mcmc(theta0=_OFF_MODE, init_at_map=False, **_MCMC_KW)
    mode = mcmc_estimator.map(theta0=_OFF_MODE)
    assert set(mode.theta) == set(mcmc_estimator.param_names)
    at_mode = mcmc_estimator.mcmc(theta0=mode.theta, init_at_map=False, **_MCMC_KW)

    assert not np.array_equal(found.samples, at_theta0.samples)
    assert np.array_equal(found.samples, at_mode.samples)
    assert found.sampler_config["init_at_map"] is True
    assert at_theta0.sampler_config["init_at_map"] is False


def test_mcmc_adaptation_over_an_empty_window_is_a_no_op(mcmc_estimator):
    kw = dict(n_draws=5, burn_in=0, thin=1, theta0=_POST82_START, random_state=7)

    empty = mcmc_estimator.mcmc(adapt=True, adapt_start=5, adapt_end=5, **kw)
    off = mcmc_estimator.mcmc(adapt=False, **kw)

    assert np.array_equal(empty.samples, off.samples)
    assert np.array_equal(empty.logpost_trace, off.logpost_trace)


def test_mcmc_clamps_adapt_end_to_the_chain_length(mcmc_estimator):
    out = mcmc_estimator.mcmc(
        n_draws=3,
        burn_in=1,
        thin=1,
        theta0=_POST82_START,
        random_state=7,
        adapt=True,
        adapt_end=125,
    )

    cfg = out.sampler_config
    assert cfg["adapt_end"] == 4
    assert cfg["adapt_start"] == 2


def test_map_with_logjac_is_the_mode_the_sampler_starts_from(transformed_estimator):
    """``jacobian=True`` is what makes a precomputed mode reusable."""
    kw = dict(n_draws=30, burn_in=5, random_state=11, cov_fd_step_scale=0.5)
    found = transformed_estimator.mcmc(**kw)

    over_theta = transformed_estimator.map(cov=False)
    reused = transformed_estimator.mcmc(
        theta0=dict(over_theta.theta), init_at_map=False, **kw
    )
    # A theta0 is parameter space, so reusing a mode re-forwards it through the
    # transform. That round trip is not bit-exact under a logit.
    np.testing.assert_allclose(found.samples, reused.samples, rtol=0, atol=1e-9)

    over_params = transformed_estimator.map(cov=False)
    mismatched = transformed_estimator.mcmc(
        theta0=dict(over_params.theta), init_at_map=False, **kw
    )
    assert not np.allclose(found.samples, mismatched.samples)


def test_mcmc_returns_expected_shapes_and_stats(mcmc_estimator):
    out = mcmc_estimator.mcmc(
        n_draws=5,
        burn_in=2,
        thin=1,
        theta0=_POST82_START,
        random_state=123,
        adapt=True,
    )
    assert out.param_names == ("psi_pi", "rho_r")
    assert out.samples.shape == (1, 5, 2)
    assert out.logpost_trace.shape == (1, 5)
    assert 0.0 <= out.accept_rate[0] <= 1.0


def test_mcmc_reports_samples_in_constrained_space_for_log_transform(post82_estimator):
    # sig_r is a shock std (positive support -> Log transform), so mcmc must report
    # its samples in constrained (positive) space, not the unconstrained draw space.
    prior = make_prior(
        distribution="log_normal",
        parameters={"mean": 0.0, "std": 0.5},
        transform="log",
    )
    est = post82_estimator(estimated_params={"sig_r": prior})
    out = est.mcmc(
        n_draws=20,
        burn_in=10,
        thin=1,
        random_state=123,
        adapt=False,
    )
    assert np.all(out.samples[0, :, 0] > 0.0)


def test_mcmc_validation_branches(post82_estimator):
    with pytest.raises(ValueError, match="requires priors"):
        post82_estimator().mcmc(n_draws=1)

    # An empty target set never reaches a routine: the constructor is where it
    # is refused, so mcmc's own emptiness guard is no longer reachable.
    with pytest.raises(ValueError, match="at least one parameter"):
        post82_estimator(estimated_params=[])
