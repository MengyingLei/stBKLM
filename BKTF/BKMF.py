"""Bayesian kernelized matrix factorization for a location-by-time matrix."""

import argparse
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.io import loadmat
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse.csgraph import laplacian


def cov_matern(d, loghyper, x):
    """Matérn covariance on a line, with smoothness d/2 and log(length, SD)."""
    ell, sd = np.exp(loghyper)
    x = np.asarray(x, dtype=float)
    t = np.sqrt(d) * np.abs(x[:, None] - x[None, :]) / ell
    if d == 1:
        polynomial = 1
    elif d == 3:
        polynomial = 1 + t
    elif d == 5:
        polynomial = 1 + t * (1 + t / 3)
    elif d == 7:
        polynomial = 1 + t * (1 + t * (6 + t) / 15)
    else:
        raise ValueError('d_Matern must be 1, 3, 5, or 7')
    return sd**2 * polynomial * np.exp(-t)


def RL_precision(logbeta, A):
    """Regularized normalized graph Laplacian. Isolated nodes have unit precision."""
    A = A.toarray() if sparse.issparse(A) else np.asarray(A)
    graph_laplacian = laplacian(A.astype(float, copy=False), normed=True)
    return np.eye(A.shape[0]) + np.exp(logbeta) * graph_laplacian


def compute_factor_term(G, mask, Y, dim):
    """Sufficient statistics H' H and H' y for observed entries in column order."""
    design = sparse.kron(G, sparse.eye(dim, format='csr'), format='csr')
    observed = np.asarray(mask, dtype=bool).ravel(order='F')
    design = design[np.flatnonzero(observed)]
    y = np.asarray(Y).ravel(order='F')[observed, None]
    return design.T @ design, design.T @ y


def compute_likeli_term(invK, R, tau, HH, Hy):
    invSigma = sparse.kron(sparse.eye(R, format='csr'), invK, format='csr')
    cholL = cholesky((tau * HH + invSigma).toarray())
    projected = solve_triangular(cholL.T, Hy, lower=True)
    log_term = 0.5 * tau**2 * np.sum(projected**2) - np.log(cholL.diagonal()).sum()
    return invSigma, cholL, log_term


def compute_likeli_KU(tau, invKu, HHU, HyU, R):
    invKU, cholLU, log_term = compute_likeli_term(invKu, R, tau, HHU, HyU)
    cholLu = cholesky(invKu)
    return cholLu, invKU, cholLU, log_term + R * np.log(cholLu.diagonal()).sum()


def compute_likeli_KV(tau, Kv, HHV, HyV, R):
    eigvalKv, vectors = np.linalg.eigh(Kv)
    if np.any(eigvalKv <= 0):
        raise np.linalg.LinAlgError('Temporal covariance is not numerically positive definite')
    invKv = (vectors / eigvalKv) @ vectors.T
    invKV, cholLV, log_term = compute_likeli_term(invKv, R, tau, HHV, HyV)
    # Each factor column has covariance Kv, giving the prior term -R/2 log|Kv|.
    return eigvalKv, invKV, cholLV, log_term - 0.5 * R * np.log(eigvalKv).sum()


def prior_theta(hpri, theta):
    mean, precision = hpri
    return -0.5 * precision * (theta - mean)**2


def theta_range(ranges, theta, min_hp, max_hp, *, rng=np.random):
    left = theta - ranges * rng.random()
    return max(left, min_hp), min(left + ranges, max_hp)


def _slice_move(theta, width, current_loglik, bounds, hpri, evaluate, rng):
    left, right = theta_range(width, theta, *bounds, rng=rng)
    current_logp = current_loglik + prior_theta(hpri, theta)
    if not np.isfinite(current_logp):
        raise ValueError('The current kernel log posterior must be finite')
    threshold = current_logp - rng.exponential()
    while True:
        candidate = rng.uniform(left, right)
        try:
            info, precision, chol, loglik = evaluate(candidate)
        except np.linalg.LinAlgError:
            # A numerically singular candidate lies outside the evaluable slice.
            loglik = -np.inf
        if np.isfinite(loglik) and loglik + prior_theta(hpri, candidate) >= threshold:
            return candidate, precision, chol, info, loglik
        if candidate < theta:
            left = candidate
        else:
            right = candidate


def hyperU_RL_marginal(theta_est, ranges, likeli, tau, HHU, HyU, min_hp, max_hp,
                       hpri, A, R, *, rng=np.random):
    def evaluate(theta):
        return compute_likeli_KU(tau, RL_precision(theta, A), HHU, HyU, R)

    return _slice_move(theta_est, ranges, likeli, (min_hp, max_hp), hpri, evaluate, rng)


def hyperV_Matern_marginal(theta_est, ranges, likeli, tau, HHV, HyV, min_hp,
                           max_hp, hpri, d_Matern, matern_var, T, R, *, rng=np.random):
    times = np.arange(T)

    def evaluate(theta):
        Kv = cov_matern(d_Matern, [theta, np.log(matern_var)], times)
        return compute_likeli_KV(tau, Kv, HHV, HyV, R)

    return _slice_move(theta_est, ranges, likeli, (min_hp, max_hp), hpri, evaluate, rng)


def mvnrnd_pre_ch(mean, chol_prec, *, rng=np.random):
    noise = rng.standard_normal(mean.shape)
    return mean + solve_triangular(chol_prec, noise, lower=False)


def sample_factor(tau, cholL, Hy, N, *, rng=np.random):
    tmp = solve_triangular(cholL.T, Hy, lower=True)
    mean = tau * solve_triangular(cholL, tmp, lower=False)
    return mvnrnd_pre_ch(mean, cholL, rng=rng).reshape(N, order='F')


def sample_tau(Y, Y_est, mask_matrix, num_obser, a0, b0, *, rng=np.random):
    observed = np.asarray(mask_matrix, dtype=bool)
    residual = Y[observed] - Y_est[observed]
    rate = b0 + 0.5 * np.sum(residual**2)
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError('The conditional Gamma rate for the noise precision must be positive and finite')
    return rng.gamma(shape=a0 + 0.5 * num_obser, scale=1 / rate)


def compute_mae(Y, Y_est, mask_test):
    test = np.asarray(mask_test, dtype=bool)
    return np.abs(Y_est[test] - Y[test]).mean() if test.any() else np.nan


def compute_rmse(Y, Y_est, mask_test):
    test = np.asarray(mask_test, dtype=bool)
    return np.sqrt(np.mean((Y_est[test] - Y[test])**2)) if test.any() else np.nan


def _as_mask(mask, shape, name):
    mask = np.asarray(mask)
    if mask.shape != shape or not np.all((mask == 0) | (mask == 1)):
        raise ValueError(f'{name} must be a binary mask with the same shape as I')
    return mask.astype(bool, copy=False)


def BKMF(I, A, Omega, mask_test, U_gra_scale, V_matern_scale, V_matern_var,
         ranges, min_hp, max_hp, hpri, d_Matern, a0, b0, tau0, R, burn_iter,
         pos_iter, start, *, rng=np.random, verbose=True):
    """Fit BKMF with explicit, disjoint training and evaluation masks."""
    I = np.asarray(I, dtype=float)
    if I.ndim != 2 or I.size == 0:
        raise ValueError('I must be a nonempty locations-by-times matrix')
    locations, times = I.shape
    A = A.toarray() if sparse.issparse(A) else np.asarray(A)
    if (A.shape != (locations, locations) or not np.isfinite(A).all()
            or np.any(A < 0) or not np.allclose(A, A.T)):
        raise ValueError('A must be a finite, symmetric, nonnegative adjacency matrix matching the locations')
    train = _as_mask(Omega, I.shape, 'Omega')
    test = _as_mask(mask_test, I.shape, 'mask_test')
    if not train.any():
        raise ValueError('The training mask contains no observations')
    if (train & test).any() or not np.isfinite(I[train | test]).all():
        raise ValueError('Training and test entries must be disjoint and finite')
    if any(not isinstance(n, (int, np.integer)) for n in (R, burn_iter, pos_iter)):
        raise ValueError('R, burn_iter, and pos_iter must be integers')
    if R < 1 or burn_iter < 0 or pos_iter < 1:
        raise ValueError('R and pos_iter must be positive and burn_iter must be nonnegative')
    positive = np.asarray([U_gra_scale, V_matern_scale, V_matern_var, tau0])
    if not np.isfinite(positive).all() or np.any(positive <= 0):
        raise ValueError('Kernel scales and initial precision must be positive and finite')
    if not np.isfinite([a0, b0]).all() or min(a0, b0) < 0:
        raise ValueError('Gamma prior parameters must be finite and nonnegative')
    initial = np.log([U_gra_scale, V_matern_scale])
    ranges, min_hp, max_hp = (np.asarray(x, dtype=float) for x in (ranges, min_hp, max_hp))
    if any(x.shape != (2,) for x in (ranges, min_hp, max_hp)):
        raise ValueError('Specify a slice width and log bounds for each kernel')
    if not np.all(np.isfinite(ranges) & (ranges > 0) & (min_hp <= initial) & (initial <= max_hp)):
        raise ValueError('Use positive finite slice widths and bounds containing the initial log scales')
    hpri = np.asarray(hpri, dtype=float)
    if hpri.shape != (2, 2) or not np.isfinite(hpri).all() or np.any(hpri[:, 1] < 0):
        raise ValueError('hpri must give a finite (mean, nonnegative precision) pair for each log scale')

    train_mean = I[train].mean()
    centered = I - train_mean
    y_train = np.where(train, centered, 0)
    n_train = np.count_nonzero(train)
    G = [0.1 * rng.standard_normal((n, R)) for n in I.shape]
    G_save = [np.empty((n, R, pos_iter)) for n in I.shape]
    max_iter = burn_iter + pos_iter
    mae = np.empty(max_iter)
    rmse = np.empty(max_iter)
    hyper_K = np.empty((max_iter + 1, 2))
    hyper_K[0] = initial
    tau = np.empty(max_iter + 1)
    tau[0] = tau0
    estimate_sum = np.zeros_like(I)

    for it in range(max_iter):
        HHU, HyU = compute_factor_term(G[1], train, y_train, locations)
        invKu = RL_precision(hyper_K[it, 0], A)
        current_u = compute_likeli_KU(tau[it], invKu, HHU, HyU, R)[-1]
        hyper_K[it + 1, 0], _, cholU, _, _ = hyperU_RL_marginal(
            hyper_K[it, 0], ranges[0], current_u, tau[it], HHU, HyU,
            min_hp[0], max_hp[0], hpri[0], A, R, rng=rng)
        G[0] = sample_factor(tau[it], cholU, HyU, (locations, R), rng=rng)

        # Both the current and proposed temporal scales condition on this new U.
        HHV, HyV = compute_factor_term(G[0], train.T, y_train.T, times)
        Kv = cov_matern(d_Matern, [hyper_K[it, 1], np.log(V_matern_var)], np.arange(times))
        current_v = compute_likeli_KV(tau[it], Kv, HHV, HyV, R)[-1]
        hyper_K[it + 1, 1], _, cholV, _, _ = hyperV_Matern_marginal(
            hyper_K[it, 1], ranges[1], current_v, tau[it], HHV, HyV,
            min_hp[1], max_hp[1], hpri[1], d_Matern, V_matern_var, times, R, rng=rng)
        G[1] = sample_factor(tau[it], cholV, HyV, (times, R), rng=rng)
        estimate = G[0] @ G[1].T
        tau[it + 1] = sample_tau(centered, estimate, train, n_train, a0, b0, rng=rng)

        if it == burn_iter:
            estimate_sum.fill(0)
        if it >= burn_iter:
            for factor_draws, factor in zip(G_save, G):
                factor_draws[:, :, it - burn_iter] = factor
        estimate_sum += estimate
        count = it + 1 if it < burn_iter else it - burn_iter + 1
        running_mean = estimate_sum / count
        mae[it] = compute_mae(centered, running_mean, test)
        rmse[it] = compute_rmse(centered, running_mean, test)
        if verbose:
            print(f'Iteration {it + 1}/{max_iter}  tau={tau[it + 1]:.4g}  '
                  f'MAE={mae[it]:.4f}  RMSE={rmse[it]:.4f}  elapsed={time.time() - start:.1f}s')

    return G, G_save, hyper_K, tau, mae, rmse, estimate_sum / pos_iter + train_mean


def generate_missing_RM(missing_rate, N, Omega_raw, *, rng=np.random):
    """Independently hold out eligible matrix entries with probability missing_rate."""
    available = _as_mask(Omega_raw, tuple(N), 'Omega_raw')
    if not 0 <= missing_rate < 1:
        raise ValueError('missing_rate must lie in [0, 1)')
    train = available & (rng.random(N) >= missing_rate)
    return train.astype(np.int8), (available & ~train).astype(np.int8)


def _sensor_split(available, fraction, rng):
    """Hold out all eligible times at a random subset of locations."""
    rows = np.flatnonzero(available.any(axis=1))
    if fraction > 0 and rows.size < 2:
        raise ValueError('Sensor holdout needs at least two locations with observations')
    count = min(rows.size - 1, max(1, round(fraction * rows.size))) if fraction else 0
    test = np.zeros_like(available)
    held_out = rng.choice(rows, size=count, replace=False)
    test[held_out] = available[held_out]
    return (available & ~test).astype(np.int8), test.astype(np.int8)


def run_BKMF(I, A, missing_rate=0.5, U_gra_scale=1, V_matern_scale=1,
             V_matern_var=1, ranges=(np.log(10), np.log(10)),
             min_hp=(np.log(1e-3), np.log(1e-6)), max_hp=(np.log(1e3), np.log(1e6)),
             hpri=((np.log(10), 1), (np.log(10), 1)), d_Matern=3, a0=1e-6,
             b0=1e-6, tau0=1e-2, R=10, burn_iter=80, pos_iter=40, *,
             observed_mask=None, holdout='entry', rng=np.random, verbose=True):
    """Split observations and fit BKMF. Return factors, draws, traces, mean and masks.

    By default finite nonzero values are eligible. Pass observed_mask to include
    measured zeros. V_matern_var is the historical name for the temporal kernel
    standard deviation. Pass a NumPy Generator for a reproducible independent run.
    """
    I = np.asarray(I, dtype=float)
    if I.ndim != 2 or not 0 <= missing_rate < 1:
        raise ValueError('Expected a matrix I and a missing_rate in [0, 1)')
    if observed_mask is None:
        available = np.isfinite(I) & (I != 0)
    else:
        available = _as_mask(observed_mask, I.shape, 'observed_mask')
        if not np.isfinite(I[available]).all():
            raise ValueError('observed_mask may select only finite observations')
    if holdout == 'entry':
        train, test = generate_missing_RM(missing_rate, I.shape, available, rng=rng)
    elif holdout == 'sensor':
        train, test = _sensor_split(available, missing_rate, rng)
    else:
        raise ValueError("holdout must be 'entry' or 'sensor'")
    fit = BKMF(I, A, train, test, U_gra_scale, V_matern_scale, V_matern_var,
               ranges, min_hp, max_hp, hpri, d_Matern, a0, b0, tau0, R,
               burn_iter, pos_iter, time.time(), rng=rng, verbose=verbose)
    return (*fit, train, test)


def load_seattle(*, quick=False):
    """Load the bundled speed matrix and matching sensor graph in the same order."""
    data_dir = Path(__file__).resolve().parents[1] / 'data' / 'traffic' / 'seattle'
    speeds = loadmat(data_dir / 'sedata_amonth_matrix.mat')['data_matrix']
    adjacency = loadmat(data_dir / 'seattle_adj.mat')['A']
    if quick:
        return speeds[:12, :48], adjacency[:12, :12]
    return speeds, adjacency


def main():
    parser = argparse.ArgumentParser(description='Fit BKMF to the bundled Seattle traffic speeds.')
    parser.add_argument('--quick', action='store_true', help='use 12 sensors, 48 hours, rank 2 and a short chain')
    parser.add_argument('--holdout', choices=('entry', 'sensor'), default='entry')
    parser.add_argument('--missing-rate', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=6)
    parser.add_argument('--rank', type=int, help='default: 2 with --quick, otherwise 10')
    parser.add_argument('--burn-in', type=int, help='default: 20 with --quick, otherwise 80')
    parser.add_argument('--samples', type=int, help='default: 30 with --quick, otherwise 40')
    parser.add_argument('--verbose', action='store_true', help='print a diagnostic line per iteration')
    args = parser.parse_args()
    rank = args.rank if args.rank is not None else (2 if args.quick else 10)
    burn = args.burn_in if args.burn_in is not None else (20 if args.quick else 80)
    draws = args.samples if args.samples is not None else (30 if args.quick else 40)
    I, A = load_seattle(quick=args.quick)
    print(f'Seattle BKMF | {I.shape[0]} sensors x {I.shape[1]} hours | rank {rank} | '
          f'{burn} burn-in + {draws} retained | {args.holdout} holdout | seed {args.seed}', flush=True)
    try:
        result = run_BKMF(I, A, args.missing_rate, R=rank, burn_iter=burn, pos_iter=draws,
                          holdout=args.holdout, rng=np.random.default_rng(args.seed), verbose=args.verbose)
    except ValueError as error:
        parser.error(str(error))
    _, _, _, _, mae, rmse, _, train, test = result
    print(f'Training entries: {train.sum()} | held-out entries: {test.sum()}')
    if test.any():
        print(f'Posterior mean on held-out entries | MAE {mae[-1]:.4f} | RMSE {rmse[-1]:.4f}')


if __name__ == '__main__':
    main()
