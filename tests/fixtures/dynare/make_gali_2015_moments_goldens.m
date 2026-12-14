% make_gali_2015_moments_goldens.m
%   Run after:
%     dynare gali_2015.mod noclearall
%
% Dumps Dynare's first-order theoretical moments and variance decompositions
% for Gali (2015) ch. 3, and the Lyapunov solves behind them.
%
% The model carries an exact unit root (p = p(-1) + pi) that w and m_nominal
% load on, so the moments exercise Dynare's stationary subset.
%
% TEST INPUTS. The .mod stays Pfeifer's, so the two inputs below are set here
% and dumped:
%   - a correlation between eps_a and eps_z, so the decomposition depends on
%     the Cholesky ordering;
%   - measurement error on both varobs, so Dynare fills the _ME decompositions.
%
% RAW ONLY. Every array is Dynare's output as stored, in declaration order:
%   mean, var             nvar, (nvar, nvar)
%   corr                  (nvar, nvar)
%   autocorr              (nvar, nvar, ar), slice k is oo_.autocorr{k}:
%                         Corr(y_t, y_{t-k}), already normalized
%   vardec                (nvar, nexo), in percent
%   vardec_me             (nme, nexo + 1), in percent, rows me_rows
%   cond_vardec           (nvar, nsteps, nexo), fractions
%   cond_vardec_me        (nme, nsteps, nexo + 1), fractions, rows me_rows
% Moments never include measurement error; only the _ME decompositions do.

  test_corr_a_z = 0.3;
  test_me_std   = [0.1; 0.2];   % in options_.varobs order
  n_ar          = 5;
  steps         = [1 4 8 40];

  endo_names = cellstr(M_.endo_names);
  exo_names  = cellstr(M_.exo_names);
  varobs     = options_.varobs(:)';

  assert(isequal(varobs, {'pi_ann', 'i_ann'}), 'unexpected varobs');

% ---------------------------------------------------------------------------
% TEST INPUTS
% ---------------------------------------------------------------------------

  idx_ea = find(strcmp(exo_names, 'eps_a'), 1);
  idx_ez = find(strcmp(exo_names, 'eps_z'), 1);
  sd_e = sqrt(diag(M_.Sigma_e));
  M_.Sigma_e(idx_ea, idx_ez) = test_corr_a_z * sd_e(idx_ea) * sd_e(idx_ez);
  M_.Sigma_e(idx_ez, idx_ea) = M_.Sigma_e(idx_ea, idx_ez);
  M_.Correlation_matrix = diag(1 ./ sd_e) * M_.Sigma_e * diag(1 ./ sd_e);
  % conditional_variance_decomposition.m reads this flag, not Sigma_e, to pick
  % between sqrt(diag(Sigma_e)) and chol(Sigma_e).
  M_.sigma_e_is_diagonal = false;

  M_.H = diag(test_me_std .^ 2);
  M_.Correlation_matrix_ME = eye(numel(varobs));

% ---------------------------------------------------------------------------
% MOMENTS
% ---------------------------------------------------------------------------

  options_.order = 1;
  options_.periods = 0;
  options_.irf = 0;
  options_.ar = n_ar;
  options_.nograph = true;
  options_.noprint = true;
  options_.nomoments = false;
  options_.nocorr = false;
  options_.contemporaneous_correlation = true;
  options_.conditional_variance_decomposition = steps;
  if isempty(options_.qz_criterium)
    options_.qz_criterium = 1 + 1e-6;
  end

  [info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, {});
  assert(~info(1), 'stoch_simul failed');

  nvar = M_.endo_nbr;
  me_rows = endo_names(ismember(endo_names, varobs))';

  mom = struct();
  mom.endo_names     = endo_names';
  mom.exo_names      = exo_names';
  mom.varobs         = varobs;
  mom.me_rows        = me_rows;
  mom.ys             = oo_.dr.ys;
  mom.Sigma_e        = M_.Sigma_e;
  mom.H              = M_.H;
  mom.ar             = n_ar;
  mom.steps          = steps;
  mom.mean           = oo_.mean;
  mom.var            = oo_.var;
  mom.corr           = oo_.contemporaneous_correlation;
  mom.autocorr       = zeros(nvar, nvar, n_ar);
  for k = 1:n_ar
    mom.autocorr(:, :, k) = oo_.autocorr{k};
  end
  mom.vardec         = oo_.variance_decomposition;
  mom.vardec_me      = oo_.variance_decomposition_ME;
  mom.cond_vardec    = oo_.conditional_variance_decomposition;
  mom.cond_vardec_me = oo_.conditional_variance_decomposition_ME;

  nonstat = endo_names(isnan(oo_.mean))';
  assert(isempty(setxor(nonstat, {'p', 'w', 'm_nominal'})), ...
         'nonstationary set is not {p, w, m_nominal}: %s', strjoin(nonstat, ','));
  assert(isequal(size(mom.vardec_me), [numel(varobs), M_.exo_nbr + 1]), ...
         'no _ME decomposition: is M_.H set and options_.varobs_id filled?');

% ---------------------------------------------------------------------------
% LYAPUNOV
% ---------------------------------------------------------------------------
% gali: the A and W th_autocovariances.m hands to lyapunov_symm, states in DR
% order. Its roots are real, so it never forms a 2x2 Schur block.
%
% synthetic: a complex pair, an exact unit root, and two real roots, moved off
% quasi-triangular form by a fixed non-orthogonal similarity. W has rank 2.
%
% lyapunov_symm solves x = a x a' + b on the stable subspace; u spans the
% unit-root Schur vectors, so only u * u' is basis free.

  index_states = M_.nstatic + (1:M_.nspred)';
  [A_g, B_g] = kalman_transition_matrix(oo_.dr, index_states, 1:M_.nspred);
  W_g = B_g * M_.Sigma_e * B_g';
  [X_g, U_g] = lyapunov_symm(A_g, W_g, options_.lyapunov_fixed_point_tol, ...
                             options_.qz_criterium, ...
                             options_.lyapunov_complex_threshold, 0, options_.debug);
  assert(size(U_g, 2) == 1, 'gali: expected exactly one unit root');

  th = 0.6;
  T0 = blkdiag(0.9 * [cos(th) sin(th); -sin(th) cos(th)], 1.0, 0.6, -0.4);
  S  = [1.0 0.5 0.0 0.2 0.0
        0.0 1.0 0.3 0.0 0.1
        0.4 0.0 1.0 0.0 0.0
        0.0 0.2 0.0 1.0 0.6
        0.1 0.0 0.0 0.3 1.0];
  G  = [1.0 0.0
        0.5 1.0
        0.0 0.3
        0.2 0.0
        0.0 0.4];
  A_s = S * T0 / S;
  W_s = G * G';
  [X_s, U_s] = lyapunov_symm(A_s, W_s, options_.lyapunov_fixed_point_tol, ...
                             options_.qz_criterium, ...
                             options_.lyapunov_complex_threshold, 0, options_.debug);
  assert(size(U_s, 2) == 1, 'synthetic: expected exactly one unit root');

  lyap = struct();
  lyap.state_names  = endo_names(oo_.dr.order_var(index_states))';
  lyap.qz_criterium = options_.qz_criterium;
  lyap.gali_A = A_g;
  lyap.gali_W = W_g;
  lyap.gali_X = X_g;
  lyap.gali_U = U_g;
  lyap.synthetic_A = A_s;
  lyap.synthetic_W = W_s;
  lyap.synthetic_X = X_s;
  lyap.synthetic_U = U_s;

% ---------------------------------------------------------------------------
% SAVE
% ---------------------------------------------------------------------------

  save('-v7', '../goldens/gali_2015_moments_goldens.mat', 'mom', 'lyap');

  fprintf('\n--- gali 2015 moment goldens ---\n');
  fprintf('nonstationary: %s\n', strjoin(nonstat, ','));
  fprintf('me rows      : %s\n', strjoin(me_rows, ','));
  fprintf('gali states  : %s\n', strjoin(lyap.state_names, ','));
  fprintf('written: ../goldens/gali_2015_moments_goldens.mat\n');
