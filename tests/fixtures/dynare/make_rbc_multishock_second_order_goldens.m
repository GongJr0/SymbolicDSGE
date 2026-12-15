% make_rbc_multishock_second_order_goldens.m
%   Run after:
%     dynare rbc_multishock_second_order.mod noclearall
%
% Every second-order golden of the three-shock RBC, in one file:
%   dr   the order-2 decision rule: ghx / ghu, ghxx / ghxu / ghuu, ghs2
%   sim  pruned simulations: deterministic, stochastic, and an IRF firing all
%        three shocks at once
%   mom  pruned theoretical moments and Dynare's order-2 decompositions
%
% The point of the model is what the single-shock fixture cannot reach:
%   - shock cross terms under correlated innovations
%   - a complex root pair in the state transition through the AR(2) discount.
%
% RAW ONLY. Nothing here re-dates, rescales, or re-indexes a Dynare output.
% Arrays are dumped as Dynare produced them, with the vocabularies that label
% them; every alignment with our layout lives in the tests.
%   dr    rows in DR order (dr_names), state columns in state_var order
%         (state_names); second-order columns are Kronecker products, column
%         (i-1)*q + j of kron(A, B) pairing A(i) with B(j)
%   sim   paths are simult_'s output without its y0 column, one row per row of
%         the shock matrix, columns in declaration order (endo_names, auxiliary
%         variables included); y0 is dumped alongside
%   mom   rows in var_list order (mom.names, the declared variables);
%         autocorr is (nvar, nvar, ar), slice k is oo_.autocorr{k}, already
%         normalized; vardec is in percent; cond_vardec is (nvar, nsteps, nexo)
%         in fractions

  iorder = 2;

  endo_names  = cellstr(M_.endo_names);
  exo_names   = cellstr(M_.exo_names);
  param_names = cellstr(M_.param_names);
  getp = @(nm) M_.params(find(strcmp(param_names, nm), 1));

% ---------------------------------------------------------------------------
% DECISION RULE
% ---------------------------------------------------------------------------

  dr = struct();
  dr.endo_names  = endo_names';
  dr.exo_names   = exo_names';
  dr.dr_names    = endo_names(oo_.dr.order_var)';
  dr.state_names = endo_names(oo_.dr.state_var)';
  dr.ys          = oo_.dr.ys;
  dr.Sigma_e     = M_.Sigma_e;
  dr.ghx  = oo_.dr.ghx;
  dr.ghu  = oo_.dr.ghu;
  dr.ghxx = oo_.dr.ghxx;
  dr.ghxu = oo_.dr.ghxu;
  dr.ghuu = oo_.dr.ghuu;
  dr.ghs2 = oo_.dr.ghs2;

  % Symmetry is the check that the Kronecker labelling describes the arrays.
  n_state = numel(dr.state_names);
  n_exo   = M_.exo_nbr;
  swap_xx = reshape(permute(reshape(1:n_state^2, n_state, n_state), [2 1]), 1, []);
  swap_uu = reshape(permute(reshape(1:n_exo^2, n_exo, n_exo), [2 1]), 1, []);
  assert(max(max(abs(dr.ghxx - dr.ghxx(:, swap_xx)))) < 1e-10, 'ghxx is not symmetric');
  assert(max(max(abs(dr.ghuu - dr.ghuu(:, swap_uu)))) < 1e-10, 'ghuu is not symmetric');

% ---------------------------------------------------------------------------
% SIMULATIONS
% ---------------------------------------------------------------------------
% simult_ takes y0 as the full endogenous vector one period before the first
% simulated period and returns it in column 1, then one period per row of the
% shock matrix. y0 displaces every state, the lag of d included: Dynare carries
% d(-2) through an auxiliary variable holding d(-1).

  options_.pruning = 1;

  idx = @(nm) find(strcmp(endo_names, nm), 1);
  idx_d = idx('d');
  idx_aux_d = [];
  for a = 1:numel(M_.aux_vars)
    av = M_.aux_vars(a);
    if av.type == 1 && av.orig_index == idx_d && av.orig_lead_lag == -1
      idx_aux_d = av.endo_index;
    end
  end
  assert(~isempty(idx_aux_d), 'no auxiliary lag of d');

  y0 = oo_.dr.ys;
  y0(idx('z')) = 0.02;
  y0(idx_d)    = -0.015;
  y0(idx_aux_d) = -0.01;
  y0(idx('g')) = 0.03;
  y0(idx('k')) = 1.01 * oo_.dr.ys(idx('k'));

  sig = [getp('sig_z'), getp('sig_d'), getp('sig_g')];

  % Every row carries at least two nonzero innovations, so the ghuu
  % off-diagonals reach every state update. Raw innovations, in levels.
  shock_std = [
      0.25  -0.60   0.40
     -0.70   0.35  -0.15
      0.10   0.80   0.55
      0.60  -0.25  -0.70
     -0.20   0.15   0.30
      0.00  -0.45   0.20
      0.35   0.50  -0.35
     -0.45  -0.10   0.65
      0.15   0.70  -0.20
     -0.10  -0.55   0.10
      0.05   0.20   0.45
      0.20   0.30  -0.60
  ];

  T_det = 24;
  T_irf = 24;

  sim = struct();
  sim.endo_names = endo_names';
  sim.exo_names  = exo_names';
  sim.y0         = y0;
  sim.ex_det     = zeros(T_det, n_exo);
  sim.ex_stoch   = shock_std * diag(sig);
  sim.ex_irf     = zeros(T_irf, n_exo);
  sim.ex_irf(1, :) = sig;

  simulate = @(y_init, ex) simult_(M_, options_, y_init, oo_.dr, ex, iorder);
  y_det   = simulate(y0, sim.ex_det);
  y_stoch = simulate(y0, sim.ex_stoch);
  y_irf   = simulate(oo_.dr.ys, sim.ex_irf);
  y_base  = simulate(oo_.dr.ys, zeros(T_irf, n_exo));

  sim.det   = y_det(:, 2:end)';
  sim.stoch = y_stoch(:, 2:end)';
  sim.irf   = (y_irf(:, 2:end) - y_base(:, 2:end))';

  assert(size(sim.stoch, 1) == size(sim.ex_stoch, 1), ...
         'path is not the same length as the shock block that drove it');

% ---------------------------------------------------------------------------
% MOMENTS
% ---------------------------------------------------------------------------
% stoch_simul at order 2 with pruning and no periods takes Dynare's pruned
% state-space moments. Its decompositions at order 2 are those of the
% first-order part of the solution.

  n_ar  = 5;
  steps = [1 4 8 40];

  options_.order = 2;
  options_.pruning = 1;
  options_.periods = 0;
  options_.irf = 0;
  options_.ar = n_ar;
  options_.nograph = true;
  options_.noprint = true;
  options_.nomoments = false;
  options_.nocorr = false;
  options_.nodecomposition = false;
  options_.contemporaneous_correlation = true;
  options_.conditional_variance_decomposition = steps;

  [info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, {});
  assert(~info(1), 'stoch_simul failed');

  nvar = numel(oo_.mean);
  mom = struct();
  mom.names       = endo_names(1:nvar)';
  mom.exo_names   = exo_names';
  mom.Sigma_e     = M_.Sigma_e;
  mom.ar          = n_ar;
  mom.steps       = steps;
  mom.mean        = oo_.mean;
  mom.var         = oo_.var;
  mom.corr        = oo_.contemporaneous_correlation;
  mom.autocorr    = zeros(nvar, nvar, n_ar);
  for k = 1:n_ar
    mom.autocorr(:, :, k) = oo_.autocorr{k};
  end
  mom.vardec      = oo_.variance_decomposition;
  mom.cond_vardec = oo_.conditional_variance_decomposition;

% ---------------------------------------------------------------------------
% SAVE
% ---------------------------------------------------------------------------

  save('-v7', '../goldens/rbc_multishock_second_order_goldens.mat', 'dr', 'sim', 'mom');

  fprintf('\n--- rbc_multishock second order goldens ---\n');
  fprintf('DR rows    : %s\n', strjoin(dr.dr_names, ','));
  fprintf('state cols : %s\n', strjoin(dr.state_names, ','));
  fprintf('endo names : %s\n', strjoin(sim.endo_names, ','));
  fprintf('mom rows   : %s\n', strjoin(mom.names, ','));
  fprintf('written: ../goldens/rbc_multishock_second_order_goldens.mat\n');
