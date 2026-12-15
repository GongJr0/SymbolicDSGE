// RBC with three correlated shocks, for generating second-order goldens under
// Octave + Dynare; NOT shipped in the library MODELS/. Run:
//   dynare rbc_multishock_second_order.mod noclearall
//   make_rbc_multishock_second_order_goldens
//
// Goldens: the order-2 decision rule, pruned simulations, and pruned moments,
// all in ../goldens/rbc_multishock_second_order_goldens.mat. The shock cross
// terms and the risk correction run against a full covariance rather than one
// variance, and the AR(2) discount factor puts a complex root pair in the state
// transition.
//
// Economics is identical to tests/fixtures/models/rbc_multishock_second_order.yaml,
// which is written in the same natural time. g_obs is the yaml's observable,
// declared here as an endogenous variable so that Dynare reports its moments.
//
// z, d and g each enter through a different nonlinearity, so no cross term is
// zero by construction. All three are zero in steady state, which leaves the
// textbook RBC steady state with gbar taken out of consumption.

var c k z d g g_obs;
varexo e_z e_d e_g;
parameters beta gamma alpha delta gbar rho_z rho_d1 rho_d2 rho_g
           sig_z sig_d sig_g corr_zd corr_zg corr_dg;

beta    = 0.99;
gamma   = 2.0;
alpha   = 0.33;
delta   = 0.025;
gbar    = 0.5;
rho_z   = 0.95;
rho_d1  = 1.2;
rho_d2  = -0.5;
rho_g   = 0.90;
sig_z   = 0.010;
sig_d   = 0.008;
sig_g   = 0.015;
corr_zd = 0.35;
corr_zg = -0.20;
corr_dg = 0.15;

model;
  c^(-gamma) = beta * exp(d) * c(+1)^(-gamma)
             * (alpha * exp(z(+1)) * k^(alpha - 1) + 1 - delta);
  c + k + gbar * exp(g) = exp(z) * k(-1)^alpha + (1 - delta) * k(-1);
  z = rho_z * z(-1) + e_z;
  d = rho_d1 * d(-1) + rho_d2 * d(-2) + e_d;
  g = rho_g * g(-1) + e_g;
  g_obs = gbar * exp(g);
end;

steady_state_model;
  z = 0;
  d = 0;
  g = 0;
  k = (alpha / (1/beta - 1 + delta))^(1 / (1 - alpha));
  c = k^alpha - delta * k - gbar;
  g_obs = gbar;
end;
steady;
check;

shocks;
  var e_z; stderr sig_z;
  var e_d; stderr sig_d;
  var e_g; stderr sig_g;
  corr e_z, e_d = corr_zd;
  corr e_z, e_g = corr_zg;
  corr e_d, e_g = corr_dg;
end;

stoch_simul(order = 2, irf = 0, noprint);
