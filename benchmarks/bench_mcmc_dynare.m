function bench_mcmc_dynare(workdir, model_name, draws, burn_in, warmup, reps, seed, hessian_step_scale, output_path)
  previous_dir = pwd;
  restore_dir = onCleanup(@() cd(previous_dir));
  cd(workdir);
  dynare(model_name, 'noclearall', 'nograph');

  global M_ options_ oo_ estim_params_ bayestopt_ dataset_ dataset_info
  options_.gstep(2) = hessian_step_scale;
  M0 = M_; options0 = options_; oo0 = oo_; estim_params0 = estim_params_;
  bayestopt0 = bayestopt_; dataset0 = dataset_; dataset_info0 = dataset_info;
  for i = 1:warmup
    run_chain(M0, options0, oo0, estim_params0, bayestopt0, dataset0, dataset_info0, draws, burn_in, seed + i - 1);
  end

  times = zeros(reps, 1);
  samples = [];
  accept_rate = NaN;
  for i = 1:reps
    started = tic;
    [samples, accept_rate] = run_chain(M0, options0, oo0, estim_params0, bayestopt0, dataset0, dataset_info0, draws, burn_in, seed + warmup + i - 1);
    times(i) = toc(started);
  end
  save('-v7', output_path, 'times', 'samples', 'accept_rate');
end

function [samples, accept_rate] = run_chain(M0, options0, oo0, estim_params0, bayestopt0, dataset0, dataset_info0, draws, burn_in, seed)
  global M_ options_ oo_ estim_params_ bayestopt_ dataset_ dataset_info
  M_ = M0; options_ = options0; oo_ = oo0; estim_params_ = estim_params0;
  bayestopt_ = bayestopt0; dataset_ = dataset0; dataset_info = dataset_info0;
  total_steps = draws + burn_in;

  options_.mode_compute = 4;
  options_.cova_compute = 1;
  options_.mh_replic = total_steps;
  options_.mh_nblck = 1;
  options_.mh_drop = burn_in / total_steps;
  options_.nodiagnostic = true;
  options_.mh_tune_jscale.status = false;
  options_.posterior_sampler_options.posterior_sampling_method = 'random_walk_metropolis_hastings';
  rng(seed, 'twister');
  metropolis_dir = fullfile(M_.dname, 'metropolis');
  if exist(metropolis_dir, 'dir')
    rmdir(metropolis_dir, 's');
  end
  dynare_estimation({}, M_.dname);
  samples = GetAllPosteriorDraws(options_, M_.dname, M_.fname, 'all');
  record = load_last_mh_history_file(metropolis_dir, M_.fname);
  accept_rate = record.AcceptanceRatio(1);
end
