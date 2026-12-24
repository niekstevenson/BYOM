# Navigation and source symbols only. The reference text lives in man/.
branches <- list(
  Models = "byom_model coefficient_model byom_graph mixed design_matrix design_formulas design_matrices derive likelihood_groups likelihood_rows native_likelihood",
  Priors = "prior_template prior coefficient huang_wand lkj covariance_model normal half_normal half_t",
  Sampling = "sample_mcmc sample_prior predict recovery sbc read_replication diagnostics plot_chains",
  Parameters = "draws coefficient_draws covariance_parameters plot_posterior",
  Evidence = "bridge_sampling hypothesis",
  Comparison = "assess compare model_average")

stages <- list(
  mixed = c(
    "Resolve grouped formulas" = "design_formulas .mixed_formulas .inherit_formulas",
    "Build the design" = ".mixed_matrices .regress_columns .mixed_graph summary.byom_model"),
  likelihood_groups = c("Identify levels" = ".level_id .group_columns"),
  design_matrix = c(
    "R formula processing" = "design_matrix"),
  design_matrices = c("Shared designs" = "design_formulas .model_matrix"),
  derive = c("Parameter expressions" = "design_formulas byom_r::read_expressions"),
  native_likelihood = c(
    "Provider interface" = "byom::Likelihood normal_likelihood_pointer",
    "Factor scoring" = "Scorer::prepare Scorer::score Scorer::changed_panel",
    "Observation mapping" = "mapping_api MappingPlan::compile MappingPlan::evaluate_into MappingPlan::evaluate_row MappingPlan::advance_row"),
  byom_model = c(
    "Compile formulas" = "design_formulas .projections .check_provider cpp_compile_formula compile_formula expand_design",
    "Compile the graph" = "Model::compile Model::predictors",
    "Inspect the model" = "print.byom_model"),
  coefficient_model = c(
    "Identify conditions" = ".reporting_design design_formulas",
    "Compile both graphs" = "cpp_coefficient_model compile_coefficient_model coefficient_report",
    "Native observation mapping" = "coefficient_mapping mapping_api MappingPlan::compile MappingPlan::evaluate_into",
    "Sequential mapping" = "MappingPlan::evaluate_row MappingPlan::advance_row",
    "Inspect the model" = "print.byom_model"),
  byom_graph = c(
    "Identify conditions" = ".reporting_design design_formulas",
    "Explicit graph" = ".check_provider cpp_compile_graph Model::compile Model::predictors",
    "Inspect the model" = "print.byom_model"),
  prior_template = c(
    "Read the design" = ".prior_layout cpp_prior_design .effect_contrast .prior_basis",
    "Print the template" = "print.byom_prior_template"),
  prior = c(
    "Match prior summaries" = ".prior_target .calibrate_prior .link_moments cpp_probit_moments",
    "Set fixed priors" = ".set_fixed_prior"),
  coefficient = c("Coefficient prior" = ".calibrate_prior"),
  huang_wand = c(
    "Scale prior" = "half_t .set_covariance",
    "Covariance draws" = "hw_prior_factor hw_conditional_factor"),
  lkj = c(
    "Scale and correlation priors" = "half_normal half_t .set_covariance",
    "Covariance update" = "Covariance::lkj_update"),
  covariance_model = c(
    "Define the matrix" = ".covariance_spec CovarianceModel::compile",
    "Evaluate and update" = "CovarianceModel::evaluate CovarianceModel::factor CovarianceModel::update"),
  normal = c(
    "Parameter prior" = ".covariance_spec"),
  half_normal = c(
    "Standard deviation prior" = "lkj .covariance_spec"),
  half_t = c(
    "Standard deviation prior" = "half_normal lkj .covariance_spec"),
  sample_mcmc = c(
    "Construction" = "cpp_sample byom::sample_mcmc initialize gradient_starts population_sweep PopulationStability::observe fit_quadratic reduce_population",
    "Warmup" = "GuideController::update LocalController::update warmup_stable update_epoch_tuning",
    "Adaptation" = "Sampler::review_training MapTraining::max_rhat MapTraining::review MapTraining::refit LocalTransport::LocalTransport learn_direction",
    "Calibration" = "Sampler::calibrate calibrate_population_axes train_gradients calibrate_local_hmc calibrate_transport calibrate_joint_hmc",
    "Proposal refinement" = "review_proposals refit_local_hmc refit_transport Sampler::freeze",
    "Sampling sweeps" = "Sampler::advance transition LevelExecutor::update collapsed_update gibbs_sweeps hamiltonian_transport coordinate_transport local_hmc_sweep Sampler::finish_sweep",
    "Difficult posteriors" = "discover_modes move_modes ReplicaExchange::calibrate ReplicaExchange::step joint_hmc move_transport",
    "Stopping and continuation" = "PosteriorMeans::add check_sampling Checkpoint::save Checkpoint::load print.byom_fit"),
  sample_prior = c(
    "Prior simulation" = ".model_graph cpp_prior byom::sample_prior hw_prior_factor",
    "Inspect prior draws" = "print.byom_prior"),
  predict = c(
    "Select joint draws" = "predict.byom_fit predict.byom_prior .regenerate_terms",
    "Simulate observations" = "cpp_predict FactorDesigns::inputs normal_simulator",
    "Average predictions" = "predict.byom_average"),
  recovery = c(
    "Generating values" = ".generating_values .generating_draw sample_prior",
    "Simulate and refit" = ".replications .replication_design predict.byom_prior .sample_refits cpp_sample_refits",
    "Recovery summaries" = ".study_quantities .recovery_stats summary.byom_recovery print.byom_recovery plot.byom_recovery"),
  sbc = c(
    "Simulate under the prior" = ".replications .generating_draw .replication_design",
    "Refit and rank" = ".sample_refits cpp_sample_refits .recovery_stats .sbc_rank",
    "Check calibration" = "summary.byom_recovery plot.byom_recovery cpp_sbc_lower"),
  read_replication = c(
    "Save and resume" = ".study_files .write_study",
    "Reopen a fit" = "read_replication .replication_design .byom_fit"),
  diagnostics = c(
    "Split-chain diagnostics" = ".diagnostic_arrays cpp_diagnostics sampling_diagnostics covariance_diagnostics split_rhat ess",
    "Automatic stopping" = "check_sampling"),
  plot_chains = c(
    "Traces by chain" = "plot_chains.byom_fit .plot_draws .plot_page .plot_index .draw_labels"),
  plot_posterior = c(
    "Select draws" = "plot_posterior.byom_fit .plot_draws .plot_page .plot_index .draw_labels",
    "Estimate densities" = ".density_bounds .density_panel .plot_density"),
  draws = c(
    "Regenerate random effects" = ".regenerated_draws cpp_new_effects",
    "Parameter mapping" = ".extract_draws cpp_draws combined_layout grouping_profiles DrawQuery::coefficient_values summary_plan DrawQuery::evaluate",
    "Population moments" = "gaussian_mean gaussian_covariance",
    "Model averages" = ".average_draws"),
  coefficient_draws = c(
    "Combined coefficients" = ".regenerated_draws cpp_new_effects cpp_draws combine_blocks"),
  covariance_parameters = c(
    "Custom covariance parameters" = "cpp_covariance_parameters CovarianceModel::evaluate"),
  bridge_sampling = c(
    "Fit a bridge" = "bridge_sampling.byom_fit cpp_bridge warp_bridge select_representation CollapsedPrior::evaluate bridge_detail::fit_warp",
    "Annealed bridge" = "path_bridge BatchLikelihood::factors",
    "Estimate the integral" = "BatchLikelihood::evaluate bridge_detail::estimate_bridge solve",
    "Inspect or reuse" = "print.byom_bridge .bridge_check"),
  hypothesis = c(
    "Define a contrast" = ".formula_contrast .effect_contrast .hypothesis_means .hypothesis_mean_design cpp_hypothesis_design",
    "Calculate densities" = ".hypothesis_coordinate .hypothesis_affine cpp_hypothesis_normal .hypothesis_log_density",
    "Random coefficient tests" = ".hypothesis_covariance .covariance_log_prior cpp_hypothesis_covariance .covariance_log_spline",
    "Read the result" = ".hypothesis_result print.byom_hypothesis"),
  assess = c(
    "Holdout units" = "assess.byom_fit .assessment_observations .assessment_target .assessment_key .assessment_units .assessment_plan",
    "Likelihood scoring" = ".assessment_draws .assessment_call cpp_assessment_scores score_group integration",
    "PSIS-LOO and WAIC" = "cpp_loo .assessment_loo cpp_assessment_moments .assessment_waic .assessment_estimates",
    "K-fold, LFO and reloo" = ".assessment_splits .assessment_refit_settings .assessment_refit_model cpp_assessment_mask .assessment_refits cpp_sample_refits .assessment_refit_diagnostics .log_mean_exp",
    "Whole-dataset evidence" = "bridge_sampling.byom_fit .bridge_check",
    "Inspect the result" = "summary.byom_assessment print.byom_assessment plot.byom_assessment"),
  compare = c(
    "Align assessments" = ".assessment_target assess.byom_fit",
    "Scores and uncertainty" = "summary.byom_comparison .comparison_se",
    "Display differences" = "print.byom_comparison plot.byom_comparison"),
  model_average = c(
    "Averaging weights" = "print.byom_average",
    "Bayesian model averaging" = ".bridge_check bridge_sampling.byom_fit",
    "Common quantities and predictions" = ".average_draws predict.byom_average"))

# Parse definitions without loading BYOM or evaluating the argument defaults.
r_sources <- function() {
  result <- list()
  for (path in setdiff(list.files("R", "\\.R$", full.names = TRUE), "R/RcppExports.R")) {
    expr <- parse(path, keep.source = TRUE)
    for (i in seq_along(expr)) {
      x <- expr[[i]]
      if (!is.call(x) || !identical(x[[1]], as.name("<-")) ||
          !is.call(x[[3]]) || !identical(x[[3]][[1]], as.name("function"))) next
      values <- vapply(as.list(x[[3]][[2]]), deparse1, "")
      result[[as.character(x[[2]])]] <- list(
        file = path, line = attr(expr, "srcref")[[i]][1],
        args = as.list(values))
    }
  }
  result
}

# Index top-level definitions, skipping forward declarations and generated wrappers.
native_sources <- function(r_names) {
  result <- list()
  files <- c(list.files("src", "\\.cpp$", full.names = TRUE),
             "inst/examples/normal_likelihood.cpp", "inst/include/byom/mapping_api.hpp",
             "inst/include/byom/core.hpp")
  for (path in setdiff(files, "src/RcppExports.cpp")) {
    lines <- readLines(path, warn = FALSE)
    pattern <- "^([[:alnum:]_:<>*& ,]+ +)?[&*]?([[:alnum:]_:]+)\\s*\\("
    for (i in grep(pattern, lines)) {
      if (grepl("^\\s|;\\s*$|::[[:alnum:]_]+\\(\\) *:", lines[i])) next
      key <- sub(paste0(pattern, ".*"), "\\2", lines[i])
      if (key %in% r_names) key <- paste0("byom::", key)
      if (is.null(result[[key]])) result[[key]] <- list(file = path, line = i)
    }
    if (any(type <- grepl("^struct Likelihood \\{", lines)))
      result[["byom::Likelihood"]] <- list(file = path, line = which(type)[1])
  }
  result
}

build_map <- function() {
  cwd <- setwd("..")
  on.exit(setwd(cwd))
  pkg <- read.dcf("DESCRIPTION")[1, ]
  ns <- parseNamespaceFile(basename(getwd()), dirname(getwd()))
  methods <- paste(ns$S3methods[, 1], ns$S3methods[, 2], sep = ".")
  functions <- r_sources()
  native <- native_sources(names(functions))
  definitions <- c(functions, native)
  groups <- lapply(stages, function(x) lapply(strsplit(x, " "), I))
  symbols <- unique(c(ns$exports, methods, unlist(groups, use.names = FALSE)))
  missing <- setdiff(symbols, names(definitions))
  if (length(missing)) stop("Missing source definitions: ", paste(missing, collapse = ", "))

  # Use R's renderer for the same equations, macros, cross-references and examples as ?topic.
  pages <- tools::Rd_db(dir = ".", stages = c("build", "install", "render"))
  aliases <- lapply(pages, function(rd) {
    items <- Filter(function(x) attr(x, "Rd_tag") == "\\alias", rd)
    vapply(items, as.character, "")
  })
  topics <- unlist(aliases, use.names = FALSE)
  undocumented <- setdiff(ns$exports, topics)
  if (length(undocumented)) stop("Missing R help for ", paste(undocumented, collapse = ", "))
  links <- stats::setNames(paste0("../../", pkg["Package"], "/html/", topics, ".html"), topics)
  tmp <- tempfile()
  on.exit(unlink(tmp), add = TRUE)
  for (i in seq_along(pages)) {
    tools::Rd2HTML(pages[[i]], out = tmp, package = pkg["Package"], Links = links,
                   Links2 = character(), standalone = FALSE, texmath = "html", toc = FALSE)
    cat('<template class="help" data-topics="', paste(aliases[[i]], collapse = " "),
        '">\n', sep = "")
    cat(readLines(tmp, encoding = "UTF-8"), sep = "\n")
    cat('</template>\n')
  }
  # predict is the stats generic. Show its fitted-model method in the tree.
  definitions$predict <- definitions$predict.byom_fit
  data <- list(version = unname(pkg["Version"]), exports = I(c(ns$exports, "predict")),
               methods = I(methods),
               branches = branches, groups = groups, refs = definitions[c(symbols, "predict")])
  cat('<script id="index" type="application/json">',
      jsonlite::toJSON(data, auto_unbox = TRUE), '</script>\n', sep = "")
}

build_map()
