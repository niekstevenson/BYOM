# Native pointers and function environments belong to the current R session.
# The graph includes target_id for settings kept inside native providers.
.study_model_id <- function(model) {
  code <- function(f) if (is.function(f)) deparse1(body(f))
  reports <- lapply(model$reports, function(g) {
    g$mapping <- code(g$mapping)
    g
  })
  providers <- lapply(model$likelihoods, function(p) list(p$observations, code(p$rebuild)))
  rlang::hash(list(model$graph, reports, providers, code(model$simulator)))
}

# Publish each file by renaming it on the same filesystem. The summary is
# written last, so its presence marks a completed replication.
.write_study <- function(x, path) {
  tmp <- tempfile(tmpdir = dirname(path))
  on.exit(unlink(tmp))
  saveRDS(x, tmp, compress = FALSE)
  if (!file.rename(tmp, path)) stop("Could not save ", path)
}

.study_files <- function(folder, n, model, truth, sbc, seed, settings, selection,
                         scale, formula, parameters, level, save_fits) {
  if (!is.character(folder) || length(folder) != 1L || is.na(folder) || !nzchar(folder))
    stop("Supply a directory path for samples_folder")
  if (!is.logical(save_fits) || length(save_fits) != 1L || is.na(save_fits))
    stop("save_fits must be TRUE or FALSE")
  if (inherits(truth, c("byom_prior", "byom_fit")))
    truth <- list(posterior = inherits(truth, "byom_fit"),
                  draws = truth$draws[c("fixed", "effects", "covariance_coordinates")])
  defaults <- cpp_sampler_defaults()
  settings <- utils::modifyList(defaults, settings, keep.null = TRUE)
  settings[c("progress", "cores", "seed", "store_predictors", "checkpoint_every", "resume", "study")] <- NULL
  study <- list(model = .study_model_id(model), truth = rlang::hash(truth),
                sbc = sbc, seed = seed, rng = RNGkind(), sampling = settings,
                selection = selection, scale = scale, formula = deparse1(formula),
                parameters = parameters, level = level, save_fits = save_fits)
  path <- file.path(folder, "study.rds")
  if (file.exists(path)) {
    if (!isTRUE(all.equal(readRDS(path), study, tolerance = 0)))
      stop("This folder belongs to a different study. Use the same settings or a new samples_folder.")
  } else {
    if (length(list.files(folder))) stop("Choose an empty samples_folder for a new study")
    if (!dir.exists(folder) && !dir.create(folder, recursive = TRUE))
      stop("Could not create ", folder)
    .write_study(study, path)
  }
  fits <- file.path(folder, "fits")
  if (save_fits && !dir.exists(fits) && !dir.create(fits)) stop("Could not create ", fits)
  files <- sprintf("%06d.rds", seq_len(n))
  list(summary = file.path(folder, files), fit = file.path(fits, files))
}

# A deserialized pointer must be reconstructed from this replication, including
# any simulated trials used for history but omitted from the likelihood.
.replication_rebuild <- function(rebuild, data) {
  force(rebuild)
  force(data)
  function() rebuild(data)
}

# Rebuild providers from the saved responses without drawing or fitting again.
read_replication <- function(model, samples_folder, simulation) {
  i <- .replicate_count(simulation, "simulation")
  study <- readRDS(file.path(samples_folder, "study.rds"))
  if (!identical(study$model, .study_model_id(model))) stop("Supply the model used for this study")
  file <- sprintf("%06d.rds", i)
  path <- file.path(samples_folder, file)
  if (!file.exists(path)) stop("Replication ", i, " has not completed")
  result <- readRDS(path)
  if (!study$save_fits) return(result)
  saved <- readRDS(file.path(samples_folder, "fits", file))
  truth <- .prior_draws(model, saved$truth)
  rebuild <- .replication_design(model, mapped = TRUE, retain = TRUE)
  refit <- rebuild(truth, saved$data)
  truth$reports <- refit$reports
  fit <- .byom_fit(saved$fit, refit, study$sampling)
  c(result, list(truth = truth, data = saved$data, fit = fit))
}
