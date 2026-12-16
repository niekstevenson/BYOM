#include "fixture.hpp"
#include <byom/sampler.hpp>
#include <byom/diagnostics.hpp>
#include <iomanip>
#include <iostream>

using namespace byom;
using Families = std::map<std::string, std::vector<Mat>>;
static void cost_json(std::ostream& out, const Cost& cost) {
    out << "{\"factor_rows\":" << cost.factor_rows << ",\"observation_rows\":" << cost.observation_rows
        << ",\"physical_callbacks\":" << cost.physical_callbacks << ",\"callback_seconds\":" << cost.callback_seconds
        << ",\"mean_rows_per_same_factor_call\":" << cost.mean_batch()
        << ",\"same_factor_grouped_fraction\":" << cost.grouped_fraction() << "}";
}
static void family_json(std::ostream& out, const std::vector<Mat>& draws, uint64_t rows) {
    Vec ess;
    const Vec rhat = rank_rhat(draws, 1, &ess);
    out << "{\"minimum_bulk_ess\":" << ess.minCoeff() << ",\"maximum_rank_rhat\":" << rhat.maxCoeff()
        << ",\"minimum_ess_per_million_rows\":" << 1e6 * ess.minCoeff() / rows << "}";
}
static Families features(const Model& model, const SamplerRun& run) {
    Families out;
    const int d = model.response_count(), sites = model.factor_count(), C = run.state.chains();
    const int pairs = d * (d - 1) / 2;
    const bool unary = model.terms.size() == 1 && model.terms.front().dimension() == d;
    for (std::size_t t = 0; t < run.draws.fixed.size(); ++t) {
        State state;
        state.fixed = run.draws.fixed[t]; state.effects = run.draws.effects[t];
        state.covariance_coordinates = run.draws.covariance_coordinates[t]; state.loglik = run.draws.loglik[t];
        auto predictors = model.predictors(state.fixed, state.effects);
        Mat local(C, sites * d), native(C, model.fixed_dimension + model.covariance_dimension);
        for (int f = 0; f < sites; ++f) local.middleCols(f * d, d) = predictors[f];
        native << state.fixed, state.covariance_coordinates;
        Mat components = density_components(model, state), density(C, 4);
        density.col(0) = components.col(0) + components.col(2);
        density.col(1) = components.col(1); density.col(2) = components.col(3);
        density.col(3) = components.rowwise().sum();
        out["native"].push_back(native); out["density"].push_back(density);
        out["individual"].push_back(local);
        if (!unary) {
            for (const auto& block : model.fixed)
                out["fixed:" + block.name].push_back(state.fixed.middleCols(block.offset, block.dimension()));
            for (const auto& term : model.terms) {
                out["effects:" + term.name].push_back(state.effects.middleCols(term.effect_offset, term.levels() * term.dimension()));
                out["log_scales:" + term.name].push_back(state.covariance_coordinates.middleCols(term.covariance_offset, term.dimension()));
                Mat correlations(C, term.dimension() * (term.dimension() - 1) / 2);
                for (int c = 0; c < C; ++c) {
                    Mat L = unpack_covariance(state.covariance_coordinates.row(c).segment(term.covariance_offset, term.covariance_dimension()).transpose(), term.dimension());
                    Mat covariance = L * L.transpose();
                    int k = 0;
                    for (int i = 1; i < term.dimension(); ++i) for (int j = 0; j < i; ++j)
                        correlations(c, k++) = covariance(i, j) / std::sqrt(covariance(i, i) * covariance(j, j));
                }
                if (correlations.cols()) out["correlations:" + term.name].push_back(correlations);
            }
            out["factor_log_likelihood"].push_back(state.loglik);
            out["total_log_likelihood"].push_back(state.loglik.rowwise().sum());
            continue;
        }
        Mat reporting(C, 2 * d + 2 * pairs), raw(C, 2 * d + pairs), conditional(C, d);
        Mat scales(C, d), correlations(C, pairs);
        const auto& prior = model.fixed.front();
        for (int c = 0; c < C; ++c) {
            Mat cholesky = unpack_covariance(state.covariance_coordinates.row(c).transpose(), d);
            Mat covariance = cholesky * cholesky.transpose();
            scales.row(c) = covariance.diagonal().array().sqrt().transpose();
            reporting.row(c).head(d) = state.fixed.row(c);
            reporting.row(c).segment(d, d) = covariance.diagonal().transpose();
            Mat local_values(sites, d);
            for (int f = 0; f < sites; ++f) local_values.row(f) = predictors[f].row(c);
            Vec mean = local_values.colwise().mean();
            Mat centered = local_values.rowwise() - mean.transpose();
            Mat local_covariance = centered.transpose() * centered / (sites - 1);
            raw.row(c).head(d) = mean.transpose();
            raw.row(c).segment(d, d) = local_covariance.diagonal().array().log().transpose();
            Vec local_sum = local_values.colwise().sum();
            Mat system = covariance + sites * prior.prior_covariance;
            conditional.row(c) = (prior.prior_mean + prior.prior_covariance * system.ldlt().solve(local_sum - sites * prior.prior_mean)).transpose();
            int k = 0;
            for (int i = 1; i < d; ++i) for (int j = 0; j < i; ++j) {
                double correlation = covariance(i, j) / (scales(c, i) * scales(c, j));
                reporting(c, 2 * d + k) = covariance(i, j);
                reporting(c, 2 * d + pairs + k) = correlations(c, k) = correlation;
                double local_correlation = local_covariance(i, j) / std::sqrt(local_covariance(i, i) * local_covariance(j, j));
                raw(c, 2 * d + k) = std::atanh(std::max(-.999999, std::min(.999999, local_correlation)));
                ++k;
            }
        }
        out["reporting"].push_back(reporting); out["raw"].push_back(raw); out["conditional"].push_back(conditional);
        out["population_mean"].push_back(state.fixed); out["population_scale"].push_back(scales);
        out["population_correlation"].push_back(correlations); out["random_effects"].push_back(state.effects);
    }
    return out;
}
int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::invalid_argument("usage: byom_benchmark fixture [output-prefix iterations warmup [--summarize]]");
        auto fixture = benchmark::read_fixture(argv[1]);
        auto& model = fixture.model;
        const bool summarize = argc == 6 && std::string(argv[5]) == "--summarize";
        double maximum_error = summarize ? -1 : fixture.check();
        if (!summarize) std::cout << std::setprecision(17) << fixture.name << ": " << model.factor_count() * fixture.probes.rows()
            << " parity rows, maximum absolute log-likelihood error " << maximum_error << std::endl;
        if (argc == 2) return 0;
        if (argc != 5 && !summarize) throw std::invalid_argument("expected output-prefix iterations warmup [--summarize]");
        SamplerOptions options;
        options.rhat.reset(); // Benchmark budgets specify an exact draw count.
        options.iterations = std::stoi(argv[3]); options.warmup = std::stoi(argv[4]); options.seed = 20260924;
        options.chains = 4; options.checkpoint = std::string(argv[2]) + ".checkpoint";
        if (!summarize) {
            std::ofstream parity(std::string(argv[2]) + ".parity.json");
            parity << std::setprecision(17) << "{\"native_rows\":" << model.factor_count() * fixture.probes.rows()
                   << ",\"maximum_absolute_error\":" << maximum_error << "}\n";
        }
        Scorer scorer(model, {fixture.evaluator()});
        SamplerRun run;
        if (summarize) run = load_checkpoint(options.checkpoint);
        else run = sample_mcmc(model, scorer, options, [](Stage stage, int iteration) {
            if (iteration % 500 == 0) std::cout << stage_name(stage) << " " << iteration << std::endl;
        });
        uint64_t compressed_rows = 0;
        for (int f = 0; f < model.factor_count(); ++f) {
            const auto& factor = model.factors[f];
            auto rows = run.factor_cost.at(factor.name).factor_rows;
            compressed_rows += rows * fixture.compressed_trials[f];
        }
        auto families = features(model, run);
        std::ofstream output(std::string(argv[2]) + ".json");
        output << std::setprecision(12) << "{\n\"benchmark\":\"" << fixture.name << "\",\"seed\":" << options.seed
            << ",\"chains\":" << options.chains << ",\"warmup\":" << run.warmup_completed
            << ",\"warmup_limit\":" << options.warmup << ",\"adapt\":" << run.adapt_completed
            << ",\"adapt_limit\":" << options.adapt
            << ",\"iterations\":" << options.iterations << ",\"population_sweeps\":" << run.population_sweeps
            << ",\"wall_seconds\":" << run.wall_seconds
            << ",\"parity_record\":\"" << argv[2] << ".parity.json\"";
        if (!summarize) output << ",\"parity_rows\":" << fixture.probes.rows() * model.factor_count()
                               << ",\"maximum_parity_error\":" << maximum_error;
        output << ",\"compressed_trial_rows\":" << compressed_rows << ",\n\"cost\":";
        cost_json(output, run.cost);
        output << ",\n\"stage_cost\":{";
        bool first = true;
        for (const auto& stage : run.stage_cost) {
            if (!first) output << ','; first = false;
            output << '"' << stage.first << "\":";
            cost_json(output, stage.second);
        }
        output << "},\n\"diagnostics\":{";
        first = true;
        for (const auto& family : families) {
            if (!first) output << ','; first = false;
            output << '"' << family.first << "\":"; family_json(output, family.second, run.cost.factor_rows);
        }
        output << "}\n}\n";
        std::cout << "result " << argv[2] << ".json, factor rows " << run.cost.factor_rows << ", wall seconds " << run.wall_seconds << std::endl;
    } catch (const std::exception& error) { std::cerr << error.what() << std::endl; return 1; }
}
