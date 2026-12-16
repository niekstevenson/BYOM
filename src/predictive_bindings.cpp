#include "r_api.hpp"
#include <byom/api.hpp>
#include <byom/parallel.hpp>
#include <tbb/global_control.h>

using namespace Rcpp;
using namespace byom_r;
using namespace byom;

namespace {
// Regenerate each selected term once per joint draw, shared by every factor.
template<class Index>
void regenerate_effects(const Model& model, const DrawArray& covariance, IntegerVector selected,
                        uint64_t seed, R_xlen_t count, Index index, double* effects) {
    const R_xlen_t stride = R_xlen_t(covariance.chains) * covariance.iterations;
    for (int id : selected) {
        if (id < 1 || id > int(model.terms.size())) stop("Unknown random term");
        const auto& term = model.terms[id - 1];
        std::seed_seq sequence{uint32_t(seed), uint32_t(seed >> 32), uint32_t(id - 1)};
        RNG rng(sequence);
        Vec packed(term.covariance_dimension());
        for (R_xlen_t i = 0; i < count; ++i) {
            if (i % 256 == 0) checkUserInterrupt();
            const auto draw = index(i);
            for (int j = 0; j < packed.size(); ++j)
                packed[j] = covariance.values[draw + stride * (term.covariance_offset + j)];
            Mat factor = term.covariance.factor(packed);
            for (int g = 0; g < term.levels(); ++g) {
                Vec value = factor * normal_vector(rng, term.dimension());
                for (int j = 0; j < value.size(); ++j)
                    effects[i + count * (term.effect_offset + g * term.dimension() + j)] = value[j];
            }
        }
    }
}

Mat joint_draws(const Model& model, List draws, IntegerVector indices, IntegerVector selected,
                uint64_t seed) {
    DrawArray fixed(draws["fixed"], model.fixed_dimension);
    const R_xlen_t stride = R_xlen_t(fixed.chains) * fixed.iterations;
    const int n = indices.size();
    for (int i : indices) if (i < 1 || i > stride) stop("Invalid predictive draw index");
    auto index = [&](R_xlen_t i) { return indices[i] - 1; };
    Mat packed(n, model.fixed_dimension + model.effect_dimension);
    auto copy = [&](const DrawArray& x, int start, int width) {
        if (x.chains != fixed.chains || x.iterations != fixed.iterations)
            stop("Joint draw arrays have different dimensions");
        for (int j = 0; j < width; ++j)
            for (int i = 0; i < n; ++i)
                packed(i, start + j) = x.values[index(i) + stride * j];
    };
    copy(fixed, 0, model.fixed_dimension);
    if (selected.size() < int(model.terms.size())) {
        if (!Rf_xlength(draws["effects"])) stop("Prediction needs random effects. Use sample_prior(effects = TRUE).");
        copy(DrawArray(draws["effects"], model.effect_dimension), model.fixed_dimension, model.effect_dimension);
    }
    if (selected.size()) {
        DrawArray cov(draws["covariance_coordinates"], model.covariance_dimension);
        if (cov.chains != fixed.chains || cov.iterations != fixed.iterations)
            stop("Joint draw arrays have different dimensions");
        regenerate_effects(model, cov, selected, seed, n, index, packed.col(model.fixed_dimension).data());
    }
    return packed;
}
}

// [[Rcpp::export]]
Rcpp::NumericVector cpp_new_effects(Rcpp::List graph, Rcpp::NumericVector covariance,
                                   Rcpp::Nullable<Rcpp::NumericVector> effects,
                                   Rcpp::IntegerVector selected, double seed) {
    auto model = model_value(graph, ModelUse::Coefficients);
    DrawArray cov(covariance, model.covariance_dimension);
    const R_xlen_t n = R_xlen_t(cov.chains) * cov.iterations;
    NumericVector out;
    if (selected.size() == int(model.terms.size())) {
        out = NumericVector(no_init(n * model.effect_dimension));
    } else {
        if (effects.isNull()) stop("Retaining groups requires their fitted effect draws");
        DrawArray original(effects.get(), model.effect_dimension);
        if (original.chains != cov.chains || original.iterations != cov.iterations)
            stop("Retaining groups requires their fitted effect draws");
        out = clone(original.values);
    }
    regenerate_effects(model, cov, selected, checked_seed(seed), n, [](R_xlen_t i) { return i; }, out.begin());
    out.attr("dim") = IntegerVector::create(cov.chains, cov.iterations, model.effect_dimension);
    out.attr("dimnames") = List::create(R_NilValue, R_NilValue, effect_names(model));
    return out;
}

// [[Rcpp::export]]
Rcpp::List cpp_predict(Rcpp::List graph, Rcpp::List pointers, Rcpp::List draws,
                       Rcpp::IntegerVector indices, Rcpp::IntegerVector selected,
                       double seed, int cores) {
    if (cores < 1) stop("cores must be positive");
    std::vector<const Simulator*> providers;
    std::vector<std::string> names;
    for (SEXP p : pointers) {
        if (TYPEOF(p) != EXTPTRSXP || R_ExternalPtrTag(p) != Rf_install(simulator_pointer_tag))
            stop("Supply a native BYOM simulator");
        auto* sim = static_cast<Simulator*>(R_ExternalPtrAddr(p));
        if (!sim) stop("Recreate the native simulator and pass it to predict()");
        if (!sim->simulate || sim->outcomes.empty()) stop("Simulator needs a callback and outcome names");
        providers.push_back(sim);
        for (const auto& name : sim->outcomes) {
            if (name.empty() || name == "postn" || name == ".factor" || name == ".data_index" ||
                name == ".observation" || name == ".model" ||
                std::count(sim->outcomes.begin(), sim->outcomes.end(), name) != 1)
                stop("Simulator outcomes must have distinct, non-reserved names");
            if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
        }
    }
    auto model = model_value(graph);
    const int F = model.factor_count(), n = indices.size();
    if (n < 1) stop("Prediction needs at least one draw");
    std::vector<int> offsets(F + 1);
    for (int f = 0; f < F; ++f) {
        const auto& factor = model.factors[f];
        if (factor.evaluator >= int(providers.size())) stop("Supply one simulator per likelihood provider");
        const auto& counts = providers[factor.evaluator]->observations;
        if (!counts.empty() && factor.data_index >= int(counts.size())) stop("Missing simulator observation count");
        const int rows = counts.empty() ? factor.observations : counts[factor.data_index];
        if (rows < 1 || rows > INT_MAX / n - offsets[f]) stop("Invalid predictive dataset size");
        offsets[f + 1] = offsets[f] + rows;
    }
    const auto random_seed = checked_seed(seed);
    const Mat packed = joint_draws(model, draws, indices, selected, random_seed);
    const FactorDesigns designs(model);
    const int rows = offsets.back();
    List output;
    for (const auto& name : names) output[name] = NumericVector(rows * n, NA_REAL);
    std::vector<std::vector<double*>> columns(providers.size());
    for (size_t i = 0; i < providers.size(); ++i)
        for (const auto& name : providers[i]->outcomes)
            columns[i].push_back(REAL(output[name]));

    // Each batch owns a disjoint slice of the output and its own random stream.
    constexpr int batch = 64;
    const int chunks = 1 + (n - 1) / batch, tasks = F * chunks;
    cores = std::min(cores, tasks);
    tbb::global_control pool(tbb::global_control::max_allowed_parallelism, cores);
    std::atomic<int> next{0};
    parallel_for(cores, cores, [&](int) {
        FactorDesigns::Scratch scratch;
        for (int task = next.fetch_add(1); task < tasks; task = next.fetch_add(1)) {
            const int f = task % F, start = task / F * batch;
            const auto& factor = model.factors[f];
            const auto& input = designs.inputs(f, packed.middleRows(start, std::min(n - start, batch)), scratch);
            const Simulation output{offsets[f + 1] - offsets[f], columns[factor.evaluator],
                                    offsets[f] + start * rows, rows};
            RNG rng((random_seed << 32) | uint32_t(task));
            providers[factor.evaluator]->simulate(factor.data_index, input, rng, output);
        }
    });
    checkUserInterrupt();
    output.attr("offsets") = wrap(offsets);
    return output;
}

// Simultaneous binomial limits for uniform ranks (Säilynoja et al., 2022).
// By symmetry the upper count at i is n - lower[k-i].
// [[Rcpp::export]]
Rcpp::IntegerVector cpp_sbc_lower(int n, double level) {
    const int k = std::clamp(n, 2, 1000);
    // Conditional on a total of n, independent Poisson bin counts have the
    // required multinomial law. Every grid step uses the same convolution.
    const double mean = double(n) / k;
    constexpr double tail_mass = 1e-18;
    const int first = R::qpois(tail_mass, mean, true, false);
    const int last = R::qpois(tail_mass, mean, false, false);
    Vec mass(last - first + 1);
    for (int d = first; d <= last; ++d) mass[d - first] = R::dpois(d, mean, false);

    // Keep only paths that stay inside the proposed limits at every step.
    const double target = level * R::dpois(n, n, false);
    Vec prob(n + 1), next(n + 1);
    IntegerVector lower(k + 1), best(k + 1);
    lower[k] = best[k] = n;
    double left = 0, right = (1 - level) / 2;
    while (right - left > (1 - level) * 1e-6) {
        const double tail = (left + right) / 2;
        for (int i = 1; i < k; ++i)
            lower[i] = R::qbinom(tail, n, double(i) / k, true, false);
        prob[0] = 1;
        for (int i = 1; i <= k; ++i) {
            const int lo = lower[i], hi = n - lower[k - i];
            next.segment(lo, hi - lo + 1).setZero();
            for (int d = first; d <= last; ++d) {
                const int a = std::max(lo, lower[i - 1] + d);
                const int b = std::min(hi, n - lower[k - i + 1] + d);
                if (a <= b)
                    next.segment(a, b - a + 1) += mass[d - first] * prob.segment(a - d, b - a + 1);
            }
            prob.swap(next);
        }
        if (prob[n] >= target) {
            left = tail;
            std::copy(lower.begin(), lower.end(), best.begin());
        } else right = tail;
    }
    return best;
}
