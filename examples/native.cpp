// Build from this directory with CMake, then run byom_native_example.
// The model, formula compilation, likelihood, and sampler are all native C++.
#include <byom/design.hpp>
#include <byom/sampler.hpp>
#include <iostream>

int main() {
    using namespace byom;
    constexpr int participants = 8, items = 4, n = participants * items;
    DataFrame data;
    data.rows = n;
    DataColumn participant, item, x;
    participant.categorical = item.categorical = true;
    x.numeric.resize(n);
    Vec observed(n);
    std::vector<Factor> factors;
    for (int p = 0; p < participants; ++p)
        for (int i = 0; i < items; ++i) {
            int f = p * items + i;
            participant.values.push_back(std::to_string(p));
            item.values.push_back(std::to_string(i));
            x.numeric[f] = (i - 1.5) / 1.5;
            observed[f] = 0.8 + 0.5 * x.numeric[f] + 0.3 * std::sin(p) + 0.2 * std::cos(i + p);
            factors.push_back({"cell" + std::to_string(f), 0, f, 1});
        }
    data.columns = {{"participant", participant}, {"item", item}, {"x", x}};
    FormulaOptions prior;
    prior.fixed_prior_scale = 2;
    auto model = compile_formula(
        {{"mean", "~ x + (1 + x | participant) + (1 | item)"}}, data, factors, prior);
    model.target_id = "native-crossed-normal-example-v1";
    Likelihood likelihood{[observed](int data_index, const Mat& rows) {
        constexpr double sd = 0.25;
        return (-0.5 * ((rows.col(0).array() - observed[data_index]) / sd).square()
                - std::log(sd) - 0.5 * std::log(2 * pi)).matrix().eval();
    }, {}};
    Scorer scorer(model, {likelihood});
    SamplerOptions options;
    options.iterations = 200;
    options.warmup = 100;
    options.adapt = 100;
    options.refit_every = 25;
    options.chains = 4;
    options.cores = 8;
    options.seed = 51;
    auto run = sample_mcmc(model, scorer, options);
    Vec mean = Vec::Zero(model.fixed_dimension);
    for (const auto& draw : run.draws.fixed) mean += draw.colwise().mean().transpose();
    mean /= run.draws.fixed.size();
    std::cout << "Fixed posterior mean: " << mean.transpose()
              << "\nLikelihood rows: " << run.cost.factor_rows
              << "\nMean rows per same-factor callback: " << run.cost.mean_batch() << "\n";
}
