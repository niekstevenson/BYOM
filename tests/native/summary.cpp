#include <byom/design.hpp>
#include <byom/summary.hpp>
#include <iostream>

using namespace byom;
namespace {
void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
DataColumn categorical(std::vector<std::string> values) {
    DataColumn result;
    result.categorical = true;
    result.values = std::move(values);
    return result;
}
Model factorial() {
    DataFrame data;
    std::vector<std::string> a, b, participant, item;
    for (int p = 0; p < 2; ++p)
        for (int x = 0; x < 2; ++x)
            for (int y = 0; y < 2; ++y) {
                a.push_back("a" + std::to_string(x));
                b.push_back("b" + std::to_string(y));
                participant.push_back("p" + std::to_string(p));
                item.push_back("i" + std::to_string(2 * p + y));
            }
    data.rows = a.size();
    data.columns = {{"A", categorical(a)},
                    {"B", categorical(b)},
                    {"participant", categorical(participant)},
                    {"item", categorical(item)}};
    std::vector<Factor> factors;
    for (int r = 0; r < data.rows; ++r)
        factors.push_back({"row" + std::to_string(r), 0, r, 1});
    return compile_formula({{"y", "~ A * B + (1 + B | participant) + (1 | item)"}}, data, factors);
}
} // namespace

int main() {
    Model model = factorial();
    auto individuals = summary_plan(model, std::nullopt, DrawSelection::Individual);
    check(!individuals.marginal && individuals.profiles.size() == 1 &&
              individuals.profiles[0].cells.size() == 8,
          "individual NULL summary changed original rows");
    auto rows = summary_plan(model, std::nullopt, DrawSelection::Covariance);
    check(rows.profiles.size() == 2 && rows.profiles[0].name == "participant" &&
              rows.profiles[1].name == "item",
          "default dispersion did not identify both populations");
    check(rows.profiles[0].terms == std::vector<int>{0} &&
              rows.profiles[1].terms == std::vector<int>{1},
          "population profile selected the wrong random terms");
    for (const auto &profile : rows.profiles) {
        check(profile.cells.size() == 4, "population conditions repeated observed individuals");
        for (const auto &cell : profile.cells)
            check(cell.rows.size() == 1 && cell.weights[0] == 1 &&
                      cell.name.find("participant") == std::string::npos,
                  "default conditions retained group labels or duplicate geometry");
    }
    individuals = summary_plan(model, "A | participant", DrawSelection::Individual);
    check(individuals.profiles.size() == 2, "individual summaries lost fitted identities");
    for (const auto &profile : individuals.profiles)
        check(profile.cells.size() == 2 && profile.cells[0].rows.size() == 2,
              "individual participant profile lost conditions");
    check(summary_plan(model, "A", DrawSelection::Individual).profiles.size() == 4,
          "plain individual formula dropped grouping identities");

    for (auto selection :
         {DrawSelection::Variance, DrawSelection::Covariance, DrawSelection::Correlation}) {
        auto population = summary_plan(model, "A", selection);
        check(population.profiles.size() == 2 && population.profiles[0].name == "participant" &&
                  population.profiles[1].name == "item",
              "population groups were not selected automatically");
        auto selected = summary_plan(model, "A | item", selection);
        check(selected.profiles.size() == 1 && selected.profiles[0].name == "item" &&
                  selected.profiles[0].terms == std::vector<int>{1},
              "group selector did not select exactly one family");
    }
    auto repeated_group =
        compile_formula({{"y", "~ A * B + (1 | participant) + (0 + B | participant)"}},
                        model.design_data, model.factors);
    auto same_group = summary_plan(repeated_group, "A", DrawSelection::Covariance);
    check(same_group.profiles.size() == 1 &&
              same_group.profiles[0].terms == std::vector<int>({0, 1}),
          "terms on the same grouping were split into separate populations");
    auto composite_group =
        compile_formula({{"y", "~ A + (1 | participant:item)"}}, model.design_data, model.factors);
    auto composite =
        summary_plan(composite_group, "A | participant:item", DrawSelection::Covariance);
    check(composite.profiles.size() == 1 && composite.profiles[0].name == "participant:item",
          "a composite grouping tuple was not selectable");

    Model heterogeneous = model;
    heterogeneous.terms[0].design[4] *= 1.000000000001;
    check(summary_plan(heterogeneous, std::nullopt, DrawSelection::Variance)
                  .profiles[0]
                  .cells.size() == 5,
          "distinct numerical design conditions were merged");
    for (const auto &query : {"A | B", "A | participant:item"}) {
        bool rejected = false;
        try {
            summary_plan(model, query, DrawSelection::Variance);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "population selector accepted an undeclared grouping tuple");
    }
    bool rejected = false;
    try {
        summary_plan(model, "A | participant", DrawSelection::Mean);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "a population mean accepted a grouping selector");
    std::cout << "population families, compact conditions and individual summaries passed\n";
}
