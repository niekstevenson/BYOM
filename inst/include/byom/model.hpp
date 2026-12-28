#pragma once
#include "data.hpp"
#include "covariance.hpp"
#include "mapping.hpp"
#include <string>
#include <vector>

namespace byom {

// Designs are stored by factor: each matrix is predictors × coefficients.
struct Factor {
    std::string name;
    int evaluator = 0;
    int data_index = 0;
    int observations = 1;
    std::vector<int> columns; // Native callback inputs; empty means all predictor channels.

    const Mat& inputs(const Mat& rows, Mat& selected) const {
        if (columns.empty()) return rows;
        selected.resize(rows.rows(), columns.size());
        for (int j = 0; j < int(columns.size()); ++j) selected.col(j) = rows.col(columns[j]);
        return selected;
    }
};

struct FixedBlock {
    std::string name;
    std::vector<std::string> coefficient_names;
    std::vector<Mat> design;
    Vec prior_mean;
    Mat prior_covariance, prior_cholesky;
    int offset = 0;
    std::vector<int> affected;
    std::string parameter; // Qualifies coefficient names in multi-parameter formulas.
    int dimension() const { return static_cast<int>(coefficient_names.size()); }
};

struct LocalBlock {
    std::vector<int> columns, other;
    std::vector<Mat> design; // Empty for a full block: reuse RandomTerm::design.
    std::vector<std::vector<int>> level_factors;
    int dimension() const { return static_cast<int>(columns.size()); }
};

struct RandomTerm {
    std::string name;
    std::vector<std::string> level_names, coefficient_names;
    std::vector<std::string> grouping_variables; // Reporting key, e.g. {site, participant}.
    IVec membership; // -1 means that this factor is absent from the family.
    std::vector<Mat> design;
    Covariance covariance;
    Mat observed; // Measured coordinates follow latent ones in the joint Gaussian.
    int observed_fixed = -1;
    int effect_offset = 0, covariance_offset = 0;
    std::vector<std::vector<int>> level_factors;
    std::vector<int> affected;
    std::vector<LocalBlock> local_blocks;
    int local_size = 0;
    std::string parameter;
    int dimension() const { return static_cast<int>(coefficient_names.size()); }
    int local_dimension() const { return local_size; }
    int latent_dimension() const { return dimension() - observed.cols(); }
    int levels() const { return static_cast<int>(level_names.size()); }
    int covariance_dimension() const { return covariance.size(); }
    int covariance_entries() const { return dimension() * (dimension() + 1) / 2; }
};

struct Association {
    std::string name;
    int fixed = 0, term = 0;
    std::vector<Mat> maps; // One common random × fixed map, or one per level.
    const Mat &map(int level) const { return maps[maps.size() == 1 ? 0 : level]; }
};

// A Gaussian conditional can use a subset of a block, including directions
// that preserve the observation design but change the raw coefficient inputs.
struct Centering {
    int term;
    std::vector<int> blocks, columns; // Global fixed indices, grouped by prior block.
    std::vector<Mat> maps, projected_maps;
    Mat projection, prior_white;
    void prepare(const std::vector<FixedBlock>&, const RandomTerm&);
    struct Change { int factor, channel, column; double weight; };
    std::vector<Change> changes;
};

struct Shift {
    std::string name;
    int positive = 0, negative = 0;
    Vec positive_direction, negative_direction;
};

// Observation designs share columns across parameters, fixed and random effects.
// A column is a scalar or a vector indexed by distinct numerical design rows.
struct ReportingDesign {
    struct Loading { int parameter, coefficient, column; };
    using Block = std::vector<Loading>;
    std::vector<Block> blocks; // Offset, fixed effects, then one per random term.
    std::vector<Vec> columns;
    IVec index; // Empty for unique rows, one zero for a constant design.

    bool empty() const { return blocks.empty(); }
    int row(int r) const { return index.size() ? index[index.size() == 1 ? 0 : r] : r; }
    double value(const Loading& x, int i) const {
        const auto& column = columns[x.column];
        return column[column.size() == 1 ? 0 : i];
    }
};

struct Model {
    std::string target_id;
    std::vector<std::string> response_names;
    std::vector<Factor> factors;
    std::vector<FixedBlock> fixed;
    std::vector<RandomTerm> terms;
    std::vector<Association> associations; // Whole blocks preserving the raw predictor.
    std::vector<Centering> centering; // One Gaussian conditional per eligible term.
    std::vector<Shift> shifts;
    // Original design rows for reporting, restricted to variables used in the
    // model. Numerical models may omit these labels entirely.
    DataFrame design_data;
    ReportingDesign reporting;
    std::vector<std::string> grouping_variables;
    std::vector<LinkTransform> parameter_links;
    std::vector<DerivedParameter> derived;
    template<class Row> void derive(Row&& row) const {
        for (const auto& expr : derived)
            row[expr.target] = expr.expression.evaluate([&](int i) {
                const int j = expr.sources[i];
                return expr.natural ? parameter_links[j].apply(row[j]) : row[j];
            }, expr.expression.nodes.size() - 1);
    }

    const Mat& inputs(int f, const Mat& rows, Mat& selected) const {
        if (derived.empty()) return factors[f].inputs(rows, selected);
        selected = rows;
        for (int i = 0; i < selected.rows(); ++i) derive(selected.row(i));
        return selected;
    }

    Mat post_transform; // Optional linear map of the linked parameters within a row.
    Mat linear_offset; // Optional known factor × channel contribution before the link.
    int fixed_dimension = 0, effect_dimension = 0, covariance_dimension = 0;

    int factor_count() const { return static_cast<int>(factors.size()); }
    int row_count() const { return reporting.empty() ? factor_count() : design_data.rows; }
    void fixed_design(int row, Mat& out) const;
    int response_count() const { return static_cast<int>(response_names.size()); }
    void observe(int term, std::vector<std::string> names, Mat measurements, Vec mean, Mat prior, Vec scales);
    // Draw extraction needs the coordinate layout without the sampler's move tables.
    void prepare_draws(bool prior = false);
    // Index the blocks contributing to each likelihood factor.
    void prepare_factors();
    // Validate the target and certify structural moves.
    void compile(const std::vector<const MappingPlan*>& plans = {});
    std::vector<Mat> predictors(const Mat &fixed_values, const Mat &effects) const;
};

// Project a batch of joint draws onto one provider's inputs. Packed rows
// contain fixed coefficients followed by random effects.
struct FactorDesigns {
    struct Design { int offset; const Mat* matrix; };
    struct Scratch { Mat predictors, selected; };
    const Model& model;
    std::vector<std::vector<Design>> designs;

    explicit FactorDesigns(const Model& model);
    const Mat& inputs(int factor, const Eigen::Ref<const Mat>& draws, Scratch& scratch) const;
};

// An empty result means no exact identity could be certified. Least squares
// constructs candidates only; scaled residual checks authorize the identity.
std::vector<Mat> absorption_maps(const std::vector<Mat> &fixed, const RandomTerm &term);

} // namespace byom
