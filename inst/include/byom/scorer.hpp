#pragma once
#include "model.hpp"
#include <array>

namespace byom {
class Scorer {
public:
    const Model& model;
    std::vector<Likelihood> evaluators;
    Cost cost;
    CostMap factor_cost, stage_cost, kernel_cost, evaluator_cost;
    ProposalObserver observer;
    std::array<int, 3> proposal_order{}; // kernel, level, slice round
    Scorer(const Model& m,std::vector<Likelihood> callbacks, int cores=1, int worker_offset=-1);
    void prepare(int cores, int workers = 0);
    int worker_offset() const { return worker_offset_; }
    void collect(Scorer& other);
    Vec score(int factor,const Mat& rows,const std::string& kernel,const std::string& stage);
    Vec changed(int factor,const Mat& old_rows,const Mat& new_rows,const Vec& old_logs,
                const std::string& kernel,const std::string& stage);
    Mat changed_panel(const std::vector<int>& factors,const State& state,
                      const std::vector<Mat>& proposed,const std::vector<int>& chains,
                      const std::string& kernel,const std::string& stage);
    Mat panel(const std::vector<Mat>& predictors,const std::string& kernel,const std::string& stage);
    Mat initial_panel(const std::vector<Mat>& predictors,const std::string& kernel,
                      const std::string& stage);
private:
    struct PanelScratch {
        std::vector<std::vector<int>> selected;
        std::vector<Mat> rows, inputs;
        std::vector<Vec> values;
        std::vector<Cost> used;
        std::vector<int> native;
    } panel_;
    Mat input_;
    int cores_ = 1, worker_offset_ = -1;
    const Mat& likelihood_rows(int factor, const Mat& rows, Mat& input) const;
    void charge(int factor, const Cost& used, const std::string& kernel,
                const std::string& stage);
};
}
