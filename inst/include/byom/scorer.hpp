#pragma once
#include "model.hpp"

namespace byom {
class Scorer {
public:
    const Model& model;
    std::vector<Likelihood> evaluators;
    Cost cost;
    CostMap factor_cost, stage_cost, kernel_cost, evaluator_cost;
    ProposalObserver observer;
    Scorer(const Model& m,std::vector<Likelihood> callbacks);
    Vec score(int factor,const Mat& rows,const std::string& kernel,const std::string& stage);
    Vec changed(int factor,const Mat& old_rows,const Mat& new_rows,const Vec& old_logs,
                const std::string& kernel,const std::string& stage);
    Mat panel(const std::vector<Mat>& predictors,const std::string& kernel,const std::string& stage);
    Mat initial_panel(const std::vector<Mat>& predictors,const std::string& kernel,
                      const std::string& stage);
};
}
