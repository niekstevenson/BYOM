#pragma once
#include "model.hpp"
#include <array>
#include <memory>

namespace byom {
enum class Stage {
    initialization, population, construction, warmup, adaptation, production, resume,
    axis_calibration, direction_calibration, hmc_review, trajectory_calibration,
    hmc_calibration, mode_discovery, tempering_calibration, joint_calibration, count
};
const std::string& stage_name(Stage);

class Scorer {
public:
    const Model& model;
    struct Plan {
        std::vector<Likelihood> evaluators;
        std::vector<std::vector<int>> order;
        int max_levels = 0;
        bool native;
        Plan(const Model&, std::vector<Likelihood>);
    };
    std::shared_ptr<const Plan> plan;
    Cost cost;
    CostMap kernel_cost;
    Cost& stage_cost(Stage stage) { return stages_[static_cast<size_t>(stage)]; }
    void restore_stages(const CostMap&);
    CostMap report_stages() const;
    struct Account { Cost& kernel; Cost& stage; };
    Account account(const std::string& kernel, Stage stage) {
        return {kernel_cost[kernel], stage_cost(stage)};
    }
    uint64_t factor_rows(int f) const { return factors_[f].factor_rows; }
    void restore_factors(const CostMap&);
    void report_factors(CostMap& factors, CostMap& evaluators) const;
    ProposalObserver observer;
    std::array<int, 3> proposal_order{}; // kernel, level, slice round
    Scorer(const Model& m,std::vector<Likelihood> callbacks, int cores=1, int worker=-1);
    Scorer(const Scorer& parent, int cores, int worker = -1, int group = -1);
    struct LevelWorker { int index; };
    Scorer(Scorer& parent, LevelWorker);
    void prepare(int cores, bool concurrent = false);
    void collect(Scorer& other);
    Vec score(int factor, const Mat& rows, Account, ProposalBatch = {});
    Vec score(int factor, const Mat& rows, const std::string& kernel, Stage stage) {
        return score(factor, rows, account(kernel, stage));
    }
    Vec changed(int factor, const Mat& old_rows, const Mat& new_rows, const Vec& old_logs, Account, ProposalBatch = {});
    Vec changed(int factor,const Mat& old_rows,const Mat& new_rows,const Vec& old_logs,
                const std::string& kernel,Stage stage) {
        return changed(factor, old_rows, new_rows, old_logs, account(kernel, stage));
    }
    Mat changed_panel(const std::vector<int>& factors,const State& state,
                      const std::vector<Mat>& proposed,const std::vector<int>& chains,
                      const std::string& kernel,Stage stage, std::vector<Mat>* gradients = nullptr);
    Mat panel(const std::vector<Mat>& predictors,const std::string& kernel,Stage stage);
    Mat initial_panel(const std::vector<Mat>& predictors,const std::string& kernel,
                      Stage stage);
private:
    struct PanelScratch {
        std::vector<std::vector<int>> selected;
        std::vector<Mat> rows, inputs;
        std::vector<Cost> used;
        std::vector<int> native;
    } panel_;
    Mat input_;
    std::array<Cost, static_cast<size_t>(Stage::count)> stages_{};
    std::shared_ptr<Cost[]> factors_;
    std::vector<int> touched_;
    int cores_ = 1, worker_ = -1, group_ = 0;
    bool concurrent_ = false;
    Vec evaluate(int factor, const Mat& inputs, int worker, ProposalBatch) const;
    void charge(int factor, const Cost& used, Account);
};
}
