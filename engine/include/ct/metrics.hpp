// Performance statistics.
//
// Beyond the usual Sharpe/Sortino/drawdown, we report the Probabilistic
// Sharpe Ratio (Bailey & Lopez de Prado, 2012, "The Sharpe Ratio Efficient
// Frontier"): the probability that the true Sharpe exceeds zero given the
// sample length, skewness and fat tails. A Sharpe of 1.5 on 60 days of
// returns is mostly noise. PSR makes that visible to the user.
#pragma once

#include <vector>

namespace ct {

struct Metrics {
    double total_return = 0, cagr = 0, ann_vol = 0, sharpe = 0, sortino = 0;
    double max_drawdown = 0, calmar = 0, skew = 0, kurtosis = 0, psr = 0;
    double win_rate = 0, profit_factor = 0, avg_trade_return = 0, exposure = 0;
    double avg_invested = 0;  // mean gross exposure / equity
    int num_trades = 0;
    int periods = 0;
};

// Strategy vs. benchmark on the same dates. `psr_vs_benchmark` is the
// probability that the strategy's true mean daily return exceeds the
// benchmark's: the PSR of the *active* return series (strategy minus
// benchmark), which accounts for how correlated the two are.
struct Relative {
    double psr_vs_benchmark = 0.5, information_ratio = 0, tracking_error = 0;
    double beta = 0, correlation = 0, excess_cagr = 0;
};

Relative compute_relative(const std::vector<double>& equity, const std::vector<double>& benchmark, double periods_per_year);

// `equity` is the equity curve; returns are computed between points.
Metrics compute_metrics(const std::vector<double>& equity, double periods_per_year, double risk_free);

double max_drawdown(const std::vector<double>& equity);

// PSR(sr*) for a per-period Sharpe `sr`, n observations, skew g3 and
// (non-excess) kurtosis g4.
double probabilistic_sharpe(double sr, double sr_star, int n, double g3, double g4);

}  // namespace ct
