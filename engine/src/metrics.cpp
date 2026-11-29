#include "ct/metrics.hpp"

#include <algorithm>
#include <cmath>

namespace ct {

double max_drawdown(const std::vector<double>& equity) {
    double peak = equity.empty() ? 0.0 : equity.front(), worst = 0.0;
    for (double v : equity) {
        peak = std::max(peak, v);
        if (peak > 0) worst = std::max(worst, 1.0 - v / peak);
    }
    return worst;
}

static double norm_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

// Bailey & Lopez de Prado (2012), eq. for PSR: the Sharpe estimator's
// standard error grows with negative skew and fat tails (g4 > 3).
double probabilistic_sharpe(double sr, double sr_star, int n, double g3, double g4) {
    if (n < 2) return 0.5;
    double denom = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr;
    if (denom <= 1e-12) denom = 1e-12;
    return norm_cdf((sr - sr_star) * std::sqrt(n - 1.0) / std::sqrt(denom));
}

Metrics compute_metrics(const std::vector<double>& equity, double periods_per_year, double risk_free) {
    Metrics m;
    if (equity.size() < 2 || equity.front() <= 0) return m;
    std::vector<double> r;
    r.reserve(equity.size() - 1);
    for (std::size_t i = 1; i < equity.size(); ++i) r.push_back(equity[i - 1] > 0 ? equity[i] / equity[i - 1] - 1.0 : 0.0);
    const double n = static_cast<double>(r.size());
    m.periods = static_cast<int>(r.size());

    double mean = 0.0;
    for (double x : r) mean += x;
    mean /= n;
    double m2 = 0.0, m3 = 0.0, m4 = 0.0, downside = 0.0;
    const double rf = risk_free / periods_per_year;
    for (double x : r) {
        const double d = x - mean;
        m2 += d * d;
        m3 += d * d * d;
        m4 += d * d * d * d;
        const double ex = std::min(x - rf, 0.0);
        downside += ex * ex;
    }
    const double sd = n > 1 ? std::sqrt(m2 / (n - 1)) : 0.0;
    const double pop_sd = std::sqrt(m2 / n);
    downside = std::sqrt(downside / n);

    m.total_return = equity.back() / equity.front() - 1.0;
    const double years = n / periods_per_year;
    m.cagr = equity.back() > 0 && years > 0 ? std::pow(equity.back() / equity.front(), 1.0 / years) - 1.0 : -1.0;
    m.ann_vol = sd * std::sqrt(periods_per_year);
    const double sr_period = sd > 0 ? (mean - rf) / sd : 0.0;
    m.sharpe = sr_period * std::sqrt(periods_per_year);
    m.sortino = downside > 0 ? (mean - rf) / downside * std::sqrt(periods_per_year) : 0.0;
    m.max_drawdown = max_drawdown(equity);
    m.calmar = m.max_drawdown > 0 ? m.cagr / m.max_drawdown : 0.0;
    if (pop_sd > 0) {
        m.skew = (m3 / n) / std::pow(pop_sd, 3);
        const double kurt = (m4 / n) / std::pow(pop_sd, 4);
        m.kurtosis = kurt - 3.0;  // reported as excess kurtosis
        m.psr = probabilistic_sharpe(sr_period, 0.0, m.periods, m.skew, kurt);
    } else {
        m.psr = 0.5;
    }
    return m;
}

Relative compute_relative(const std::vector<double>& equity, const std::vector<double>& benchmark, double periods_per_year) {
    Relative r;
    const std::size_t n = std::min(equity.size(), benchmark.size());
    if (n < 3) return r;
    std::vector<double> rs, rb, ra;
    for (std::size_t i = 1; i < n; ++i) {
        if (equity[i - 1] <= 0 || benchmark[i - 1] <= 0) continue;
        rs.push_back(equity[i] / equity[i - 1] - 1.0);
        rb.push_back(benchmark[i] / benchmark[i - 1] - 1.0);
        ra.push_back(rs.back() - rb.back());
    }
    const double m = static_cast<double>(ra.size());
    if (m < 2) return r;
    auto mean = [](const std::vector<double>& v) { double t = 0; for (double x : v) t += x; return t / static_cast<double>(v.size()); };
    const double ms = mean(rs), mb = mean(rb), ma = mean(ra);
    double vs = 0, vb = 0, cov = 0, va = 0, m3 = 0, m4 = 0;
    for (std::size_t i = 0; i < ra.size(); ++i) {
        vs += (rs[i] - ms) * (rs[i] - ms);
        vb += (rb[i] - mb) * (rb[i] - mb);
        cov += (rs[i] - ms) * (rb[i] - mb);
        const double d = ra[i] - ma;
        va += d * d;
        m3 += d * d * d;
        m4 += d * d * d * d;
    }
    const double sd_a = std::sqrt(va / (m - 1));
    const double pop_sd_a = std::sqrt(va / m);
    r.beta = vb > 0 ? cov / vb : 0.0;
    r.correlation = vs > 0 && vb > 0 ? cov / std::sqrt(vs * vb) : 0.0;
    r.tracking_error = sd_a * std::sqrt(periods_per_year);
    if (sd_a > 0) {
        const double sr_a = ma / sd_a;
        r.information_ratio = sr_a * std::sqrt(periods_per_year);
        const double skew = (m3 / m) / std::pow(pop_sd_a, 3);
        const double kurt = (m4 / m) / std::pow(pop_sd_a, 4);
        r.psr_vs_benchmark = probabilistic_sharpe(sr_a, 0.0, static_cast<int>(m), skew, kurt);
    }
    const double years = m / periods_per_year;
    if (years > 0 && equity[n - 1] > 0 && benchmark[n - 1] > 0) {
        r.excess_cagr = std::pow(equity[n - 1] / equity[0], 1.0 / years) - std::pow(benchmark[n - 1] / benchmark[0], 1.0 / years);
    }
    return r;
}

}  // namespace ct
