// Streaming technical indicators: O(1) or O(window) per update, no lookback
// over the full history, so the same objects serve backtests and live
// trading bar by bar.
#pragma once

#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>

namespace ct {

// Exponential moving average with alpha = 2 / (span + 1).
class Ema {
public:
    explicit Ema(double span) : alpha_(2.0 / (span + 1.0)) {}
    void update(double x) {
        value_ = count_ == 0 ? x : value_ + alpha_ * (x - value_);
        ++count_;
    }
    double value() const { return value_; }
    int count() const { return count_; }

private:
    double alpha_;
    double value_ = 0.0;
    int count_ = 0;
};

// Fixed-length window. Statistics are computed from the buffer directly
// (O(window)) rather than from running sums: running sum-of-squares loses
// precision on high-priced assets (BTC at 1e5) after many updates.
class RollingWindow {
public:
    explicit RollingWindow(std::size_t n) : n_(n) {}
    void update(double x) {
        buf_.push_back(x);
        if (buf_.size() > n_) buf_.pop_front();
    }
    bool full() const { return buf_.size() == n_; }
    std::size_t size() const { return buf_.size(); }
    double front() const { return buf_.front(); }
    double back() const { return buf_.back(); }
    double mean() const { return std::accumulate(buf_.begin(), buf_.end(), 0.0) / static_cast<double>(buf_.size()); }
    double stdev() const {
        if (buf_.size() < 2) return 0.0;
        const double m = mean();
        double ss = 0.0;
        for (double v : buf_) ss += (v - m) * (v - m);
        return std::sqrt(ss / static_cast<double>(buf_.size() - 1));
    }
    double min() const { return *std::min_element(buf_.begin(), buf_.end()); }
    double max() const { return *std::max_element(buf_.begin(), buf_.end()); }

private:
    std::size_t n_;
    std::deque<double> buf_;
};

// Relative Strength Index with Wilder's smoothing (Wilder, 1978, "New
// Concepts in Technical Trading Systems"): seeded with a simple average of
// the first n changes, then avg = (avg * (n-1) + x) / n.
class WilderRsi {
public:
    explicit WilderRsi(int n) : n_(n) {}
    void update(double close) {
        if (!has_prev_) {
            prev_ = close;
            has_prev_ = true;
            return;
        }
        const double change = close - prev_;
        prev_ = close;
        const double gain = std::max(change, 0.0), loss = std::max(-change, 0.0);
        ++count_;
        if (count_ <= n_) {
            avg_gain_ += gain / n_;
            avg_loss_ += loss / n_;
        } else {
            avg_gain_ = (avg_gain_ * (n_ - 1) + gain) / n_;
            avg_loss_ = (avg_loss_ * (n_ - 1) + loss) / n_;
        }
    }
    bool ready() const { return count_ >= n_; }
    double value() const {
        if (avg_loss_ == 0.0) return avg_gain_ == 0.0 ? 50.0 : 100.0;
        return 100.0 - 100.0 / (1.0 + avg_gain_ / avg_loss_);
    }

private:
    int n_;
    double prev_ = 0.0, avg_gain_ = 0.0, avg_loss_ = 0.0;
    bool has_prev_ = false;
    int count_ = 0;
};

// Average True Range, Wilder smoothing. True range includes gaps from the
// prior close, which is what makes it a sensible stop distance.
class WilderAtr {
public:
    explicit WilderAtr(int n) : n_(n) {}
    void update(double high, double low, double close) {
        const double tr = has_prev_
            ? std::max({high - low, std::fabs(high - prev_close_), std::fabs(low - prev_close_)})
            : high - low;
        ++count_;
        atr_ = count_ <= n_ ? atr_ + (tr - atr_) / count_ : (atr_ * (n_ - 1) + tr) / n_;
        prev_close_ = close;
        has_prev_ = true;
    }
    bool ready() const { return count_ >= n_; }
    double value() const { return atr_; }

private:
    int n_;
    double atr_ = 0.0, prev_close_ = 0.0;
    bool has_prev_ = false;
    int count_ = 0;
};

// EWMA volatility of simple daily returns (RiskMetrics-style, J.P. Morgan
// 1996). Seeded with the plain mean of squared returns over the first
// `min_obs` observations so early estimates aren't dominated by one day.
class EwmaVol {
public:
    EwmaVol(int span, int min_obs) : alpha_(2.0 / (span + 1.0)), min_obs_(min_obs) {}
    void update(double ret) {
        ++count_;
        const double sq = ret * ret;
        var_ = count_ <= min_obs_ ? var_ + (sq - var_) / count_ : var_ + alpha_ * (sq - var_);
    }
    bool ready() const { return count_ >= min_obs_; }
    double daily() const { return std::sqrt(var_); }

private:
    double alpha_;
    int min_obs_;
    double var_ = 0.0;
    int count_ = 0;
};

}  // namespace ct
