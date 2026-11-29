#include "ct/rules.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

#include "ct/indicators.hpp"

namespace ct {
namespace {

int int_param(const RuleSpec& s, std::size_t i, int fallback) {
    const double v = i < s.params.size() ? s.params[i] : fallback;
    if (v < 1 || v != std::floor(v)) throw std::invalid_argument("rule " + s.name + ": parameters must be positive integers");
    return static_cast<int>(v);
}

// Average |N(0,1)| is ~0.8, so a roughly standard-normal raw signal needs a
// scalar of 10 / 0.8 = 12.5 to reach Carver's average absolute forecast of 10.
constexpr double kUnitNormalScalar = 12.5;

// EWMAC(f, s) = (EMA_f - EMA_s) / sigma_price. Dividing by price volatility
// makes the signal comparable across instruments and regimes. Forecast
// scalars are Carver's (Systematic Trading, table 49) for s = 4f, which
// follow 10.6 * sqrt(2 / f) almost exactly (f=2: 10.6, 8: 5.3, 64: 1.87).
class Ewmac final : public Rule {
public:
    Ewmac(int fast, int slow) : fast_(fast), slow_(slow), ema_fast_(fast), ema_slow_(slow), scalar_(10.6 * std::sqrt(2.0 / fast)) {
        if (slow <= fast) throw std::invalid_argument("ewmac: slow span must exceed fast span");
    }
    void update(const Bar& b, double vol) override {
        ema_fast_.update(b.close);
        ema_slow_.update(b.close);
        const double price_vol = b.close * vol;
        raw_ = price_vol > 0 ? (ema_fast_.value() - ema_slow_.value()) / price_vol : 0.0;
    }
    bool ready() const override { return ema_slow_.count() >= slow_; }
    double forecast() const override { return cap_forecast(raw_ * scalar_); }
    std::string name() const override { return "ewmac:" + std::to_string(fast_) + ":" + std::to_string(slow_); }

private:
    int fast_, slow_;
    Ema ema_fast_, ema_slow_;
    double scalar_, raw_ = 0.0;
};

// Time-series momentum (Moskowitz, Ooi & Pedersen 2012): the sign and size
// of an asset's own trailing return predicts its next-period return across
// 58 futures markets. We use the volatility-scaled trailing log return,
// i.e. an approximate t-statistic of the trend.
class Tsmom final : public Rule {
public:
    explicit Tsmom(int lookback) : lookback_(lookback), window_(static_cast<std::size_t>(lookback) + 1) {}
    void update(const Bar& b, double vol) override {
        window_.update(b.close);
        vol_ = vol;
    }
    bool ready() const override { return window_.full(); }
    double forecast() const override {
        if (!ready() || vol_ <= 0) return 0.0;
        const double t_stat = std::log(window_.back() / window_.front()) / (vol_ * std::sqrt(static_cast<double>(lookback_)));
        return cap_forecast(t_stat * kUnitNormalScalar);
    }
    std::string name() const override { return "tsmom:" + std::to_string(lookback_); }

private:
    int lookback_;
    RollingWindow window_;
    double vol_ = 0.0;
};

// Breakout: where is price inside its N-day range? +20 at the top of the
// channel, -20 at the bottom, smoothed with an EMA of span N/4 to cut
// turnover. Carver's breakout forecast scalars sit around 0.6-0.74.
class Breakout final : public Rule {
public:
    explicit Breakout(int n) : n_(n), window_(static_cast<std::size_t>(n)), smooth_(std::max(1, n / 4)) {}
    void update(const Bar& b, double) override {
        window_.update(b.close);
        if (!window_.full()) return;
        const double hi = window_.max(), lo = window_.min();
        smooth_.update(hi > lo ? 40.0 * (b.close - 0.5 * (hi + lo)) / (hi - lo) : 0.0);
    }
    bool ready() const override { return window_.full() && smooth_.count() >= std::max(1, n_ / 4); }
    double forecast() const override { return cap_forecast(smooth_.value() * 0.7); }
    std::string name() const override { return "breakout:" + std::to_string(n_); }

private:
    int n_;
    RollingWindow window_;
    Ema smooth_;
};

// Linear mean reversion on a Bollinger z-score (Chan 2013): hold a position
// proportional to -z. Works on mean-reverting series. Chan stresses checking
// stationarity first, which the signal models do before recommending this rule.
class MeanReversion final : public Rule {
public:
    explicit MeanReversion(int n) : n_(n), window_(static_cast<std::size_t>(n)) {}
    void update(const Bar& b, double) override {
        window_.update(b.close);
        if (!window_.full()) return;
        const double sd = window_.stdev();
        z_ = sd > 0 ? (b.close - window_.mean()) / sd : 0.0;
    }
    bool ready() const override { return window_.full(); }
    double forecast() const override { return cap_forecast(-z_ * kUnitNormalScalar); }
    std::string name() const override { return "meanrev:" + std::to_string(n_); }

private:
    int n_;
    RollingWindow window_;
    double z_ = 0.0;
};

// Connors & Alvarez (2008): buy short-term pullbacks (RSI(2) < 10) only in
// a long-term uptrend (close > 200-day SMA); exit when the close recovers
// above the 5-day SMA. Mirror image for shorts. A discrete, stateful rule.
class ConnorsRsi2 final : public Rule {
public:
    ConnorsRsi2() : rsi_(2), sma_trend_(200), sma_exit_(5) {}
    void update(const Bar& b, double) override {
        rsi_.update(b.close);
        sma_trend_.update(b.close);
        sma_exit_.update(b.close);
        if (!ready()) return;
        const bool uptrend = b.close > sma_trend_.mean();
        if (state_ == 0) {
            if (uptrend && rsi_.value() < 10) state_ = 1;
            else if (!uptrend && rsi_.value() > 90) state_ = -1;
        } else if (state_ == 1 && b.close > sma_exit_.mean()) {
            state_ = 0;
        } else if (state_ == -1 && b.close < sma_exit_.mean()) {
            state_ = 0;
        }
    }
    bool ready() const override { return sma_trend_.full() && rsi_.ready(); }
    double forecast() const override { return 15.0 * state_; }
    std::string name() const override { return "rsi2"; }

private:
    WilderRsi rsi_;
    RollingWindow sma_trend_, sma_exit_;
    int state_ = 0;
};

// Constant forecast: "be long by default". Carver treats a permanent long
// position as a legitimate rule for assets that earn a risk premium
// (equities). Trend, news and ML forecasts then raise or lower exposure
// around an invested core instead of starting from cash every time.
class Hold final : public Rule {
public:
    explicit Hold(double level) : level_(level) {}
    void update(const Bar&, double) override {}
    bool ready() const override { return true; }
    double forecast() const override { return cap_forecast(level_); }
    std::string name() const override { return "hold"; }

private:
    double level_;
};

// Pass-through rules for inputs computed upstream in Python.
class ColumnRule final : public Rule {
public:
    ColumnRule(std::string name, double Bar::*column, double scalar) : name_(std::move(name)), column_(column), scalar_(scalar) {}
    void update(const Bar& b, double) override { value_ = b.*column_; }
    bool ready() const override { return !std::isnan(value_); }  // NaN = no vote this bar
    double forecast() const override { return cap_forecast(value_ * scalar_); }
    std::string name() const override { return name_; }

private:
    std::string name_;
    double Bar::*column_;
    double scalar_;
    double value_ = 0.0;
};

}  // namespace

std::unique_ptr<Rule> make_rule(const RuleSpec& s, const Config& c) {
    if (s.name == "ewmac") return std::make_unique<Ewmac>(int_param(s, 0, 16), int_param(s, 1, 64));
    if (s.name == "tsmom") return std::make_unique<Tsmom>(int_param(s, 0, 252));
    if (s.name == "breakout") return std::make_unique<Breakout>(int_param(s, 0, 40));
    if (s.name == "meanrev") return std::make_unique<MeanReversion>(int_param(s, 0, 20));
    if (s.name == "rsi2") return std::make_unique<ConnorsRsi2>();
    if (s.name == "hold") return std::make_unique<Hold>(s.params.empty() ? 10.0 : s.params[0]);
    if (s.name == "sentiment") return std::make_unique<ColumnRule>("sentiment", &Bar::sentiment, c.sentiment_scalar);
    if (s.name == "external") return std::make_unique<ColumnRule>("external", &Bar::signal, c.external_scalar);
    throw std::invalid_argument("unknown rule '" + s.name + "' (known: ewmac, tsmom, breakout, meanrev, rsi2, hold, sentiment, external)");
}

std::vector<RuleSpec> parse_rules(const std::string& text) {
    std::vector<RuleSpec> out;
    std::stringstream items(text);
    std::string item;
    while (std::getline(items, item, ',')) {
        if (item.empty()) continue;
        RuleSpec spec;
        const auto at = item.find('@');
        if (at != std::string::npos) {
            spec.weight = std::stod(item.substr(at + 1));
            item = item.substr(0, at);
        }
        if (spec.weight < 0) throw std::invalid_argument("rule weights must be non-negative");
        std::stringstream parts(item);
        std::string part;
        std::getline(parts, spec.name, ':');
        while (std::getline(parts, part, ':')) spec.params.push_back(std::stod(part));
        out.push_back(std::move(spec));
    }
    if (out.empty()) throw std::invalid_argument("at least one rule is required");
    return out;
}

}  // namespace ct
