// Forecasting rules.
//
// Every rule emits a *forecast* on a common scale, following Robert
// Carver, "Systematic Trading" (2015): average absolute value about 10,
// capped at +/-20. A common scale is what lets heterogeneous ideas (trend,
// mean reversion, news sentiment, an ML model) be combined with plain
// weights and sized by one volatility-targeting formula.
//
//   rule           source
//   -------------  -------------------------------------------------------
//   ewmac:F:S      Carver (2015) EWMA crossover, risk-normalised, with his
//                  published forecast scalars
//   tsmom:L        Moskowitz, Ooi & Pedersen (2012) "Time Series Momentum",
//                  JFE - trailing return scaled by volatility
//   breakout:N     Donchian channel breakout as formalised by Carver
//                  ("Leveraged Trading", 2019), smoothed over N/4
//   meanrev:N      Bollinger z-score linear mean reversion (Ernest Chan,
//                  "Algorithmic Trading", 2013, ch. 2-3)
//   rsi2           Connors & Alvarez (2008) "Short Term Trading Strategies
//                  That Work": RSI(2) pullbacks with a 200-day trend filter
//   hold:F         constant forecast F (default 10): a long bias for assets
//                  with a risk premium (Carver, Systematic Trading)
//   sentiment      time-decayed news sentiment from the NLP pipeline
//   external       bet size from the ML signal model (AFML ch. 10)
#pragma once

#include <memory>
#include <string>

#include "ct/types.hpp"

namespace ct {

constexpr double kForecastCap = 20.0;

inline double cap_forecast(double f) {
    return f > kForecastCap ? kForecastCap : (f < -kForecastCap ? -kForecastCap : f);
}

class Rule {
public:
    virtual ~Rule() = default;
    // `daily_vol` is the instrument's current EWMA daily return volatility.
    virtual void update(const Bar& bar, double daily_vol) = 0;
    virtual bool ready() const = 0;
    virtual double forecast() const = 0;  // scaled and capped
    virtual std::string name() const = 0;
};

// Throws std::invalid_argument for unknown rule names or bad parameters.
std::unique_ptr<Rule> make_rule(const RuleSpec& spec, const Config& config);

// Parses "ewmac:16:64@0.5,tsmom:252,sentiment" into specs.
std::vector<RuleSpec> parse_rules(const std::string& text);

}  // namespace ct
