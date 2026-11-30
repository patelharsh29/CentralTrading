// Core value types shared by the whole engine.
//
// The engine is deliberately ignorant of where numbers come from: a bar's
// `sentiment` column was produced by the Python NLP pipeline and `signal`
// by the ML models, but to the engine they are just two more inputs.
#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ct {

struct Bar {
    std::int64_t ts = 0;  // bar open time, epoch seconds UTC
    int instrument = -1;  // index into the symbol table
    double open = 0, high = 0, low = 0, close = 0, volume = 0;
    double sentiment = std::numeric_limits<double>::quiet_NaN();  // decayed news sentiment [-1, 1]; NaN = no news, no vote
    // External (ML) bet size in [-1, 1]. NaN means "no trusted prediction":
    // the `external` rule is then left out of the forecast blend entirely,
    // rather than voting zero and diluting every other rule.
    double signal = std::numeric_limits<double>::quiet_NaN();
    // Optional annualised volatility *forecast* for this instrument, made
    // with data up to this bar's close (e.g. HAR-RV, Corsi 2009, computed in
    // Python). When finite and positive it replaces the engine's own EWMA
    // estimate for position sizing only; NaN = use the EWMA estimate.
    //
    // Why sizing only: Carver-style rules (ewmac, breakout, ...) normalise
    // price moves by recent *realised* volatility, and their forecast
    // scalars were calibrated on that. Sizing is where a better forecast of
    // *future* volatility pays: the position should match the risk the
    // instrument will have while it is held, not the risk it just had.
    double vol = std::numeric_limits<double>::quiet_NaN();
};

// One forecasting rule and its parameters, e.g. "ewmac:16:64@0.5".
struct RuleSpec {
    std::string name;
    std::vector<double> params;
    double weight = 1.0;
};

struct Config {
    // Capital and risk budget
    double capital = 100000.0;
    double vol_target = 0.15;         // annualised portfolio volatility target
    double periods_per_year = 252.0;  // 365 for crypto-only universes
    std::vector<RuleSpec> rules;

    // Position constraints
    bool long_only = true;
    bool fractional = true;            // allow fractional units (crypto, fractional shares)
    double max_leverage = 1.0;         // gross exposure cap as a multiple of equity
    double max_position_weight = 0.25; // per-instrument cap as a fraction of equity
    double buffer = 0.10;              // Carver position inertia, fraction of average position

    // Transaction costs
    double slippage_bps = 5.0;
    double commission_per_unit = 0.0;
    double min_commission = 0.0;
    double impact_coeff = 0.5;  // square-root impact coefficient (Y)

    // Risk overlay
    double stop_atr_multiple = 3.0;  // trailing ATR stop; 0 disables
    int stop_cooldown = 5;           // bars to stay flat after a stop-out
    int atr_period = 14;
    double max_drawdown = 0.25;      // kill switch: flatten and halt; 0 disables
    int halt_bars = 0;               // bars to stay flat after a trip, then resume; 0 = halt for good

    // Forecast combination
    double forecast_correlation = 0.5;    // assumed avg correlation between rules (FDM)
    double instrument_correlation = 0.5;  // assumed avg correlation between instruments (IDM)
    double sentiment_scalar = 25.0;
    double external_scalar = 20.0;

    // Volatility estimation
    int vol_span = 25;           // EWMA span for daily return volatility
    int min_vol_obs = 20;        // returns needed before trading an instrument
    double vol_floor = 0.003;    // minimum daily vol; avoids huge positions in quiet markets
                                 // (also floors an external per-bar `vol` forecast)

    double risk_free = 0.0;  // annual, for Sharpe/Sortino
};

}  // namespace ct
