#include "ct/backtester.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

#include "ct/indicators.hpp"
#include "ct/rules.hpp"

namespace ct {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Carver's diversification multiplier, DM = 1 / sqrt(w' H w). With a
// constant pairwise correlation rho and weights normalised to sum to one,
// w'Hw = sum(w^2) + rho * (1 - sum(w^2)). Capped at 2.5: estimates of low
// correlation are unreliable and the cap guards against over-leverage.
double diversification_multiplier(const std::vector<double>& weights, double rho) {
    double sum = 0.0, sum_sq = 0.0;
    for (double w : weights) {
        sum += w;
        sum_sq += w * w;
    }
    if (sum <= 0) return 1.0;
    const double h = sum_sq / (sum * sum);
    return std::min(2.5, 1.0 / std::sqrt(h + rho * (1.0 - h)));
}

struct Instrument {
    explicit Instrument(const Config& c) : vol(c.vol_span, c.min_vol_obs), atr(c.atr_period) {}

    std::vector<std::unique_ptr<Rule>> rules;
    std::vector<double> weights;
    EwmaVol vol;
    WilderAtr atr;
    double last_close = kNaN, prev_close = kNaN;

    double units = 0.0, avg_price = 0.0, pending = 0.0;
    double stop = kNaN, extreme = kNaN;  // trailing stop and best close since entry
    int cooldown = 0;
    double forecast = 0.0, target = 0.0, average_position = 0.0;

    std::int64_t entry_ts = 0;
    double episode_pnl = 0.0, episode_peak_notional = 0.0;
    bool bench_bought = false;
    double bench_units = 0.0;

    // Latest external annualised vol forecast (Bar::vol); NaN when the bar had none.
    double forecast_vol = kNaN;

    // Realised (EWMA) daily vol: what the rules and the impact model see.
    double daily_vol(const Config& c) const { return std::max(vol.daily(), c.vol_floor); }

    // Daily vol used for *sizing*. An external forecast, when supplied,
    // replaces the EWMA estimate: EWMA only extrapolates the last few weeks,
    // while e.g. HAR-RV (Corsi 2009) blends daily/weekly/monthly realised
    // vol, mean-reverts towards the long-run level, and is fitted to predict
    // the *next* month's vol, the period the position will actually be
    // held. The same floor applies so a quiet-market forecast can't produce
    // a huge position.
    double sizing_vol(const Config& c) const {
        if (std::isfinite(forecast_vol) && forecast_vol > 0)
            return std::max(forecast_vol / std::sqrt(c.periods_per_year), c.vol_floor);
        return daily_vol(c);
    }
};

class Engine {
public:
    Engine(const std::vector<std::string>& symbols, const Config& config) : symbols_(symbols), cfg_(config), cash_(config.capital) {
        if (cfg_.rules.empty()) throw std::invalid_argument("no rules configured");
        for (std::size_t i = 0; i < symbols.size(); ++i) {
            auto& inst = instruments_.emplace_back(cfg_);
            for (const auto& spec : cfg_.rules) {
                inst.rules.push_back(make_rule(spec, cfg_));
                inst.weights.push_back(spec.weight);
            }
        }
        const std::size_t n = std::max<std::size_t>(1, symbols.size());
        instrument_weight_ = 1.0 / static_cast<double>(n);
        idm_ = diversification_multiplier(std::vector<double>(n, instrument_weight_), cfg_.instrument_correlation);
        bench_cash_ = cfg_.capital;
    }

    BacktestResult run(const std::vector<Bar>& bars) {
        std::size_t i = 0;
        while (i < bars.size()) {
            std::size_t j = i;
            while (j < bars.size() && bars[j].ts == bars[i].ts) ++j;
            step(bars, i, j);
            i = j;
        }
        finish();
        return std::move(result_);
    }

private:
    // One timestamp: fill yesterday's orders at today's open, check stops,
    // mark to market, apply the kill switch, then decide tomorrow's orders.
    void step(const std::vector<Bar>& bars, std::size_t begin, std::size_t end) {
        const std::int64_t ts = bars[begin].ts;
        for (std::size_t k = begin; k < end; ++k) execute_open(bars[k]);

        const double equity = mark_to_market();
        peak_equity_ = std::max(peak_equity_, equity);
        const double drawdown = peak_equity_ > 0 ? 1.0 - equity / peak_equity_ : 0.0;
        // The kill switch measures drawdown from its own peak, which resets when
        // trading resumes; the reported drawdown always uses the true peak.
        risk_peak_ = std::max(risk_peak_, equity);
        if (halted_ && cfg_.halt_bars > 0 && --halt_remaining_ <= 0) {
            // Models "a human reviewed it and restarted": resume with a fresh
            // drawdown budget instead of sitting in cash forever.
            halted_ = false;
            risk_peak_ = equity;
            result_.events.push_back({ts, "resume", ""});
        }
        const double risk_drawdown = risk_peak_ > 0 ? 1.0 - equity / risk_peak_ : 0.0;
        if (!halted_ && cfg_.max_drawdown > 0 && risk_drawdown >= cfg_.max_drawdown) {
            halted_ = true;
            halt_remaining_ = cfg_.halt_bars;
            ++result_.kill_switch_trips;
            result_.events.push_back({ts, "kill_switch", ""});
            for (auto& inst : instruments_) inst.pending = -inst.units;  // flatten at the next open
        }

        for (std::size_t k = begin; k < end; ++k) decide(bars[k], equity);
        if (!halted_) apply_leverage_cap(equity);
        for (std::size_t k = begin; k < end; ++k) place_order(bars[k]);

        double gross = 0.0;
        for (const auto& inst : instruments_)
            if (!std::isnan(inst.last_close)) gross += std::fabs(inst.units) * inst.last_close;
        curve_.push_back({ts, equity, drawdown, equity > 0 ? gross / equity : 0.0, bench_equity()});
        if (started_ && start_index_ < 0) start_index_ = static_cast<long>(curve_.size()) - 1;
    }

    void execute_open(const Bar& b) {
        auto& inst = instruments_[static_cast<std::size_t>(b.instrument)];
        inst.prev_close = inst.last_close;
        if (inst.pending != 0.0) {
            fill(inst, b.instrument, inst.pending, b.open, b.volume, b.ts);
            inst.pending = 0.0;
        }
        // Trailing stop, checked intrabar. A gap through the stop fills at the open.
        if (inst.units > 0 && !std::isnan(inst.stop) && b.low <= inst.stop) {
            stop_out(inst, b, std::min(b.open, inst.stop));
        } else if (inst.units < 0 && !std::isnan(inst.stop) && b.high >= inst.stop) {
            stop_out(inst, b, std::max(b.open, inst.stop));
        }
        inst.last_close = b.close;
        if (started_ && !inst.bench_bought && b.open > 0) {  // equal-weight buy & hold benchmark
            inst.bench_units = cfg_.capital * instrument_weight_ / b.open;
            bench_cash_ -= inst.bench_units * b.open;
            inst.bench_bought = true;
        }
    }

    void stop_out(Instrument& inst, const Bar& b, double price) {
        fill(inst, b.instrument, -inst.units, price, b.volume, b.ts);
        inst.cooldown = cfg_.stop_cooldown;
        inst.stop = kNaN;
        result_.events.push_back({b.ts, "stop", symbols_[static_cast<std::size_t>(b.instrument)]});
    }

    void decide(const Bar& b, double equity) {
        auto& inst = instruments_[static_cast<std::size_t>(b.instrument)];
        if (!std::isnan(inst.prev_close) && inst.prev_close > 0) inst.vol.update(b.close / inst.prev_close - 1.0);
        inst.atr.update(b.high, b.low, b.close);
        const double vol = inst.daily_vol(cfg_);
        inst.forecast_vol = std::isfinite(b.vol) && b.vol > 0 ? b.vol : kNaN;
        for (auto& rule : inst.rules) rule->update(b, vol);
        update_trailing_stop(inst, b);
        if (halted_) return;

        double weighted = 0.0;
        std::vector<double> ready_weights;
        for (std::size_t r = 0; r < inst.rules.size(); ++r) {
            if (!inst.rules[r]->ready()) continue;
            weighted += inst.weights[r] * inst.rules[r]->forecast();
            ready_weights.push_back(inst.weights[r]);
        }
        double weight_sum = 0.0;
        for (double w : ready_weights) weight_sum += w;
        inst.forecast = weight_sum > 0
            ? cap_forecast(diversification_multiplier(ready_weights, cfg_.forecast_correlation) * weighted / weight_sum)
            : 0.0;

        inst.target = 0.0;
        if (inst.vol.ready() && weight_sum > 0 && b.close > 0 && equity > 0) {
            started_ = true;
            // Carver's position sizing: the position at forecast +10 risks
            // (vol_target / sqrt(periods)) of capital per day, shared across
            // instruments and scaled up by the IDM for diversification.
            // `sizing_vol` is the external forecast when one was supplied for
            // this bar, else the EWMA estimate the rules use.
            const double daily_cash_vol = equity * cfg_.vol_target / std::sqrt(cfg_.periods_per_year);
            const double vol_scalar = daily_cash_vol / (b.close * inst.sizing_vol(cfg_));
            const double cap_units = cfg_.max_position_weight * equity / b.close;
            const double average = vol_scalar * instrument_weight_ * idm_;
            inst.target = std::clamp(inst.forecast / 10.0 * average, -cap_units, cap_units);
            if (cfg_.long_only) inst.target = std::max(0.0, inst.target);
            // The buffer is sized off the position we can actually hold, so a
            // binding cap can't make the buffer wider than the target itself.
            inst.average_position = std::min(average, cap_units);
        }
        if (inst.cooldown > 0) {
            --inst.cooldown;
            inst.target = 0.0;
        }
    }

    void update_trailing_stop(Instrument& inst, const Bar& b) {
        if (inst.units == 0 || cfg_.stop_atr_multiple <= 0 || !inst.atr.ready()) return;
        const double distance = cfg_.stop_atr_multiple * inst.atr.value();
        if (inst.units > 0) {
            inst.extreme = std::isnan(inst.extreme) ? b.close : std::max(inst.extreme, b.close);
            const double level = inst.extreme - distance;
            inst.stop = std::isnan(inst.stop) ? level : std::max(inst.stop, level);
        } else {
            inst.extreme = std::isnan(inst.extreme) ? b.close : std::min(inst.extreme, b.close);
            const double level = inst.extreme + distance;
            inst.stop = std::isnan(inst.stop) ? level : std::min(inst.stop, level);
        }
    }

    void apply_leverage_cap(double equity) {
        double gross = 0.0;
        for (const auto& inst : instruments_)
            if (!std::isnan(inst.last_close)) gross += std::fabs(inst.target) * inst.last_close;
        const double limit = cfg_.max_leverage * equity;
        if (gross > limit && gross > 0) {
            const double scale = limit / gross;
            for (auto& inst : instruments_) {
                inst.target *= scale;
                inst.average_position *= scale;
            }
        }
    }

    // Carver's position inertia: only trade when the target has moved more
    // than `buffer` x the average position away, and then only to the edge
    // of the buffer. This cuts turnover a lot and costs little expected return.
    void place_order(const Bar& b) {
        if (halted_) return;
        auto& inst = instruments_[static_cast<std::size_t>(b.instrument)];
        const double band = cfg_.buffer * std::fabs(inst.average_position);
        double desired = inst.units;
        if (inst.target == 0.0) desired = 0.0;
        else if (inst.target > inst.units + band) desired = inst.target - band;
        else if (inst.target < inst.units - band) desired = inst.target + band;
        if (cfg_.long_only) desired = std::max(0.0, desired);
        double qty = desired - inst.units;
        if (!cfg_.fractional) qty = std::trunc(qty);
        inst.pending = std::fabs(qty) > 1e-9 ? qty : 0.0;
    }

    void fill(Instrument& inst, int index, double qty, double ref_price, double volume, std::int64_t ts) {
        if (qty == 0.0 || !(ref_price > 0)) return;
        // Square-root impact (Almgren et al. 2005; Bouchaud et al. 2018):
        // cost ~ Y * sigma_daily * sqrt(order size / daily volume).
        // Impact depends on the volatility the market has *now*, so this uses
        // the realised (EWMA) estimate, not a sizing forecast.
        const double participation = volume > 0 ? std::fabs(qty) / volume : 0.0;
        const double cost_frac = cfg_.slippage_bps / 1e4 + cfg_.impact_coeff * inst.daily_vol(cfg_) * std::sqrt(participation);
        const double price = ref_price * (qty > 0 ? 1.0 + cost_frac : 1.0 - cost_frac);
        const double commission = std::max(cfg_.min_commission, std::fabs(qty) * cfg_.commission_per_unit);
        cash_ -= qty * price + commission;
        result_.total_costs += std::fabs(qty) * ref_price * cost_frac + commission;
        traded_notional_ += std::fabs(qty) * price;
        ++result_.fills;

        const double old_units = inst.units;
        double realized = -commission;
        if (old_units == 0.0 || (old_units > 0) == (qty > 0)) {  // open or add
            if (old_units == 0.0) open_episode(inst, ts, price);
            inst.avg_price = (inst.avg_price * std::fabs(old_units) + price * std::fabs(qty)) / (std::fabs(old_units) + std::fabs(qty));
            inst.units += qty;
            inst.episode_pnl += realized;
        } else {  // reduce, close, or flip
            const double closing = std::min(std::fabs(qty), std::fabs(old_units));
            realized += closing * (price - inst.avg_price) * (old_units > 0 ? 1.0 : -1.0);
            inst.units = old_units + qty;
            if (std::fabs(inst.units) < 1e-9 * std::max(1.0, std::fabs(old_units))) inst.units = 0.0;
            inst.episode_pnl += realized;
            const bool flipped = inst.units != 0.0 && ((inst.units > 0) != (old_units > 0));
            if (inst.units == 0.0 || flipped) {
                close_episode(inst, index, ts, false, 0.0);
                if (flipped) {
                    open_episode(inst, ts, price);
                    inst.avg_price = price;
                }
            }
        }
        inst.episode_peak_notional = std::max(inst.episode_peak_notional, std::fabs(inst.units) * price);
    }

    static void open_episode(Instrument& inst, std::int64_t ts, double price) {
        inst.entry_ts = ts;
        inst.episode_pnl = 0.0;
        inst.episode_peak_notional = 0.0;
        inst.extreme = price;
        inst.stop = kNaN;
    }

    void close_episode(Instrument& inst, int index, std::int64_t ts, bool open, double unrealized) {
        const double pnl = inst.episode_pnl + unrealized;
        const double notional = inst.episode_peak_notional > 0 ? inst.episode_peak_notional : 1.0;
        result_.trades.push_back({symbols_[static_cast<std::size_t>(index)], inst.entry_ts, ts, pnl, pnl / notional, open});
        if (!open) {
            inst.stop = kNaN;
            inst.extreme = kNaN;
        }
    }

    double mark_to_market() const {
        double equity = cash_;
        for (const auto& inst : instruments_)
            if (!std::isnan(inst.last_close)) equity += inst.units * inst.last_close;
        return equity;
    }

    double bench_equity() const {
        double equity = bench_cash_;
        for (const auto& inst : instruments_)
            if (inst.bench_bought) equity += inst.bench_units * inst.last_close;
        return equity;
    }

    void finish() {
        const double equity = curve_.empty() ? cfg_.capital : curve_.back().equity;
        for (std::size_t i = 0; i < instruments_.size(); ++i) {
            auto& inst = instruments_[i];
            if (inst.units != 0.0 && !std::isnan(inst.last_close))
                close_episode(inst, static_cast<int>(i), curve_.back().ts, true, inst.units * (inst.last_close - inst.avg_price));
            const double units = inst.units + inst.pending;
            const double price = std::isnan(inst.last_close) ? 0.0 : inst.last_close;
            // Report the vol the target was sized with (forecast or EWMA).
            result_.targets.push_back({symbols_[i], units, equity > 0 ? units * price / equity : 0.0, inst.forecast, price, inst.sizing_vol(cfg_)});
        }

        const std::size_t start = start_index_ < 0 ? curve_.size() : static_cast<std::size_t>(start_index_);
        std::vector<double> eq, bench;
        int exposed = 0;
        for (std::size_t k = start; k < curve_.size(); ++k) {
            eq.push_back(curve_[k].equity);
            bench.push_back(curve_[k].benchmark);
            if (curve_[k].gross > 1e-9) ++exposed;
        }
        result_.metrics = compute_metrics(eq, cfg_.periods_per_year, cfg_.risk_free);
        result_.benchmark = compute_metrics(bench, cfg_.periods_per_year, cfg_.risk_free);
        result_.relative = compute_relative(eq, bench, cfg_.periods_per_year);
        result_.metrics.exposure = eq.empty() ? 0.0 : static_cast<double>(exposed) / static_cast<double>(eq.size());
        double gross_sum = 0.0;
        for (std::size_t k = start; k < curve_.size(); ++k) gross_sum += curve_[k].gross;
        result_.metrics.avg_invested = eq.empty() ? 0.0 : gross_sum / static_cast<double>(eq.size());
        result_.benchmark.avg_invested = eq.empty() ? 0.0 : 1.0;

        double wins = 0.0, losses = 0.0, sum_ret = 0.0;
        int closed = 0, winners = 0;
        for (const auto& t : result_.trades) {
            if (t.open) continue;
            ++closed;
            sum_ret += t.ret;
            if (t.pnl > 0) {
                ++winners;
                wins += t.pnl;
            } else {
                losses -= t.pnl;
            }
        }
        result_.metrics.num_trades = closed;
        result_.metrics.win_rate = closed ? static_cast<double>(winners) / closed : 0.0;
        result_.metrics.profit_factor = losses > 0 ? wins / losses : (wins > 0 ? 999.0 : 0.0);
        result_.metrics.avg_trade_return = closed ? sum_ret / closed : 0.0;

        double mean_equity = 0.0;
        for (double v : eq) mean_equity += v;
        mean_equity = eq.empty() ? cfg_.capital : mean_equity / static_cast<double>(eq.size());
        const double years = eq.size() > 1 ? static_cast<double>(eq.size() - 1) / cfg_.periods_per_year : 0.0;
        result_.turnover = years > 0 && mean_equity > 0 ? traded_notional_ / mean_equity / years : 0.0;
        result_.halted = halted_;
        result_.curve.assign(curve_.begin() + static_cast<long>(std::min(start, curve_.size())), curve_.end());
    }

    std::vector<std::string> symbols_;
    Config cfg_;
    std::vector<Instrument> instruments_;
    double instrument_weight_ = 1.0, idm_ = 1.0;
    double cash_, bench_cash_ = 0.0, peak_equity_ = 0.0, risk_peak_ = 0.0, traded_notional_ = 0.0;
    bool halted_ = false, started_ = false;
    int halt_remaining_ = 0;
    long start_index_ = -1;
    std::vector<EquityPoint> curve_;
    BacktestResult result_;
};

}  // namespace

BacktestResult run_backtest(const std::vector<Bar>& bars, const std::vector<std::string>& symbols, const Config& config) {
    if (symbols.empty()) throw std::invalid_argument("no instruments");
    if (config.capital <= 0) throw std::invalid_argument("capital must be positive");
    Engine engine(symbols, config);
    return engine.run(bars);
}

}  // namespace ct
