#include "ct/io.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

#include "ct/rules.hpp"

namespace ct {
namespace {

std::string trim(std::string s) {
    const auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

std::vector<std::string> split(const std::string& line, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string field;
    while (std::getline(ss, field, sep)) out.push_back(trim(field));
    if (!line.empty() && line.back() == sep) out.emplace_back();
    return out;
}

double to_double(const std::string& s, const char* what, std::size_t line) {
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (s.empty() || end != s.c_str() + s.size() || !std::isfinite(v))
        throw std::runtime_error("line " + std::to_string(line) + ": bad " + what + " '" + s + "'");
    return v;
}

bool to_bool(const std::string& v) {
    if (v == "1" || v == "true" || v == "yes") return true;
    if (v == "0" || v == "false" || v == "no") return false;
    throw std::invalid_argument("expected a boolean, got '" + v + "'");
}

double in_range(const std::string& key, double v, double lo, double hi) {
    if (!(v >= lo && v <= hi))
        throw std::invalid_argument(key + " must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return v;
}

}  // namespace

BarSet read_bars_csv(std::istream& in) {
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("bars input is empty");
    std::map<std::string, std::size_t> col;
    const auto header = split(line, ',');
    for (std::size_t i = 0; i < header.size(); ++i) col[header[i]] = i;
    for (const char* need : {"ts", "symbol", "open", "high", "low", "close", "volume"})
        if (!col.count(need)) throw std::runtime_error(std::string("bars header missing column '") + need + "'");

    BarSet out;
    std::map<std::string, int> index;
    std::size_t line_no = 1;
    while (std::getline(in, line)) {
        ++line_no;
        if (trim(line).empty()) continue;
        const auto f = split(line, ',');
        if (f.size() < header.size()) throw std::runtime_error("line " + std::to_string(line_no) + ": too few fields");
        const std::string& sym = f[col["symbol"]];
        auto it = index.find(sym);
        if (it == index.end()) {
            it = index.emplace(sym, static_cast<int>(out.symbols.size())).first;
            out.symbols.push_back(sym);
        }
        Bar b;
        b.ts = static_cast<std::int64_t>(to_double(f[col["ts"]], "ts", line_no));
        b.instrument = it->second;
        b.open = to_double(f[col["open"]], "open", line_no);
        b.high = to_double(f[col["high"]], "high", line_no);
        b.low = to_double(f[col["low"]], "low", line_no);
        b.close = to_double(f[col["close"]], "close", line_no);
        b.volume = to_double(f[col["volume"]], "volume", line_no);
        if (col.count("sentiment") && !f[col["sentiment"]].empty()) b.sentiment = to_double(f[col["sentiment"]], "sentiment", line_no);
        if (col.count("signal") && !f[col["signal"]].empty()) b.signal = to_double(f[col["signal"]], "signal", line_no);
        // Optional annualised volatility forecast for sizing; empty = none (EWMA is used).
        if (col.count("vol") && !f[col["vol"]].empty()) {
            b.vol = to_double(f[col["vol"]], "vol", line_no);
            if (b.vol < 0) throw std::runtime_error("line " + std::to_string(line_no) + ": negative vol forecast");
        }
        if (b.low <= 0 || b.high < b.low || b.open <= 0 || b.close <= 0)
            throw std::runtime_error("line " + std::to_string(line_no) + ": invalid OHLC prices");
        out.bars.push_back(b);
    }
    std::stable_sort(out.bars.begin(), out.bars.end(), [](const Bar& a, const Bar& b) {
        return a.ts != b.ts ? a.ts < b.ts : a.instrument < b.instrument;
    });
    return out;
}

void apply_setting(Config& c, const std::string& raw_key, const std::string& raw_value) {
    const std::string key = trim(raw_key), v = trim(raw_value);
    const auto num = [&](double lo, double hi) { return in_range(key, std::stod(v), lo, hi); };
    static const std::map<std::string, std::function<void(Config&, const std::function<double(double, double)>&, const std::string&)>> table = {
        {"capital", [](Config& c, auto& n, auto&) { c.capital = n(1, 1e12); }},
        {"vol_target", [](Config& c, auto& n, auto&) { c.vol_target = n(0.01, 1.0); }},
        {"periods_per_year", [](Config& c, auto& n, auto&) { c.periods_per_year = n(1, 100000); }},
        {"rules", [](Config& c, auto&, auto& s) { c.rules = parse_rules(s); }},
        {"long_only", [](Config& c, auto&, auto& s) { c.long_only = to_bool(s); }},
        {"fractional", [](Config& c, auto&, auto& s) { c.fractional = to_bool(s); }},
        {"max_leverage", [](Config& c, auto& n, auto&) { c.max_leverage = n(0.01, 10); }},
        {"max_position_weight", [](Config& c, auto& n, auto&) { c.max_position_weight = n(0.001, 10); }},
        {"buffer", [](Config& c, auto& n, auto&) { c.buffer = n(0, 1); }},
        {"slippage_bps", [](Config& c, auto& n, auto&) { c.slippage_bps = n(0, 1000); }},
        {"commission_per_unit", [](Config& c, auto& n, auto&) { c.commission_per_unit = n(0, 100); }},
        {"min_commission", [](Config& c, auto& n, auto&) { c.min_commission = n(0, 1000); }},
        {"impact_coeff", [](Config& c, auto& n, auto&) { c.impact_coeff = n(0, 10); }},
        {"stop_atr_multiple", [](Config& c, auto& n, auto&) { c.stop_atr_multiple = n(0, 50); }},
        {"stop_cooldown", [](Config& c, auto& n, auto&) { c.stop_cooldown = static_cast<int>(n(0, 1000)); }},
        {"atr_period", [](Config& c, auto& n, auto&) { c.atr_period = static_cast<int>(n(1, 1000)); }},
        {"max_drawdown", [](Config& c, auto& n, auto&) { c.max_drawdown = n(0, 1); }},
        {"halt_bars", [](Config& c, auto& n, auto&) { c.halt_bars = static_cast<int>(n(0, 100000)); }},
        {"forecast_correlation", [](Config& c, auto& n, auto&) { c.forecast_correlation = n(0, 1); }},
        {"instrument_correlation", [](Config& c, auto& n, auto&) { c.instrument_correlation = n(0, 1); }},
        {"sentiment_scalar", [](Config& c, auto& n, auto&) { c.sentiment_scalar = n(0, 1000); }},
        {"external_scalar", [](Config& c, auto& n, auto&) { c.external_scalar = n(0, 1000); }},
        {"vol_span", [](Config& c, auto& n, auto&) { c.vol_span = static_cast<int>(n(2, 1000)); }},
        {"min_vol_obs", [](Config& c, auto& n, auto&) { c.min_vol_obs = static_cast<int>(n(2, 1000)); }},
        {"vol_floor", [](Config& c, auto& n, auto&) { c.vol_floor = n(0, 1); }},
        {"risk_free", [](Config& c, auto& n, auto&) { c.risk_free = n(-0.1, 0.5); }},
    };
    const auto it = table.find(key);
    if (it == table.end()) throw std::invalid_argument("unknown setting '" + key + "'");
    it->second(c, num, v);
}

void apply_config_file(Config& c, std::istream& in) {
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line.substr(0, line.find('#')));
        if (line.empty()) continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos) throw std::invalid_argument("config line without '=': " + line);
        apply_setting(c, line.substr(0, eq), line.substr(eq + 1));
    }
}

namespace {

class JsonWriter {
public:
    std::string str() const { return out_.str(); }
    JsonWriter& raw(const std::string& s) { out_ << s; return *this; }
    JsonWriter& key(const std::string& k) { comma(); string(k); out_ << ':'; first_ = true; return *this; }
    JsonWriter& num(double v) {
        comma();
        if (std::isfinite(v)) out_ << std::setprecision(10) << v;
        else out_ << "null";
        return *this;
    }
    JsonWriter& integer(long long v) { comma(); out_ << v; return *this; }
    JsonWriter& boolean(bool v) { comma(); out_ << (v ? "true" : "false"); return *this; }
    JsonWriter& str(const std::string& v) { comma(); string(v); return *this; }
    JsonWriter& open(char c) { comma(); out_ << c; first_ = true; return *this; }
    JsonWriter& close(char c) { out_ << c; first_ = false; return *this; }

private:
    void comma() {
        if (!first_) out_ << ',';
        first_ = false;
    }
    void string(const std::string& s) {
        out_ << '"';
        for (char ch : s) {
            switch (ch) {
                case '"': out_ << "\\\""; break;
                case '\\': out_ << "\\\\"; break;
                case '\n': out_ << "\\n"; break;
                default:
                    if (static_cast<unsigned char>(ch) < 0x20) out_ << ' ';
                    else out_ << ch;
            }
        }
        out_ << '"';
    }
    std::ostringstream out_;
    bool first_ = true;
};

void write_metrics(JsonWriter& w, const Metrics& m) {
    w.open('{');
    w.key("total_return").num(m.total_return).key("cagr").num(m.cagr).key("ann_vol").num(m.ann_vol);
    w.key("sharpe").num(m.sharpe).key("sortino").num(m.sortino).key("max_drawdown").num(m.max_drawdown);
    w.key("calmar").num(m.calmar).key("skew").num(m.skew).key("excess_kurtosis").num(m.kurtosis);
    w.key("psr").num(m.psr).key("win_rate").num(m.win_rate).key("profit_factor").num(m.profit_factor);
    w.key("avg_trade_return").num(m.avg_trade_return).key("exposure").num(m.exposure).key("avg_invested").num(m.avg_invested);
    w.key("num_trades").integer(m.num_trades).key("periods").integer(m.periods);
    w.close('}');
}

}  // namespace

std::string to_json(const BacktestResult& r, const Config& c) {
    JsonWriter w;
    w.open('{');
    w.key("metrics");
    write_metrics(w, r.metrics);
    w.key("benchmark");
    write_metrics(w, r.benchmark);
    w.key("fills").integer(static_cast<long long>(r.fills)).key("total_costs").num(r.total_costs);
    w.key("turnover").num(r.turnover).key("halted").boolean(r.halted).key("kill_switch_trips").integer(r.kill_switch_trips);
    w.key("relative").open('{').key("psr_vs_benchmark").num(r.relative.psr_vs_benchmark);
    w.key("information_ratio").num(r.relative.information_ratio).key("tracking_error").num(r.relative.tracking_error);
    w.key("beta").num(r.relative.beta).key("correlation").num(r.relative.correlation);
    w.key("excess_cagr").num(r.relative.excess_cagr).close('}');
    w.key("equity_curve").open('[');
    for (const auto& p : r.curve) {
        w.open('{').key("ts").integer(p.ts).key("equity").num(p.equity).key("drawdown").num(p.drawdown);
        w.key("gross").num(p.gross).key("benchmark").num(p.benchmark).close('}');
    }
    w.close(']');
    w.key("trades").open('[');
    for (const auto& t : r.trades) {
        w.open('{').key("symbol").str(t.symbol).key("entry_ts").integer(t.entry_ts).key("exit_ts").integer(t.exit_ts);
        w.key("pnl").num(t.pnl).key("return").num(t.ret).key("open").boolean(t.open).close('}');
    }
    w.close(']');
    w.key("targets").open('[');
    for (const auto& t : r.targets) {
        w.open('{').key("symbol").str(t.symbol).key("units").num(t.units).key("weight").num(t.weight);
        w.key("forecast").num(t.forecast).key("price").num(t.price).key("daily_vol").num(t.daily_vol).close('}');
    }
    w.close(']');
    w.key("events").open('[');
    for (const auto& e : r.events) w.open('{').key("ts").integer(e.ts).key("type").str(e.type).key("symbol").str(e.symbol).close('}');
    w.close(']');
    w.key("config").open('{').key("capital").num(c.capital).key("vol_target").num(c.vol_target);
    w.key("long_only").boolean(c.long_only).key("max_leverage").num(c.max_leverage);
    w.key("max_drawdown").num(c.max_drawdown).key("rules").open('[');
    for (const auto& s : c.rules) w.str(s.name);
    w.close(']').close('}');
    w.close('}');
    return w.str();
}

}  // namespace ct
