// I/O: CSV bars in, config key=value pairs, JSON results out.
//
// The engine has no third-party dependencies on purpose: it builds anywhere
// CMake and a C++20 compiler exist (laptop, CI, a slim Docker stage), and
// the wire formats are simple enough that a JSON library would be overkill.
#pragma once

#include <istream>
#include <map>
#include <string>
#include <vector>

#include "ct/backtester.hpp"
#include "ct/types.hpp"

namespace ct {

struct BarSet {
    std::vector<Bar> bars;  // sorted by (ts, instrument)
    std::vector<std::string> symbols;
};

// Header must include ts,symbol,open,high,low,close,volume; sentiment and
// signal are optional. Throws std::runtime_error on malformed input.
BarSet read_bars_csv(std::istream& in);

// Applies "key=value" settings to a config. Throws on unknown keys so a typo
// in a risk limit can never be silently ignored.
void apply_setting(Config& config, const std::string& key, const std::string& value);
void apply_config_file(Config& config, std::istream& in);

std::string to_json(const BacktestResult& result, const Config& config);

}  // namespace ct
