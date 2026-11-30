import Foundation

// Codable mirrors of the v2 API (routers markets, auto, practice,
// strategy_chat, portfolio, options). Almost every field is optional: the
// backend omits or nulls values while a model is still being built, when a
// price is unavailable, or for objects created before a field existed, and a
// missing number must never make a whole screen fail to decode.
//
// Units, as the backend sends them:
//   percent points (1.5 = 1.5%): market change_pct, portfolio *_pct,
//     trader pnl_pct, practice return_pct / unrealized_pnl_pct
//   fractions (0.015 = 1.5%): model track records, backtest metrics,
//     max_drawdown, option implied/forecast vol, premium, weights, regime

// MARK: - Shared

struct PricePoint: Codable, Hashable {
    let t: String
    let price: Double
}

struct Driver: Codable, Hashable {
    let factor: String
    let value: Double?
    let effect: String?  // "+" | "-"
}

struct Pick: Codable, Hashable, Identifiable {
    let symbol: String
    let name: String?
    let score: Double?
    let rank: Int?
    let percentile: Double?
    let expectedEdgeAnnual: Double?
    let drivers: [Driver]?
    var id: String { symbol }
}

struct ManagedBy: Codable, Hashable {
    let type: String  // auto | practice | strategy
    let id: String
    let name: String?
}

/// An order as the v2 endpoints return it (portfolio activity, trader and practice details).
struct TradeOrder: Codable, Hashable, Identifiable {
    let id: String
    let symbol: String
    let side: String
    let qty: Double?
    let notional: Double?
    let price: Double?
    let status: String
    let reason: String?
    let assetClass: String?
    let createdAt: String?
    let strategy: ManagedBy?
    let cashOut: Bool?
}

// MARK: - Markets

struct MarketRow: Codable, Hashable, Identifiable {
    let symbol: String
    let name: String?
    let exchange: String?
    let price: Double?
    let changePct: Double?
    let volume: Double?
    let dollarVolume: Double?
    let prevClose: Double?
    let optionsEnabled: Bool?
    let score: Double?
    let rank: Int?
    var id: String { symbol }
}

struct MarketPage: Codable {
    let asOf: String?
    let assetClass: String?
    let total: Int
    let modelRanked: Bool?
    let rows: [MarketRow]
}

struct Quote: Codable {
    let symbol: String
    let name: String?
    let assetClass: String?
    let price: Double?
    let changePct: Double?
    let prevClose: Double?
    let optionsEnabled: Bool?
    let points: [PricePoint]
    let pick: Pick?
}

// MARK: - Auto-trader models

struct ModelTrackRecord: Codable, Hashable {
    let meanIc: Double?
    let tStat: Double?
    let hitRate: Double?
    let periods: Int?
    let longShortAnnual: Double?
    let topMinusUniverseAnnual: Double?
    let topBeatUniverseRate: Double?
}

struct ModelInfo: Codable, Hashable, Identifiable {
    let name: String
    let meanIc: Double?
    let tStat: Double?
    var id: String { name }
}

struct Regime: Codable, Hashable {
    let riskOn: Bool?
    let btc28D: Double?
    let btcVsMa50: Double?
    let exposure: Double?
    let reason: String?
    let rule: String?
}

struct PerfMetrics: Codable, Hashable {
    let totalReturn: Double?
    let cagr: Double?
    let sharpe: Double?
    let maxDrawdown: Double?
    let excessCagrVsBenchmark: Double?
}

struct ModelStatus: Codable {
    struct BacktestSummary: Codable {
        let metrics: PerfMetrics?
        let benchmarkMetrics: PerfMetrics?
        let universeMetrics: PerfMetrics?
    }
    let asOf: String?
    let modelUsed: String?  // ml_ensemble | factor_rules | index
    let skill: Bool?
    /// Index mode: no method has beaten the market, so the trader holds this fund.
    let indexSymbol: String?
    let indexReason: String?
    let universeSize: Int?
    let models: [ModelInfo]?
    let trackRecord: ModelTrackRecord?
    let picks: [Pick]?
    let regime: Regime?
    let benchmark: String?
    let factorRule: String?
    let backtestSummary: BacktestSummary?
    let running: Bool?
    let stale: Bool?
    let error: String?
    let message: String?
}

struct AutoBacktest: Codable {
    struct Point: Codable, Hashable {
        let date: String
        let equity: Double?
        let benchmark: Double?
        let universe: Double?
    }
    let asOf: String?
    let curve: [Point]?
    let metrics: PerfMetrics?
    let benchmarkMetrics: PerfMetrics?
    let universeMetrics: PerfMetrics?
    let benchmark: String?
    let notes: [String]?
    let running: Bool?
    let message: String?
}

struct AutoSettings: Codable, Hashable {
    var allocation: Double
    var riskLevel: String?
    var maxPositions: Int?
    var maxPositionPct: Double?
    var exclude: [String]?
    var rebalanceDays: Int?

    var body: [String: Any] {
        var d: [String: Any] = ["allocation": allocation]
        if let riskLevel { d["risk_level"] = riskLevel }
        if let maxPositions { d["max_positions"] = maxPositions }
        if let maxPositionPct { d["max_position_pct"] = maxPositionPct }
        if let exclude { d["exclude"] = exclude }
        if let rebalanceDays { d["rebalance_days"] = rebalanceDays }
        return d
    }
}

struct TraderHolding: Codable, Hashable, Identifiable {
    let symbol: String
    let qty: Double?
    let price: Double?
    let value: Double?
    let weight: Double?
    let avgCost: Double?
    let pnl: Double?
    let rank: Int?
    let drivers: [Driver]?
    var id: String { symbol }
}

struct AutoTrader: Codable, Hashable, Identifiable {
    let id: String
    let assetClass: String
    let status: String
    let settings: AutoSettings
    let holdings: [TraderHolding]?
    let value: Double?
    let cash: Double?
    let equity: Double?
    let startedValue: Double?
    let pnl: Double?
    let pnlPct: Double?
    let volTarget: Double?
    let createdAt: String?
    let lastRebalancedAt: String?
    let nextRebalanceDue: Bool?
    let orders: [TradeOrder]?
    let message: String?
}

// MARK: - Practice strategies

struct ProgramSummary: Codable, Hashable {
    struct Leg: Codable, Hashable { let symbol: String }
    let legs: [Leg]?
    let readback: [String]?
    let unsupported: [String]?
    let assumptions: [String]?
}

struct PracticeCompile: Codable {
    let program: ProgramSummary?
    let readback: [String]?
    let unsupported: [String]?
    let assumptions: [String]?
    let compiler: String?
}

struct LegState: Codable, Hashable {
    let status: String?  // waiting | holding | sold
    let qty: Double?
    let entryPrice: Double?
    let entryDate: String?
    let exitPrice: Double?
    let exitDate: String?
    let exitReason: String?
    let realizedPnl: Double?
    let lastPrice: Double?
    let lastError: String?
}

struct PracticeBacktest: Codable, Hashable {
    struct Point: Codable, Hashable {
        let date: String
        let equity: Double
        let buyHold: Double?
    }
    struct Summary: Codable, Hashable {
        let startValue: Double?
        let endValue: Double?
        let returnPct: Double?
        let buyHoldReturnPct: Double?
        let maxDrawdown: Double?
        let trades: Int?
    }
    let curve: [Point]?
    let summary: Summary?
    let notes: [String]?
    let years: Int?
}

struct PracticeLegLive: Codable, Hashable, Identifiable {
    let symbol: String
    let status: String?
    let qty: Double?
    let entryPrice: Double?
    let realizedPnl: Double?
    let exitReason: String?
    let lastError: String?
    let price: Double?
    let value: Double?
    let unrealizedPnl: Double?
    let unrealizedPnlPct: Double?
    var id: String { symbol }
}

struct PracticeTotals: Codable, Hashable {
    let invested: Double?
    let value: Double?
    let unrealizedPnl: Double?
    let realizedPnl: Double?
}

struct PracticeStrategy: Codable, Hashable, Identifiable {
    let id: String
    let name: String
    let assetClass: String
    let instructions: String?
    let program: ProgramSummary?
    let status: String  // draft | active | paused | finished
    let state: [String: LegState]?
    let backtest: PracticeBacktest?
    let createdAt: String?
    let lastRunAt: String?
    // Detail-only fields.
    let orders: [TradeOrder]?
    let legs: [PracticeLegLive]?
    let totals: PracticeTotals?
    let message: String?
    let notes: [String]?
}

// MARK: - Strategy chat

struct ChatProposal: Codable, Hashable, Identifiable {
    let id: String
    let summary: String?
    let changes: [String]?
    let status: String?  // pending | applied | dismissed
}

struct StrategyChatMessage: Codable, Hashable, Identifiable {
    let id: String
    let role: String
    let content: String
    let proposalId: String?
    var proposal: ChatProposal?
    let createdAt: String?
}

struct StrategyChatHistory: Codable { let messages: [StrategyChatMessage] }

struct StrategyChatReply: Codable {
    let messages: [StrategyChatMessage]
    let reply: String?
    let proposal: ChatProposal?
}

struct DismissResult: Codable { let dismissed: Bool?; let proposal: ChatProposal? }

// MARK: - Portfolio

struct PortfolioPosition: Codable, Hashable, Identifiable {
    let symbol: String
    let assetClass: String?
    let qty: Double
    let avgPrice: Double?
    let price: Double?
    let marketValue: Double?
    let unrealizedPl: Double?
    let unrealizedPlPct: Double?
    let managedBy: ManagedBy?
    var id: String { symbol }
}

struct RunningItem: Codable, Hashable, Identifiable {
    let type: String
    let id: String
    let name: String?
    let assetClass: String?
}

struct PortfolioSummary: Codable {
    let broker: String?
    let isPaper: Bool?
    let asOf: String?
    let equity: Double
    let cash: Double?
    let buyingPower: Double?
    let invested: Double?
    let unrealizedPl: Double?
    let dayChange: Double?
    let dayChangePct: Double?
    let positions: [PortfolioPosition]?
    let strategiesRunning: Int?
    let running: [RunningItem]?
    let marketOpen: Bool?
}

/// One `data:` event of `/portfolio/stream`. Tick events also decode as a `PortfolioSummary`.
struct PortfolioEvent: Codable {
    let type: String  // tick | activity | error
    let ts: String?
    let order: TradeOrder?
    let message: String?
    let fatal: Bool?
}

struct EquityPoint: Codable, Hashable {
    let t: String
    let equity: Double
}

struct PortfolioHistory: Codable {
    let range: String?
    let points: [EquityPoint]
    let change: Double?
    let changePct: Double?
}

struct ActivityResponse: Codable { let orders: [TradeOrder] }

struct CashOutResult: Codable {
    let orders: [TradeOrder]?
    let blocked: Bool?
    let cash: Double?
    let equity: Double?
    let message: String?
}

// MARK: - Options

struct AutoTraderNote: Codable, Hashable {
    let available: Bool?
    let reason: String?
}

struct VolRow: Codable, Hashable, Identifiable {
    let symbol: String
    let name: String?
    let price: Double?
    let atmIv: Double?
    let ivSource: String?
    let forecastVol: Double?
    let forecastModel: String?
    let premium: Double?
    let signal: String?
    let signalText: String?
    var id: String { symbol }
}

struct OptionsScan: Codable {
    let asOf: String?
    let rows: [VolRow]
    let autoTrader: AutoTraderNote?
}

struct OptionLeg: Codable, Hashable {
    let symbol: String
    let kind: String?
    let strike: Double?
    let expiry: String?
    let bid: Double?
    let ask: Double?
    let mid: Double?
    let delta: Double?
    let side: String?
    let ratioQty: Int?
}

struct OrderLeg: Codable, Hashable {
    let symbol: String
    let side: String
    let ratioQty: Int?
}

struct SpreadCandidate: Codable, Hashable {
    struct Order: Codable, Hashable {
        let symbol: String
        let intent: String?
        let qty: Int?
        let limitPrice: Double
        let legs: [OrderLeg]
    }
    struct TextNote: Codable, Hashable { let text: String? }
    let structure: String?
    let source: String?
    let underlying: String?
    let expiry: String?
    let dte: Int?
    let legs: [OptionLeg]?
    let width: Double?
    let creditMid: Double?
    let maxProfit: Double?
    let maxLoss: Double?
    let breakeven: Double?
    let chanceOfProfit: Double?
    let meetsMinCredit: Bool?
    let management: TextNote?
    let sizing: TextNote?
    let order: Order?
    let explanation: [String]?
}

struct OptionsOutlook: Codable {
    struct Decision: Codable { let sellPremium: Bool?; let reasons: [String]?; let rule: String? }
    struct Term: Codable { let vix: Double?; let vix3m: Double?; let state: String?; let index: String? }
    struct Accuracy: Codable { let days: Int?; let summary: String?; let modelName: String?; let beatsNaive: Bool?; let error: String? }
    let symbol: String
    let dataSource: String?
    let price: Double?
    let volatility: VolRow?
    let termStructure: Term?
    let decision: Decision?
    let candidate: SpreadCandidate?
    let candidateNote: String?
    let accuracy: Accuracy?
    let researchNote: String?
    let autoTrader: AutoTraderNote?
}

struct OptionsTradeResult: Codable {
    struct Risk: Codable { let maxLoss: Double?; let maxProfit: Double?; let breakevens: [Double]? }
    let status: String?
    let reason: String?
    let structure: String?
    let qty: Int?
    let isPaper: Bool?
    let risk: Risk?
    let notes: [String]?
}

struct OptionsPositions: Codable {
    struct Account: Codable { let optionsLevel: Int?; let canTradeSpreads: Bool? }
    struct Group: Codable, Hashable, Identifiable {
        let underlying: String
        let expiry: String
        let dte: Int?
        let legs: [String]
        let marketValue: Double?
        let unrealizedPl: Double?
        var id: String { "\(underlying)-\(expiry)" }
    }
    let connected: Bool?
    let broker: String?
    let isPaper: Bool?
    let account: Account?
    let groups: [Group]?
    let message: String?
}

struct OptionsResearch: Codable {
    struct Point: Codable, Hashable { let date: String; let equity: Double }
    struct Strategy: Codable, Hashable, Identifiable {
        let id: String
        let name: String
        let description: String?
        let metrics: PerfMetrics?
        let curve: [Point]?
        let error: String?
    }
    struct Benchmark: Codable { let name: String?; let metrics: PerfMetrics?; let curve: [Point]? }
    struct Validation: Codable {
        struct PutIndex: Codable {
            struct Numbers: Codable { let cagr: Double?; let maxDrawdown: Double? }
            let what: String?
            let period: String?
            let simulated: Numbers?
            let actual: Numbers?
            let monthlyReturnCorrelation: Double?
        }
        let putIndex: PutIndex?
    }
    let symbol: String
    let dataSource: String?
    let strategies: [Strategy]?
    let benchmark: Benchmark?
    let validation: Validation?
    let conclusion: [String]?
    let notes: [String]?
}
