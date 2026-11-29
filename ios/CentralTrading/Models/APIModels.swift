import Foundation

// Codable mirrors of the Central Trading API (backend/central_trading/api).
// JSON uses snake_case; the decoder converts to camelCase automatically.
// Timestamps are kept as ISO-8601 strings and formatted at display time.

struct AppConfig: Codable {
    struct Flags: Codable {
        let paidSubscriptions: Bool
        let performanceFee: Bool
        let cryptoTrading: Bool
        let bankLinking: Bool
        let liveTrading: Bool
        let googleAuth: Bool
        let tradingKillSwitch: Bool
    }
    struct Providers: Codable {
        let payments: String
        let banking: String
        let llm: String
    }
    let appName: String
    let flags: Flags
    let providers: Providers
    let tiers: [Tier]
    let defaultPerformanceFeePct: Double
}

/// A subscription plan. Served by the backend so prices and limits change
/// without an app update (replaces the old hardcoded SubscriptionTier).
struct Tier: Codable, Identifiable, Hashable {
    let id: String
    let name: String
    let priceUsd: Double
    let tagline: String
    let chatMessagesPerDay: Int?
    let maxStrategies: Int?
    let mlSignals: Bool
    let liveTrading: Bool
    let features: [String]
    let isPaid: Bool
}

struct User: Codable, Identifiable {
    let id: String
    var email: String
    var displayName: String
    var tier: String
    var isMaster: Bool
    var isVip: Bool
    /// Effective performance-fee rate: 0 for the master account, the VIP
    /// override if the master set one, otherwise the default (5%).
    var feePct: Double
    var hasPassword: Bool
    var googleLinked: Bool
    var tradingHalted: Bool
    var createdAt: String
}

struct AuthResult: Codable {
    let status: String  // active | updated | payment_required
    let token: String?
    let user: User?
    let checkoutUrl: String?
}

struct Conversation: Codable, Identifiable, Hashable {
    let id: String
    let title: String
    let updatedAt: String
}

struct ChatMessage: Codable, Identifiable, Equatable {
    let id: String
    let role: String  // user | assistant
    var content: String
    let createdAt: String
}

struct ChatUsage: Codable {
    let used: Int
    let limit: Int?
}

struct StrategySpec: Codable, Hashable {
    let name: String
    let summary: String
    let symbols: [String]
    let style: String
    let riskLevel: String
    let horizon: String
    let useSentiment: Bool
    let useMl: Bool
    let longBias: Bool?  // absent on strategies created before it existed
    let allowShort: Bool
    let maxDrawdownPct: Double
    let stopLossAtr: Double
}

struct Strategy: Codable, Identifiable, Hashable {
    let id: String
    var name: String
    let prompt: String
    let spec: StrategySpec
    var status: String
    var backtestCount: Int
    let createdAt: String
    let lastRebalancedAt: String?
}

struct Metrics: Codable, Hashable {
    let totalReturn: Double
    let cagr: Double
    let annVol: Double
    let sharpe: Double
    let sortino: Double
    let maxDrawdown: Double
    let psr: Double
    let winRate: Double
    let numTrades: Int
    let avgInvested: Double?
}

struct RelativeStats: Codable, Hashable {
    let psrVsBenchmark: Double
    let excessCagr: Double
}

struct PredictionGate: Codable, Hashable {
    let open: Bool
    let auc: Double?
    let calls: Int
    let shareOpen: Double
}

struct CurvePoint: Codable, Hashable {
    let date: String
    let equity: Double
    let benchmark: Double
    let drawdown: Double
}

struct BacktestTrade: Codable, Hashable {
    let symbol: String
    let entryDate: String
    let exitDate: String
    let pnl: Double
    let open: Bool
}

struct Backtest: Codable, Identifiable, Hashable {
    struct Period: Codable, Hashable {
        let start: String?
        let end: String?
    }
    let id: String
    let metrics: Metrics
    let benchmark: Metrics
    let equityCurve: [CurvePoint]
    let trades: [BacktestTrade]
    let deflatedSharpe: Double
    let trials: Int
    let rules: [String]
    let totalCosts: Double
    let halted: Bool
    let period: Period
    let relative: RelativeStats?
    let killSwitchTrips: Int?
    let predictionGate: PredictionGate?
}

struct TrackRecord: Codable, Hashable {
    let calls: Int
    let accuracy: Double?
    let baseRate: Double?
    let auc: Double?
}

struct Prediction: Codable, Identifiable, Hashable {
    struct Driver: Codable, Hashable {
        let factor: String
        let effect: Double
    }
    let symbol: String
    let probUp: Double
    let horizonDays: Int
    let movePct: Double
    let drivers: [Driver]
    let trackRecord: TrackRecord
    let newsSince: String?
    var id: String { symbol }
}

struct PredictionsResponse: Codable {
    let predictions: [Prediction]
    let overall: TrackRecord
    let tradingOnPredictions: Bool
    let historyStart: String
}

struct BacktestSummary: Codable, Identifiable {
    let id: String
}

struct Order: Codable, Identifiable, Hashable {
    let id: String
    let symbol: String
    let side: String
    let qty: Double
    let notional: Double
    let status: String
    let reason: String?
    let createdAt: String
}

struct RebalanceResult: Codable {
    let orders: [Order]
    let halted: Bool
}

struct AccountSummary: Codable {
    struct Info: Codable {
        let equity: Double
        let cash: Double
        let buyingPower: Double
    }
    struct Holding: Codable, Identifiable {
        let symbol: String
        let qty: Double
        let avgPrice: Double
        let marketValue: Double
        let unrealizedPl: Double
        var id: String { symbol }
    }
    let broker: String
    let isPaper: Bool
    let account: Info
    let positions: [Holding]
}

struct BrokerConnection: Codable, Identifiable {
    let id: String
    let provider: String
    let isPaper: Bool
    let label: String
}

struct BankLink: Codable, Identifiable {
    let id: String
    let institution: String
    let mask: String
}

struct LinkToken: Codable {
    let provider: String
    let linkToken: String
}

struct Transfer: Codable, Identifiable {
    let id: String
    let direction: String
    let amount: Double
    let status: String
    let createdAt: String
}

struct FeeInfo: Codable {
    let ratePct: Double
    let enabled: Bool
    let previewFee: Double
    let note: String
}
