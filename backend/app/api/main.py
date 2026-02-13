# backend/app/api/main.py
from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from typing import List, Optional, Dict
import redis.asyncio as redis
from datetime import datetime, timedelta
import uvicorn
import json

from ..models.database import (
    get_db, engine, Base, SessionLocal,
    Strategy, Position, RiskMetric, Alert
)
from ..services.var_engine import VaREngine
from ..services.greeks_engine import GreeksEngine
from ..services.sharpe_analyzer import SharpeAnalyzer
from ..services.alert_manager import AlertManager
from ..services.capacity_estimator import CapacityEstimator

# Lifespan manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("Starting up Quantitative Risk API...")
    Base.metadata.create_all(bind=engine)
    
    # Redis connection
    app.state.redis = await redis.from_url("redis://localhost:6379", decode_responses=True)
    
    # Initialize services
    app.state.alert_manager = AlertManager()
    
    yield
    
    # Shutdown
    await app.state.redis.close()
    print("Shutting down...")

# Create FastAPI app
app = FastAPI(
    title="Quantitative Risk API",
    description="Enterprise risk management API",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Health check
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }

# ============ VaR Endpoints ============

@app.get("/api/v1/var/{portfolio_id}")
async def calculate_var(
    portfolio_id: str,
    confidence: float = 0.95,
    method: str = "historical",
    horizon: int = 1,
    db = Depends(get_db)
):
    """Calculate VaR for a portfolio."""
    cache_key = f"var:{portfolio_id}:{confidence}:{method}:{horizon}"
    
    # Try cache
    cached = await app.state.redis.get(cache_key)
    if cached:
        return JSONResponse(content=json.loads(cached))
    
    # Get portfolio positions
    positions = db.query(Position).filter(Position.portfolio_id == portfolio_id).all()
    
    if not positions:
        raise HTTPException(status_code=404, detail="Portfolio not found")
    
    # Get historical prices (simplified - would load from DB)
    # ... price loading logic
    
    # Calculate VaR
    portfolio_df = pd.DataFrame([{
        'instrument_id': p.instrument_id,
        'quantity': p.quantity,
        'current_price': p.current_price
    } for p in positions])
    
    # ... VaR calculation
    
    result = {
        "portfolio_id": portfolio_id,
        "confidence": confidence,
        "method": method,
        "horizon": horizon,
        "var": 1500000,  # Placeholder
        "expected_shortfall": 2100000,
        "timestamp": datetime.now().isoformat()
    }
    
    # Cache for 1 minute
    await app.state.redis.setex(cache_key, 60, json.dumps(result))
    
    return result

# ============ Strategy Endpoints ============

@app.get("/api/v1/strategies")
async def get_strategies(db = Depends(get_db)):
    """Get all strategies."""
    strategies = db.query(Strategy).all()
    return [
        {
            "id": s.id,
            "name": s.name,
            "type": s.type,
            "aum": s.aum,
            "inception_date": s.inception_date,
            "status": s.status
        }
        for s in strategies
    ]

@app.get("/api/v1/strategies/{strategy_id}/sharpe")
async def get_strategy_sharpe(
    strategy_id: int,
    periods_per_year: int = 252,
    db = Depends(get_db)
):
    """Calculate Sharpe ratio for a strategy."""
    # Get returns
    positions = db.query(Position).filter(Position.strategy_id == strategy_id).all()
    
    # Calculate returns (simplified)
    analyzer = SharpeAnalyzer(risk_free_rate=0.03)
    
    # Placeholder returns
    returns = pd.Series(np.random.normal(0.0005, 0.01, 252))
    
    sharpe = analyzer.calculate_sharpe(returns, periods_per_year)
    significance = analyzer.sharpe_significance_test(returns)
    
    return {
        "strategy_id": strategy_id,
        "sharpe_ratio": sharpe["sharpe_ratio"],
        "annual_return": sharpe["mean_return"],
        "annual_volatility": sharpe["volatility"],
        "p_value": significance["p_value"],
        "significant": significance["significant_5pct"]
    }

@app.get("/api/v1/strategies/{strategy_id}/drawdowns")
async def get_strategy_drawdowns(
    strategy_id: int,
    db = Depends(get_db)
):
    """Get drawdown analysis for a strategy."""
    from ..services.drawdown_analyzer import DrawdownAnalyzer
    
    analyzer = DrawdownAnalyzer()
    
    # Placeholder returns
    returns = pd.Series(np.random.normal(0.0005, 0.01, 1000))
    
    metrics = analyzer.calculate_drawdown_metrics(returns)
    periods = analyzer.get_drawdown_periods(analyzer.calculate_drawdowns(returns))
    
    return {
        "strategy_id": strategy_id,
        "metrics": metrics,
        "drawdown_periods": periods.to_dict('records') if not periods.empty else []
    }

@app.get("/api/v1/strategies/{strategy_id}/capacity")
async def estimate_strategy_capacity(
    strategy_id: int,
    turnover: float = 0.2,
    max_impact_bps: float = 50,
    db = Depends(get_db)
):
    """Estimate capacity for a strategy."""
    estimator = CapacityEstimator()
    
    # Get positions
    positions = db.query(Position).filter(Position.strategy_id == strategy_id).all()
    
    # Sample ADV data (would come from market data)
    adv = 5_000_000
    price = 100
    
    capacity = estimator.estimate_capacity_single_asset(
        avg_daily_volume=adv,
        price=price,
        turnover=turnover,
        max_impact_bps=max_impact_bps
    )
    
    return {
        "strategy_id": strategy_id,
        "capacity": capacity["asset_capacity"],
        "max_position_value": capacity["max_position_value"],
        "estimated_impact": capacity["estimated_impact_at_capacity"],
        "turnover": turnover,
        "max_impact_bps": max_impact_bps
    }

# ============ Correlation Endpoints ============

@app.post("/api/v1/correlation/matrix")
async def calculate_correlation_matrix(
    strategy_ids: List[int],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
):
    """Calculate correlation matrix for multiple strategies."""
    from ..services.correlation_analyzer import CorrelationAnalyzer
    
    analyzer = CorrelationAnalyzer()
    
    # Get returns for each strategy
    returns_dict = {}
    for sid in strategy_ids:
        # Placeholder returns
        returns_dict[f"Strategy_{sid}"] = pd.Series(
            np.random.normal(0.0005, 0.01, 500)
        )
    
    returns_df = pd.DataFrame(returns_dict)
    corr_matrix = analyzer.calculate_correlation_matrix(returns_df)
    
    return {
        "strategies": strategy_ids,
        "correlation_matrix": corr_matrix.to_dict(),
        "timestamp": datetime.now().isoformat()
    }

@app.post("/api/v1/correlation/clustering")
async def perform_clustering(
    strategy_ids: List[int],
    n_clusters: int = 3
):
    """Perform hierarchical clustering on strategies."""
    from ..services.correlation_analyzer import CorrelationAnalyzer
    
    analyzer = CorrelationAnalyzer()
    
    returns_dict = {}
    for sid in strategy_ids:
        returns_dict[f"Strategy_{sid}"] = pd.Series(
            np.random.normal(0.0005, 0.01, 500)
        )
    
    returns_df = pd.DataFrame(returns_dict)
    
    result = analyzer.hierarchical_clustering(
        returns_df,
        n_clusters=n_clusters
    )
    
    return {
        "strategies": strategy_ids,
        "clusters": result["clusters"].to_dict('records'),
        "n_clusters": n_clusters
    }

# ============ Alert Endpoints ============

@app.get("/api/v1/alerts")
async def get_alerts(
    portfolio_id: Optional[str] = None,
    severity: Optional[str] = None,
    status: Optional[str] = "active",
    db = Depends(get_db)
):
    """Get alerts with filters."""
    query = db.query(Alert)
    
    if portfolio_id:
        query = query.filter(Alert.portfolio_id == portfolio_id)
    
    if severity:
        query = query.filter(Alert.severity == severity)
    
    if status:
        query = query.filter(Alert.status == status)
    
    alerts = query.order_by(Alert.created_at.desc()).limit(100).all()
    
    return [
        {
            "id": a.id,
            "alert_id": a.alert_id,
            "severity": a.severity,
            "type": a.alert_type,
            "message": a.message,
            "created_at": a.created_at,
            "status": a.status,
            "portfolio_id": a.portfolio_id,
            "strategy_name": a.strategy_name
        }
        for a in alerts
    ]

@app.post("/api/v1/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(
    alert_id: str,
    user: str,
    comment: Optional[str] = None,
    db = Depends(get_db)
):
    """Acknowledge an alert."""
    alert = db.query(Alert).filter(Alert.alert_id == alert_id).first()
    
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    alert.status = "acknowledged"
    alert.acknowledged_at = datetime.now()
    alert.acknowledged_by = user
    
    db.commit()
    
    return {"status": "success", "alert_id": alert_id}

@app.post("/api/v1/alerts/{alert_id}/resolve")
async def resolve_alert(
    alert_id: str,
    resolution_notes: str,
    user: str,
    db = Depends(get_db)
):
    """Resolve an alert."""
    alert = db.query(Alert).filter(Alert.alert_id == alert_id).first()
    
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    alert.status = "resolved"
    alert.resolved_at = datetime.now()
    alert.resolution_notes = resolution_notes
    
    db.commit()
    
    return {"status": "success", "alert_id": alert_id}

# ============ Risk Metrics Endpoints ============

@app.get("/api/v1/risk/portfolio/{portfolio_id}/summary")
async def get_portfolio_risk_summary(
    portfolio_id: str,
    db = Depends(get_db)
):
    """Get comprehensive risk summary for a portfolio."""
    cache_key = f"risk_summary:{portfolio_id}"
    
    cached = await app.state.redis.get(cache_key)
    if cached:
        return JSONResponse(content=json.loads(cached))
    
    # Get positions
    positions = db.query(Position).filter(Position.portfolio_id == portfolio_id).all()
    
    # Calculate metrics
    portfolio_value = sum(p.quantity * p.current_price for p in positions)
    
    # VaR (simplified)
    var_95 = portfolio_value * 0.015
    var_99 = portfolio_value * 0.025
    
    # Greeks (simplified)
    delta = sum(p.quantity * p.current_price * getattr(p, 'delta', 1.0) for p in positions)
    
    result = {
        "portfolio_id": portfolio_id,
        "timestamp": datetime.now().isoformat(),
        "portfolio_value": portfolio_value,
        "var_95": var_95,
        "var_99": var_99,
        "expected_shortfall": var_95 * 1.4,
        "delta": delta,
        "gamma": 0,
        "vega": 0,
        "n_positions": len(positions),
        "concentration_risk": max((p.quantity * p.current_price) / portfolio_value for p in positions) if positions else 0
    }
    
    # Cache for 30 seconds
    await app.state.redis.setex(cache_key, 30, json.dumps(result, default=str))
    
    return result

# ============ Market Data Endpoints ============

@app.get("/api/v1/market/volatility")
async def get_market_volatility(
    index: str = "SPX",
    days: int = 30
):
    """Get market volatility data."""
    # Placeholder - would fetch from market data provider
    dates = pd.date_range(end=datetime.now(), periods=days)
    vol_values = 15 + 5 * np.sin(np.arange(days) * 0.2) + np.random.normal(0, 1, days)
    
    return {
        "index": index,
        "dates": [d.isoformat() for d in dates],
        "volatility": vol_values.tolist(),
        "current_vol": vol_values[-1],
        "historical_avg": vol_values.mean()
    }

# Run with: uvicorn backend.app.api.main:app --reload
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)