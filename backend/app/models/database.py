# backend/app/models/database.py
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey, JSON, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import os

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://risk_user:risk_pass@localhost:5432/risk_dashboard")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Strategy(Base):
    __tablename__ = "strategies"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True)
    type = Column(String)
    aum = Column(Float, default=0)
    inception_date = Column(DateTime, default=datetime.now)
    status = Column(String, default="active")
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)
    
    positions = relationship("Position", back_populates="strategy")
    risk_metrics = relationship("RiskMetric", back_populates="strategy")

class Position(Base):
    __tablename__ = "positions"
    
    id = Column(Integer, primary_key=True, index=True)
    strategy_id = Column(Integer, ForeignKey("strategies.id"))
    portfolio_id = Column(String, index=True)
    instrument_id = Column(String, index=True)
    instrument_type = Column(String)
    quantity = Column(Float)
    current_price = Column(Float)
    position_value = Column(Float)
    delta = Column(Float, nullable=True)
    gamma = Column(Float, nullable=True)
    vega = Column(Float, nullable=True)
    theta = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)
    
    strategy = relationship("Strategy", back_populates="positions")

class RiskMetric(Base):
    __tablename__ = "risk_metrics"
    
    id = Column(Integer, primary_key=True, index=True)
    strategy_id = Column(Integer, ForeignKey("strategies.id"))
    portfolio_id = Column(String, index=True)
    timestamp = Column(DateTime, default=datetime.now, index=True)
    
    # VaR metrics
    var_95 = Column(Float)
    var_99 = Column(Float)
    expected_shortfall = Column(Float)
    
    # Greeks
    delta = Column(Float)
    gamma = Column(Float)
    vega = Column(Float)
    theta = Column(Float)
    rho = Column(Float)
    
    # Performance
    sharpe_ratio = Column(Float)
    annual_return = Column(Float)
    annual_volatility = Column(Float)
    max_drawdown = Column(Float)
    
    # Capacity
    current_aum = Column(Float)
    capacity_estimate = Column(Float)
    
    strategy = relationship("Strategy", back_populates="risk_metrics")

class Alert(Base):
    __tablename__ = "alerts"
    
    id = Column(Integer, primary_key=True, index=True)
    alert_id = Column(String, unique=True, index=True)
    alert_type = Column(String, index=True)
    severity = Column(String, index=True)
    portfolio_id = Column(String, index=True)
    strategy_name = Column(String)
    message = Column(String)
    details = Column(JSON)
    status = Column(String, default="active", index=True)
    
    created_at = Column(DateTime, default=datetime.now, index=True)
    acknowledged_at = Column(DateTime, nullable=True)
    acknowledged_by = Column(String, nullable=True)
    resolved_at = Column(DateTime, nullable=True)
    resolution_notes = Column(String, nullable=True)
    expiry = Column(DateTime, nullable=True)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()