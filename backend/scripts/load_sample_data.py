# backend/scripts/load_sample_data.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal, engine, Base, Strategy, Position
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

def load_sample_data():
    """Load sample data for demonstration."""
    print("📊 Loading sample data...")
    
    db = SessionLocal()
    
    try:
        # Create tables if they don't exist
        Base.metadata.create_all(bind=engine)
        
        # Check if data already exists
        if db.query(Strategy).count() > 0:
            print("✅ Sample data already exists, skipping...")
            return
        
        # Create sample strategies
        strategies = [
            Strategy(
                name="Trend_Following",
                type="Trend",
                aum=50_000_000,
                inception_date=datetime.now() - timedelta(days=365),
                status="active"
            ),
            Strategy(
                name="Mean_Reversion",
                type="Mean Reversion",
                aum=30_000_000,
                inception_date=datetime.now() - timedelta(days=365),
                status="active"
            ),
            Strategy(
                name="Momentum",
                type="Momentum",
                aum=40_000_000,
                inception_date=datetime.now() - timedelta(days=365),
                status="active"
            ),
            Strategy(
                name="Arbitrage",
                type="Arbitrage",
                aum=20_000_000,
                inception_date=datetime.now() - timedelta(days=365),
                status="active"
            ),
            Strategy(
                name="Carry_Trade",
                type="Carry",
                aum=35_000_000,
                inception_date=datetime.now() - timedelta(days=365),
                status="active"
            )
        ]
        
        db.add_all(strategies)
        db.commit()
        
        print(f"✅ Loaded {len(strategies)} strategies")
        
    except Exception as e:
        print(f"❌ Error loading sample data: {e}")
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    load_sample_data()
    print("✅ Sample data loading complete!")