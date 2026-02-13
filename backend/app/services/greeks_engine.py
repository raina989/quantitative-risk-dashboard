# backend/app/services/greeks_engine.py
import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict, List, Optional, Tuple
from datetime import datetime

class GreeksEngine:
    """Calculate option Greeks for portfolio positions."""
    
    def __init__(self, risk_free_rate: float = 0.05):
        """
        Initialize Greeks engine.
        
        Args:
            risk_free_rate: Annual risk-free rate (e.g., 0.05 for 5%)
        """
        self.risk_free_rate = risk_free_rate
    
    def calculate_black_scholes_greeks(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,  # in years
        volatility: float,
        option_type: str = 'call'
    ) -> Dict[str, float]:
        """
        Calculate all Greeks using Black-Scholes model.
        
        Args:
            spot: Current price of underlying
            strike: Strike price
            time_to_expiry: Time to expiry in years
            volatility: Implied volatility (annual)
            option_type: 'call' or 'put'
        
        Returns:
            Dictionary with all Greeks and price
        """
        # Prevent division by zero
        if time_to_expiry <= 0:
            if option_type == 'call':
                return {
                    'delta': 1.0,
                    'gamma': 0.0,
                    'vega': 0.0,
                    'theta': 0.0,
                    'rho': 0.0,
                    'price': max(spot - strike, 0)
                }
            else:
                return {
                    'delta': -1.0,
                    'gamma': 0.0,
                    'vega': 0.0,
                    'theta': 0.0,
                    'rho': 0.0,
                    'price': max(strike - spot, 0)
                }
        
        # Calculate d1 and d2
        d1 = (np.log(spot / strike) + 
              (self.risk_free_rate + 0.5 * volatility**2) * time_to_expiry) / \
              (volatility * np.sqrt(time_to_expiry))
        d2 = d1 - volatility * np.sqrt(time_to_expiry)
        
        # Standard normal CDF and PDF
        N_d1 = norm.cdf(d1)
        N_d2 = norm.cdf(d2)
        n_d1 = norm.pdf(d1)  # PDF for gamma and vega
        
        # Price components
        if option_type == 'call':
            # Call option
            price = spot * N_d1 - strike * np.exp(-self.risk_free_rate * time_to_expiry) * N_d2
            delta = N_d1
            rho = strike * time_to_expiry * np.exp(-self.risk_free_rate * time_to_expiry) * N_d2 / 100  # per 1% change
        else:
            # Put option
            price = strike * np.exp(-self.risk_free_rate * time_to_expiry) * norm.cdf(-d2) - spot * norm.cdf(-d1)
            delta = -norm.cdf(-d1)
            rho = -strike * time_to_expiry * np.exp(-self.risk_free_rate * time_to_expiry) * norm.cdf(-d2) / 100
        
        # Greeks common to both calls and puts
        gamma = n_d1 / (spot * volatility * np.sqrt(time_to_expiry))
        vega = spot * n_d1 * np.sqrt(time_to_expiry) / 100  # per 1% vol change
        
        # Theta (annualized, convert to daily)
        if option_type == 'call':
            theta = (-spot * n_d1 * volatility / (2 * np.sqrt(time_to_expiry)) -
                    self.risk_free_rate * strike * np.exp(-self.risk_free_rate * time_to_expiry) * N_d2) / 365
        else:
            theta = (-spot * n_d1 * volatility / (2 * np.sqrt(time_to_expiry)) +
                    self.risk_free_rate * strike * np.exp(-self.risk_free_rate * time_to_expiry) * norm.cdf(-d2)) / 365
        
        return {
            'delta': delta,
            'gamma': gamma,
            'vega': vega,
            'theta': theta,
            'rho': rho,
            'price': price
        }
    
    def calculate_portfolio_greeks(
        self,
        positions: pd.DataFrame,
        market_data: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Calculate aggregate Greeks for entire portfolio.
        
        Args:
            positions: DataFrame with ['instrument_id', 'quantity', 'option_type', 'strike', 'expiry']
            market_data: DataFrame with ['instrument_id', 'spot_price', 'volatility']
        
        Returns:
            Portfolio-level Greeks
        """
        portfolio_greeks = {
            'delta': 0.0,
            'gamma': 0.0,
            'vega': 0.0,
            'theta': 0.0,
            'rho': 0.0
        }
        
        for _, position in positions.iterrows():
            instrument_id = position['instrument_id']
            quantity = position['quantity']
            
            # Get market data
            market_row = market_data[market_data['instrument_id'] == instrument_id]
            if len(market_row) == 0:
                continue
            
            spot = market_row.iloc[0]['spot_price']
            volatility = market_row.iloc[0]['volatility']
            
            # Calculate time to expiry
            expiry_date = pd.to_datetime(position['expiry'])
            today = pd.Timestamp.now()
            time_to_expiry = (expiry_date - today).days / 365.0
            
            if time_to_expiry <= 0:
                continue
            
            # Calculate Greeks for this position
            greeks = self.calculate_black_scholes_greeks(
                spot=spot,
                strike=position['strike'],
                time_to_expiry=time_to_expiry,
                volatility=volatility,
                option_type=position['option_type']
            )
            
            # Aggregate to portfolio level (multiply by quantity)
            for greek in portfolio_greeks.keys():
                portfolio_greeks[greek] += greeks[greek] * quantity
        
        return portfolio_greeks
    
    def calculate_greeks_by_bucket(
        self,
        positions: pd.DataFrame,
        market_data: pd.DataFrame,
        bucket_by: str = 'strike'
    ) -> pd.DataFrame:
        """
        Calculate Greeks bucketed by strike, expiry, or underlying.
        
        Args:
            positions: Position data
            market_data: Market data
            bucket_by: 'strike', 'expiry', or 'underlying'
        
        Returns:
            DataFrame with Greeks by bucket
        """
        results = []
        
        for bucket_value, group in positions.groupby(bucket_by):
            greeks = self.calculate_portfolio_greeks(group, market_data)
            greeks[bucket_by] = bucket_value
            results.append(greeks)
        
        return pd.DataFrame(results)
    
    def calculate_gamma_exposure(
        self,
        positions: pd.DataFrame,
        market_data: pd.DataFrame,
        spot_range: tuple = (-0.10, 0.10),
        n_points: int = 50
    ) -> pd.DataFrame:
        """
        Calculate gamma exposure profile across spot price range.
        
        Useful for understanding P&L sensitivity to spot moves.
        """
        # Get base spot price (assume single underlying for simplicity)
        base_spot = market_data.iloc[0]['spot_price']
        
        # Generate spot price range
        spot_multipliers = np.linspace(1 + spot_range[0], 1 + spot_range[1], n_points)
        
        results = []
        for multiplier in spot_multipliers:
            new_spot = base_spot * multiplier
            
            # Create temporary market data with new spot
            temp_market = market_data.copy()
            temp_market['spot_price'] = new_spot
            
            # Calculate portfolio Greeks at this spot
            greeks = self.calculate_portfolio_greeks(positions, temp_market)
            
            results.append({
                'spot_price': new_spot,
                'spot_change_pct': (multiplier - 1) * 100,
                'gamma': greeks['gamma'],
                'delta': greeks['delta']
            })
        
        return pd.DataFrame(results)