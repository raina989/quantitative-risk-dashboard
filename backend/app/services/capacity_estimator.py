# backend/app/services/capacity_estimator.py
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy.optimize import minimize_scalar

class CapacityEstimator:
    """Strategy capacity estimation with market impact models."""
    
    def __init__(
        self,
        market_impact_model: str = 'square_root',
        liquidity_multiple: float = 0.1,
        turnover_model: str = 'constant'
    ):
        """
        Initialize capacity estimator.
        
        Args:
            market_impact_model: 'linear', 'square_root', 'power'
            liquidity_multiple: Fraction of ADV tradeable without excess impact
            turnover_model: 'constant' or 'volume_scaled'
        """
        self.market_impact_model = market_impact_model
        self.liquidity_multiple = liquidity_multiple
        self.turnover_model = turnover_model
    
    def calculate_market_impact(
        self,
        trade_size: float,
        avg_daily_volume: float,
        volatility: float = 0.02,
        spread: float = 0.001
    ) -> Dict[str, float]:
        """
        Calculate estimated market impact cost.
        
        Args:
            trade_size: Number of shares/units to trade
            avg_daily_volume: Average daily trading volume
            volatility: Daily volatility (default 2%)
            spread: Bid-ask spread (default 0.1%)
        
        Returns:
            Dictionary with market impact metrics
        """
        participation_rate = trade_size / avg_daily_volume
        
        if self.market_impact_model == 'linear':
            # Linear model: Impact = a * (participation)
            impact = 0.1 * participation_rate
            
        elif self.market_impact_model == 'square_root':
            # Square root model: Impact = k * σ * sqrt(participation)
            k = 0.5  # Typical constant
            impact = k * volatility * np.sqrt(participation_rate)
            
        elif self.market_impact_model == 'power':
            # Power law: Impact = k * (participation)^β
            k = 0.2
            beta = 0.6
            impact = k * (participation_rate ** beta)
            
        else:
            raise ValueError(f"Unknown model: {self.market_impact_model}")
        
        # Total cost includes spread and impact
        total_cost = impact + spread / 2  # Half spread each way
        
        return {
            'participation_rate': participation_rate,
            'market_impact_pct': impact * 100,
            'spread_cost_pct': spread * 100,
            'total_cost_pct': total_cost * 100,
            'total_cost_dollars': total_cost * trade_size * 100,  # Assuming $100 stock
            'model': self.market_impact_model
        }
    
    def estimate_capacity_single_asset(
        self,
        avg_daily_volume: float,
        price: float,
        turnover: float = 0.2,  # Daily turnover as fraction of AUM
        max_impact_bps: float = 50,  # Maximum acceptable impact in basis points
        volatility: float = 0.02,
        spread: float = 0.001,
        position_limit_pct: float = 0.05  # Max % of ADV
    ) -> Dict[str, float]:
        """
        Estimate capacity for a single asset.
        
        Args:
            avg_daily_volume: Average daily trading volume
            price: Current stock price
            turnover: Daily turnover as % of AUM
            max_impact_bps: Maximum acceptable market impact (basis points)
            volatility: Daily volatility
            spread: Bid-ask spread
            position_limit_pct: Maximum % of ADV to hold
        
        Returns:
            Dictionary with capacity estimates
        """
        # Maximum position size (liquidity constraint)
        max_position_shares = avg_daily_volume * position_limit_pct
        max_position_value = max_position_shares * price
        
        # Find maximum AUM given turnover and impact constraint
        def impact_for_aum(aum):
            daily_turnover_value = aum * turnover
            daily_turnover_shares = daily_turnover_value / price
            participation = daily_turnover_shares / avg_daily_volume
            
            if self.market_impact_model == 'linear':
                impact = 0.1 * participation * 10000  # to bps
            elif self.market_impact_model == 'square_root':
                k = 0.5
                impact = k * volatility * np.sqrt(participation) * 10000
            elif self.market_impact_model == 'power':
                k = 0.2
                beta = 0.6
                impact = k * (participation ** beta) * 10000
            
            return impact
        
        # Find AUM where impact equals constraint
        try:
            if impact_for_aum(1) > max_impact_bps:
                capacity_by_impact = 0
            else:
                # Binary search for capacity
                low, high = 0, max_position_value * 5
                for _ in range(30):
                    mid = (low + high) / 2
                    if impact_for_aum(mid) < max_impact_bps:
                        low = mid
                    else:
                        high = mid
                capacity_by_impact = low
        except:
            capacity_by_impact = 0
        
        # Capacity is min of position constraint and impact constraint
        capacity = min(max_position_value, capacity_by_impact)
        
        return {
            'asset_capacity': capacity,
            'max_position_value': max_position_value,
            'capacity_by_impact': capacity_by_impact,
            'max_impact_bps': max_impact_bps,
            'estimated_impact_at_capacity': impact_for_aum(capacity),
            'turnover': turnover,
            'adv': avg_daily_volume,
            'price': price
        }
    
    def estimate_portfolio_capacity(
        self,
        positions_df: pd.DataFrame,  # ['instrument_id', 'adv', 'price', 'weight']
        turnover: float = 0.2,
        max_impact_bps: float = 50,
        diversification_factor: float = 0.7  # Capacity > sum of individual capacities
    ) -> Dict[str, float]:
        """
        Estimate capacity for entire portfolio.
        
        Args:
            positions_df: DataFrame with position data
            turnover: Daily portfolio turnover
            max_impact_bps: Maximum acceptable impact
            diversification_factor: Capacity multiplier for diversification
        
        Returns:
            Dictionary with portfolio capacity estimates
        """
        individual_capacities = []
        
        for _, position in positions_df.iterrows():
            cap = self.estimate_capacity_single_asset(
                avg_daily_volume=position['adv'],
                price=position['price'],
                turnover=turnover * position['weight'],  # Scale turnover by weight
                max_impact_bps=max_impact_bps
            )
            individual_capacities.append(cap['asset_capacity'])
        
        # Simple sum
        sum_capacities = sum(individual_capacities)
        
        # Diversified capacity (less than sum due to overlapping impact)
        diversified_capacity = sum_capacities * diversification_factor
        
        # Constraint: Cannot exceed sum of individual capacities
        portfolio_capacity = min(diversified_capacity, sum_capacities)
        
        return {
            'portfolio_capacity': portfolio_capacity,
            'sum_individual_capacities': sum_capacities,
            'diversified_capacity': diversified_capacity,
            'diversification_factor': diversification_factor,
            'n_assets': len(positions_df),
            'max_impact_bps': max_impact_bps,
            'turnover': turnover
        }
    
    def capacity_decay_curve(
        self,
        returns: pd.Series,
        initial_aum: float = 100_000_000,
        capacity_limit: float = 1_000_000_000,
        management_fee: float = 0.02,
        performance_fee: float = 0.20,
        years: int = 5
    ) -> pd.DataFrame:
        """
        Project AUM growth/decay under capacity constraints.
        
        Args:
            returns: Strategy historical returns
            initial_aum: Starting AUM
            capacity_limit: Maximum strategy capacity
            management_fee: Annual management fee
            performance_fee: Performance fee rate
            years: Projection horizon
        
        Returns:
            DataFrame with projected AUM
        """
        # Calculate strategy returns net of fees
        annual_return = returns.mean() * 252
        annual_vol = returns.std() * np.sqrt(252)
        
        # Simulate AUM evolution
        dates = pd.date_range(start=pd.Timestamp.now(), periods=years*12, freq='M')
        aum = np.zeros(len(dates))
        flows = np.zeros(len(dates))
        
        aum[0] = min(initial_aum, capacity_limit)
        
        for i in range(1, len(dates)):
            # Monthly return
            monthly_return = np.random.normal(annual_return/12, annual_vol/np.sqrt(12))
            
            # Gross return
            aum_before = aum[i-1] * (1 + monthly_return)
            
            # Fees
            mgmt_fee = aum_before * management_fee / 12
            perf_fee = max(0, aum_before - aum[i-1]) * performance_fee
            
            # Net AUM after fees
            aum_after = aum_before - mgmt_fee - perf_fee
            
            # Capacity constraint
            if aum_after > capacity_limit:
                # Outflows due to capacity closing
                excess = aum_after - capacity_limit
                aum_after = capacity_limit
                flows[i] = -excess
            
            aum[i] = aum_after
        
        df = pd.DataFrame({
            'date': dates,
            'aum': aum,
            'flows': flows,
            'capacity_limit': capacity_limit
        })
        
        # Time to capacity
        years_to_capacity = None
        for i, row in df.iterrows():
            if row['aum'] >= capacity_limit * 0.95:
                years_to_capacity = (row['date'] - df.iloc[0]['date']).days / 365
                break
        
        return df, {
            'years_to_capacity': years_to_capacity,
            'terminal_aum': aum[-1],
            'max_aum': max(aum)
        }
    
    def capacity_constrained_optimization(
        self,
        strategies_df: pd.DataFrame,  # ['strategy', 'expected_return', 'volatility', 'capacity']
        target_return: float,
        risk_free_rate: float = 0.03
    ) -> Dict:
        """
        Optimize portfolio allocation subject to capacity constraints.
        
        Args:
            strategies_df: DataFrame with strategy parameters
            target_return: Desired portfolio return
            risk_free_rate: Risk-free rate
        
        Returns:
            Dictionary with optimal weights
        """
        n = len(strategies_df)
        capacities = strategies_df['capacity'].values
        expected_returns = strategies_df['expected_return'].values
        volatilities = strategies_df['volatility'].values
        
        # Simple optimization: allocate proportionally to Sharpe, capped by capacity
        sharpes = (expected_returns - risk_free_rate) / volatilities
        
        # Normalize weights
        weights = sharpes / sharpes.sum()
        
        # Apply capacity constraints
        max_aum = 1_000_000_000  # Total AUM
        weight_caps = capacities / max_aum
        weights_capped = np.minimum(weights, weight_caps)
        
        # Renormalize
        if weights_capped.sum() > 0:
            weights_capped = weights_capped / weights_capped.sum()
        
        # Calculate portfolio metrics
        port_return = np.sum(weights_capped * expected_returns)
        port_vol = np.sqrt(weights_capped @ np.diag(volatilities**2) @ weights_capped)
        port_sharpe = (port_return - risk_free_rate) / port_vol if port_vol > 0 else 0
        
        result_df = strategies_df.copy()
        result_df['optimal_weight'] = weights_capped
        result_df['weight_cap'] = weight_caps
        
        return {
            'weights': result_df[['strategy', 'optimal_weight', 'capacity', 'weight_cap']],
            'portfolio_return': port_return,
            'portfolio_volatility': port_vol,
            'portfolio_sharpe': port_sharpe,
            'target_return': target_return,
            'capacity_utilized': (weights_capped * max_aum).sum() / capacities.sum()
        }