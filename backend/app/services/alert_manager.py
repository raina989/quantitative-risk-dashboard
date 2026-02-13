# backend/app/services/alert_manager.py
import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Callable
from enum import Enum
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
from collections import deque
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

logger = logging.getLogger(__name__)

class AlertSeverity(Enum):
    """Alert severity levels."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"

class AlertStatus(Enum):
    """Alert status."""
    ACTIVE = "active"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"
    DISMISSED = "dismissed"

class AlertType(Enum):
    """Types of risk alerts."""
    VAR_BREACH = "var_breach"
    POSITION_CONCENTRATION = "position_concentration"
    GREEK_LIMIT = "greek_limit"
    DRAWDOWN_LIMIT = "drawdown_limit"
    ANOMALY = "anomaly"
    CORRELATION_BREAKDOWN = "correlation_breakdown"
    CAPACITY_WARNING = "capacity_warning"
    REGIME_CHANGE = "regime_change"
    SYSTEM_ERROR = "system_error"

@dataclass
class Alert:
    """Alert data structure."""
    alert_id: str
    alert_type: AlertType
    severity: AlertSeverity
    portfolio_id: str
    strategy_name: str
    message: str
    details: Dict
    status: AlertStatus
    created_at: datetime
    acknowledged_at: Optional[datetime] = None
    acknowledged_by: Optional[str] = None
    resolved_at: Optional[datetime] = None
    resolution_notes: Optional[str] = None
    expiry: Optional[datetime] = None

class NotificationChannel(Enum):
    """Notification delivery channels."""
    EMAIL = "email"
    SMS = "sms"
    SLACK = "slack"
    DASHBOARD = "dashboard"
    PHONE = "phone"

class AlertManager:
    """
    Enterprise-grade alert management system for risk monitoring.
    
    Features:
    - Threshold-based alerts
    - Anomaly detection
    - Alert routing and escalation
    - Real-time WebSocket updates
    - Alert history and analytics
    """
    
    def __init__(self, db_connection=None, redis_client=None):
        """Initialize alert manager."""
        self.db = db_connection
        self.redis = redis_client
        
        # In-memory storage for active alerts
        self.active_alerts: Dict[str, Alert] = {}
        self.alert_history: List[Alert] = []
        
        # Alert thresholds
        self.thresholds = self._load_default_thresholds()
        
        # Notification channels
        self.notification_channels: Set[NotificationChannel] = {
            NotificationChannel.DASHBOARD
        }
        
        # WebSocket subscribers
        self.websocket_subscribers: Set[Callable] = set()
        
        # Alert escalation policies
        self.escalation_policies = self._load_escalation_policies()
        
        # Alert cooldown tracking (prevent alert fatigue)
        self.alert_cooldown: Dict[str, datetime] = {}
        self.cooldown_seconds = 300  # 5 minutes default
        
        logger.info("AlertManager initialized")
    
    def _load_default_thresholds(self) -> Dict[str, Dict]:
        """Load default alert thresholds."""
        return {
            'var_1d_95': {
                'warning': 0.80,    # 80% of limit
                'breach': 1.00,     # 100% of limit
                'critical': 1.20    # 120% of limit
            },
            'var_10d_99': {
                'warning': 0.80,
                'breach': 1.00,
                'critical': 1.20
            },
            'delta': {
                'warning': 0.85,
                'breach': 1.00
            },
            'gamma': {
                'warning': 0.80,
                'breach': 1.00,
                'critical': 1.50
            },
            'vega': {
                'warning': 0.80,
                'breach': 1.00,
                'critical': 1.50
            },
            'position_concentration': {
                'warning': 0.15,    # 15% of portfolio
                'breach': 0.20      # 20% of portfolio
            },
            'drawdown': {
                'warning': -0.10,   # -10% drawdown
                'breach': -0.15,    # -15% drawdown
                'critical': -0.20   # -20% drawdown
            },
            'capacity_utilization': {
                'warning': 0.70,    # 70% of capacity
                'breach': 0.85,     # 85% of capacity
                'critical': 0.95    # 95% of capacity
            }
        }
    
    def _load_escalation_policies(self) -> Dict[AlertSeverity, List[Dict]]:
        """Load alert escalation policies."""
        return {
            AlertSeverity.CRITICAL: [
                {'level': 1, 'wait_seconds': 0, 'notify': ['trader', 'risk_manager']},
                {'level': 2, 'wait_seconds': 300, 'notify': ['desk_head', 'cfo']},
                {'level': 3, 'wait_seconds': 900, 'notify': ['cro', 'ceo']}
            ],
            AlertSeverity.HIGH: [
                {'level': 1, 'wait_seconds': 0, 'notify': ['trader', 'risk_analyst']},
                {'level': 2, 'wait_seconds': 600, 'notify': ['risk_manager', 'desk_head']}
            ],
            AlertSeverity.MEDIUM: [
                {'level': 1, 'wait_seconds': 0, 'notify': ['risk_analyst']},
                {'level': 2, 'wait_seconds': 1800, 'notify': ['risk_manager']}
            ],
            AlertSeverity.LOW: [
                {'level': 1, 'wait_seconds': 0, 'notify': ['risk_analyst']}
            ],
            AlertSeverity.INFO: [
                {'level': 1, 'wait_seconds': 0, 'notify': ['dashboard']}
            ]
        }
    
    def check_var_breach(
        self,
        portfolio_id: str,
        strategy_name: str,
        var_value: float,
        var_limit: float,
        metric_type: str = 'var_1d_95'
    ) -> Optional[Alert]:
        """
        Check for VaR limit breach and generate alert if needed.
        """
        if metric_type not in self.thresholds:
            return None
        
        threshold_config = self.thresholds[metric_type]
        utilization = var_value / var_limit if var_limit > 0 else 1.0
        
        # Determine severity
        if utilization >= threshold_config.get('critical', 1.2):
            severity = AlertSeverity.CRITICAL
            message = f"CRITICAL: {metric_type} breach at {utilization:.1%} of limit"
        elif utilization >= threshold_config.get('breach', 1.0):
            severity = AlertSeverity.HIGH
            message = f"BREACH: {metric_type} exceeded limit at {utilization:.1%}"
        elif utilization >= threshold_config.get('warning', 0.8):
            severity = AlertSeverity.MEDIUM
            message = f"WARNING: {metric_type} approaching limit at {utilization:.1%}"
        else:
            return None  # No alert needed
        
        # Check cooldown
        alert_key = f"var_breach_{portfolio_id}_{metric_type}"
        if self._is_on_cooldown(alert_key):
            return None
        
        # Create alert
        alert = self._create_alert(
            alert_type=AlertType.VAR_BREACH,
            severity=severity,
            portfolio_id=portfolio_id,
            strategy_name=strategy_name,
            message=message,
            details={
                'metric_type': metric_type,
                'var_value': var_value,
                'var_limit': var_limit,
                'utilization': utilization,
                'breach_amount': var_value - var_limit
            },
            expiry=datetime.now() + timedelta(hours=24)
        )
        
        # Set cooldown
        self._set_cooldown(alert_key)
        
        return alert
    
    def check_drawdown_limit(
        self,
        portfolio_id: str,
        strategy_name: str,
        current_drawdown: float,
        limits: Optional[Dict] = None
    ) -> Optional[Alert]:
        """
        Check drawdown limits and generate alerts.
        """
        threshold_config = limits or self.thresholds['drawdown']
        
        # Determine severity (drawdown is negative)
        if current_drawdown <= threshold_config.get('critical', -0.20):
            severity = AlertSeverity.CRITICAL
            message = f"CRITICAL: Drawdown at {current_drawdown:.1%} exceeded critical limit"
        elif current_drawdown <= threshold_config.get('breach', -0.15):
            severity = AlertSeverity.HIGH
            message = f"BREACH: Drawdown at {current_drawdown:.1%} exceeded limit"
        elif current_drawdown <= threshold_config.get('warning', -0.10):
            severity = AlertSeverity.MEDIUM
            message = f"WARNING: Drawdown at {current_drawdown:.1%} approaching limit"
        else:
            return None
        
        alert_key = f"drawdown_{portfolio_id}_{strategy_name}"
        if self._is_on_cooldown(alert_key):
            return None
        
        alert = self._create_alert(
            alert_type=AlertType.DRAWDOWN_LIMIT,
            severity=severity,
            portfolio_id=portfolio_id,
            strategy_name=strategy_name,
            message=message,
            details={
                'current_drawdown': current_drawdown,
                'warning_limit': threshold_config['warning'],
                'breach_limit': threshold_config['breach'],
                'critical_limit': threshold_config['critical']
            }
        )
        
        self._set_cooldown(alert_key)
        return alert
    
    def check_position_concentration(
        self,
        portfolio_id: str,
        positions: pd.DataFrame
    ) -> List[Alert]:
        """
        Check for excessive position concentration.
        """
        alerts = []
        
        total_value = positions['position_value'].sum()
        threshold_config = self.thresholds['position_concentration']
        
        for _, position in positions.iterrows():
            concentration = position['position_value'] / total_value
            
            if concentration >= threshold_config['breach']:
                severity = AlertSeverity.HIGH
                message = f"Position concentration breach: {position['instrument_id']} at {concentration:.1%}"
            elif concentration >= threshold_config['warning']:
                severity = AlertSeverity.MEDIUM
                message = f"Position concentration warning: {position['instrument_id']} at {concentration:.1%}"
            else:
                continue
            
            alert_key = f"concentration_{portfolio_id}_{position['instrument_id']}"
            if self._is_on_cooldown(alert_key):
                continue
            
            alert = self._create_alert(
                alert_type=AlertType.POSITION_CONCENTRATION,
                severity=severity,
                portfolio_id=portfolio_id,
                strategy_name=position.get('strategy', 'unknown'),
                message=message,
                details={
                    'instrument_id': position['instrument_id'],
                    'position_value': position['position_value'],
                    'portfolio_value': total_value,
                    'concentration': concentration
                }
            )
            
            alerts.append(alert)
            self._set_cooldown(alert_key)
        
        return alerts
    
    def check_capacity_utilization(
        self,
        portfolio_id: str,
        strategy_name: str,
        current_aum: float,
        capacity_limit: float
    ) -> Optional[Alert]:
        """
        Monitor strategy capacity utilization.
        """
        utilization = current_aum / capacity_limit if capacity_limit > 0 else 0
        threshold_config = self.thresholds['capacity_utilization']
        
        if utilization >= threshold_config['critical']:
            severity = AlertSeverity.CRITICAL
            message = f"CRITICAL: Strategy at {utilization:.1%} of capacity - CLOSE TO HARD CAP"
        elif utilization >= threshold_config['breach']:
            severity = AlertSeverity.HIGH
            message = f"BREACH: Strategy at {utilization:.1%} of capacity - SOFT CAP EXCEEDED"
        elif utilization >= threshold_config['warning']:
            severity = AlertSeverity.MEDIUM
            message = f"WARNING: Strategy at {utilization:.1%} of capacity - APPROACHING LIMIT"
        else:
            return None
        
        alert = self._create_alert(
            alert_type=AlertType.CAPACITY_WARNING,
            severity=severity,
            portfolio_id=portfolio_id,
            strategy_name=strategy_name,
            message=message,
            details={
                'current_aum': current_aum,
                'capacity_limit': capacity_limit,
                'utilization': utilization,
                'remaining_capacity': capacity_limit - current_aum
            }
        )
        
        return alert
    
    def detect_anomaly(
        self,
        portfolio_id: str,
        strategy_name: str,
        metric_type: str,
        current_value: float,
        historical_values: pd.Series,
        z_threshold: float = 3.0,
        iqr_multiplier: float = 3.0
    ) -> Optional[Alert]:
        """
        Detect statistical anomalies using multiple methods.
        """
        if len(historical_values) < 30:
            return None
        
        # Method 1: Z-score
        mean = historical_values.mean()
        std = historical_values.std()
        
        if std > 0:
            z_score = abs((current_value - mean) / std)
        else:
            z_score = 0
        
        # Method 2: IQR
        q1 = historical_values.quantile(0.25)
        q3 = historical_values.quantile(0.75)
        iqr = q3 - q1
        iqr_lower = q1 - iqr_multiplier * iqr
        iqr_upper = q3 + iqr_multiplier * iqr
        
        is_iqr_anomaly = current_value < iqr_lower or current_value > iqr_upper
        
        # Determine if anomaly
        if z_score >= z_threshold or is_iqr_anomaly:
            severity = AlertSeverity.HIGH if z_score >= 4 else AlertSeverity.MEDIUM
            
            alert = self._create_alert(
                alert_type=AlertType.ANOMALY,
                severity=severity,
                portfolio_id=portfolio_id,
                strategy_name=strategy_name,
                message=f"Anomaly detected in {metric_type}: {z_score:.1f} std devs from mean",
                details={
                    'metric_type': metric_type,
                    'current_value': current_value,
                    'historical_mean': mean,
                    'historical_std': std,
                    'z_score': z_score,
                    'iqr_lower': iqr_lower,
                    'iqr_upper': iqr_upper,
                    'is_iqr_anomaly': is_iqr_anomaly
                }
            )
            
            return alert
        
        return None
    
    def detect_correlation_breakdown(
        self,
        portfolio_id: str,
        strategy_pairs: List[tuple],
        current_correlations: Dict[tuple, float],
        historical_correlations: Dict[tuple, pd.Series],
        threshold: float = 0.5
    ) -> List[Alert]:
        """
        Detect correlation breakdowns between strategy pairs.
        """
        alerts = []
        
        for (s1, s2) in strategy_pairs:
            key = (s1, s2)
            if key not in current_correlations or key not in historical_correlations:
                continue
            
            current_corr = current_correlations[key]
            hist_corr_series = historical_correlations[key]
            
            if len(hist_corr_series) < 20:
                continue
            
            hist_mean = hist_corr_series.mean()
            hist_std = hist_corr_series.std()
            
            # Significant deviation from historical correlation
            deviation = abs(current_corr - hist_mean)
            
            if hist_std > 0:
                z_score = deviation / hist_std
                
                if z_score > threshold:
                    severity = AlertSeverity.HIGH if z_score > 3 else AlertSeverity.MEDIUM
                    
                    alert = self._create_alert(
                        alert_type=AlertType.CORRELATION_BREAKDOWN,
                        severity=severity,
                        portfolio_id=portfolio_id,
                        strategy_name=f"{s1}-{s2}",
                        message=f"Correlation breakdown: {s1} vs {s2} ({current_corr:.2f} vs historical {hist_mean:.2f})",
                        details={
                            'strategy1': s1,
                            'strategy2': s2,
                            'current_correlation': current_corr,
                            'historical_mean': hist_mean,
                            'historical_std': hist_std,
                            'deviation': deviation,
                            'z_score': z_score
                        }
                    )
                    
                    alerts.append(alert)
        
        return alerts
    
    def _create_alert(
        self,
        alert_type: AlertType,
        severity: AlertSeverity,
        portfolio_id: str,
        strategy_name: str,
        message: str,
        details: Dict,
        expiry: Optional[datetime] = None
    ) -> Alert:
        """Create and store a new alert."""
        alert_id = f"ALT-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{np.random.randint(1000, 9999)}"
        
        alert = Alert(
            alert_id=alert_id,
            alert_type=alert_type,
            severity=severity,
            portfolio_id=portfolio_id,
            strategy_name=strategy_name,
            message=message,
            details=details,
            status=AlertStatus.ACTIVE,
            created_at=datetime.now(),
            expiry=expiry or datetime.now() + timedelta(days=7)
        )
        
        # Store alert
        self.active_alerts[alert_id] = alert
        self.alert_history.append(alert)
        
        # Send notifications
        self._send_notifications(alert)
        
        # Broadcast to WebSocket subscribers
        self._broadcast_alert(alert)
        
        logger.info(f"Alert created: {alert_id} - {severity.value} - {message[:50]}")
        
        return alert
    
    def acknowledge_alert(
        self,
        alert_id: str,
        user: str,
        comment: Optional[str] = None
    ) -> bool:
        """Acknowledge an alert."""
        if alert_id not in self.active_alerts:
            return False
        
        alert = self.active_alerts[alert_id]
        alert.status = AlertStatus.ACKNOWLEDGED
        alert.acknowledged_at = datetime.now()
        alert.acknowledged_by = user
        
        logger.info(f"Alert acknowledged: {alert_id} by {user}")
        
        return True
    
    def resolve_alert(
        self,
        alert_id: str,
        resolution_notes: str,
        user: str
    ) -> bool:
        """Resolve an alert."""
        if alert_id not in self.active_alerts:
            return False
        
        alert = self.active_alerts[alert_id]
        alert.status = AlertStatus.RESOLVED
        alert.resolved_at = datetime.now()
        alert.resolution_notes = resolution_notes
        
        # Remove from active alerts
        del self.active_alerts[alert_id]
        
        logger.info(f"Alert resolved: {alert_id} - {resolution_notes}")
        
        return True
    
    def _send_notifications(self, alert: Alert):
        """Send notifications through configured channels."""
        # Determine notification channels based on severity
        if alert.severity == AlertSeverity.CRITICAL:
            channels = [NotificationChannel.SMS, NotificationChannel.PHONE, 
                       NotificationChannel.EMAIL, NotificationChannel.SLACK]
        elif alert.severity == AlertSeverity.HIGH:
            channels = [NotificationChannel.SMS, NotificationChannel.EMAIL, 
                       NotificationChannel.SLACK]
        elif alert.severity == AlertSeverity.MEDIUM:
            channels = [NotificationChannel.EMAIL, NotificationChannel.SLACK]
        else:
            channels = [NotificationChannel.DASHBOARD]
        
        for channel in channels:
            if channel in self.notification_channels:
                self._send_to_channel(channel, alert)
    
    def _send_to_channel(self, channel: NotificationChannel, alert: Alert):
        """Send alert to specific notification channel."""
        # Implementation would integrate with actual services
        if channel == NotificationChannel.EMAIL:
            self._send_email_alert(alert)
        elif channel == NotificationChannel.SMS:
            self._send_sms_alert(alert)
        elif channel == NotificationChannel.SLACK:
            self._send_slack_alert(alert)
    
    def _send_email_alert(self, alert: Alert):
        """Send email notification."""
        # Placeholder - implement with actual SMTP
        recipients = self._get_recipients(alert)
        logger.info(f"EMAIL alert to {recipients}: {alert.message}")
    
    def _send_sms_alert(self, alert: Alert):
        """Send SMS notification."""
        # Placeholder - implement with Twilio/etc
        logger.info(f"SMS alert: {alert.message[:100]}")
    
    def _send_slack_alert(self, alert: Alert):
        """Send Slack notification."""
        # Placeholder - implement with Slack webhooks
        logger.info(f"Slack alert: {alert.message}")
    
    def _get_recipients(self, alert: Alert) -> List[str]:
        """Determine alert recipients based on escalation policy."""
        recipients = []
        
        if alert.severity == AlertSeverity.CRITICAL:
            recipients.extend(['risk_manager', 'desk_head', 'cro'])
        elif alert.severity == AlertSeverity.HIGH:
            recipients.extend(['risk_analyst', 'trader'])
        elif alert.severity == AlertSeverity.MEDIUM:
            recipients.extend(['risk_analyst'])
        
        return recipients
    
    def _is_on_cooldown(self, alert_key: str) -> bool:
        """Check if alert type is on cooldown."""
        if alert_key in self.alert_cooldown:
            cooldown_until = self.alert_cooldown[alert_key]
            if datetime.now() < cooldown_until:
                return True
        return False
    
    def _set_cooldown(self, alert_key: str):
        """Set cooldown for alert type."""
        self.alert_cooldown[alert_key] = datetime.now() + timedelta(seconds=self.cooldown_seconds)
    
    def _broadcast_alert(self, alert: Alert):
        """Broadcast alert to WebSocket subscribers."""
        alert_data = {
            'alert_id': alert.alert_id,
            'severity': alert.severity.value,
            'type': alert.alert_type.value,
            'message': alert.message,
            'created_at': alert.created_at.isoformat(),
            'portfolio_id': alert.portfolio_id,
            'strategy': alert.strategy_name
        }
        
        for subscriber in self.websocket_subscribers:
            try:
                subscriber(alert_data)
            except Exception as e:
                logger.error(f"Error broadcasting to subscriber: {e}")
    
    def subscribe_websocket(self, callback: Callable):
        """Subscribe to real-time alert updates."""
        self.websocket_subscribers.add(callback)
    
    def unsubscribe_websocket(self, callback: Callable):
        """Unsubscribe from real-time alert updates."""
        self.websocket_subscribers.discard(callback)
    
    def get_active_alerts(
        self,
        portfolio_id: Optional[str] = None,
        severity: Optional[AlertSeverity] = None,
        alert_type: Optional[AlertType] = None
    ) -> List[Alert]:
        """Get active alerts with filters."""
        alerts = list(self.active_alerts.values())
        
        if portfolio_id:
            alerts = [a for a in alerts if a.portfolio_id == portfolio_id]
        
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        
        if alert_type:
            alerts = [a for a in alerts if a.alert_type == alert_type]
        
        # Sort by severity and time
        severity_order = {
            AlertSeverity.CRITICAL: 0,
            AlertSeverity.HIGH: 1,
            AlertSeverity.MEDIUM: 2,
            AlertSeverity.LOW: 3,
            AlertSeverity.INFO: 4
        }
        
        alerts.sort(key=lambda x: (severity_order.get(x.severity, 99), -x.created_at.timestamp()))
        
        return alerts
    
    def get_alert_statistics(self, days: int = 30) -> Dict:
        """Get alert statistics for dashboard."""
        cutoff = datetime.now() - timedelta(days=days)
        recent_alerts = [a for a in self.alert_history if a.created_at >= cutoff]
        
        stats = {
            'total_alerts': len(recent_alerts),
            'by_severity': {},
            'by_type': {},
            'avg_response_time': None,
            'resolution_rate': 0
        }
        
        # Count by severity
        for severity in AlertSeverity:
            count = sum(1 for a in recent_alerts if a.severity == severity)
            stats['by_severity'][severity.value] = count
        
        # Count by type
        for alert_type in AlertType:
            count = sum(1 for a in recent_alerts if a.alert_type == alert_type)
            stats['by_type'][alert_type.value] = count
        
        # Average response time
        response_times = []
        for a in recent_alerts:
            if a.acknowledged_at and a.created_at:
                response_time = (a.acknowledged_at - a.created_at).total_seconds()
                response_times.append(response_time)
        
        if response_times:
            stats['avg_response_time_seconds'] = sum(response_times) / len(response_times)
        
        # Resolution rate
        resolved = sum(1 for a in recent_alerts if a.status == AlertStatus.RESOLVED)
        if recent_alerts:
            stats['resolution_rate'] = resolved / len(recent_alerts)
        
        return stats

class RealTimeAlertMonitor:
    """Real-time alert monitoring with WebSocket simulation."""
    
    def __init__(self, alert_manager: AlertManager):
        self.alert_manager = alert_manager
        self.monitoring_tasks = []
        self.is_running = False
    
    async def start_monitoring(self):
        """Start real-time monitoring loop."""
        self.is_running = True
        
        while self.is_running:
            try:
                # Check various risk metrics
                await self._check_all_metrics()
                
                # Wait before next check
                await asyncio.sleep(5)  # Check every 5 seconds
                
            except Exception as e:
                logger.error(f"Monitoring error: {e}")
                await asyncio.sleep(10)
    
    async def _check_all_metrics(self):
        """Check all risk metrics for alerts."""
        # This would integrate with actual data sources
        pass
    
    def stop_monitoring(self):
        """Stop monitoring loop."""
        self.is_running = False