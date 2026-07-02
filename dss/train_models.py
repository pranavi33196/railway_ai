"""Data models for Train-Level Strategic Analysis."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TrainRiskProfile:
    """
    Structural risk profile for a train, derived by aggregating
    the station-level GraphSAGE predictions along its route.
    
    No new models are trained. This purely inherits network intelligence
    from the existing station-level predictions.
    """
    train_number: str
    train_name: str
    train_category: str
    route_description: str
    
    # Route topology
    total_stops: int = 0
    route_distance_km: float = 0.0
    
    # Aggregated station-level risk (from existing GraphSAGE predictions)
    avg_station_delay_risk: float = 0.0
    max_station_delay_risk: float = 0.0
    avg_station_criticality: float = 0.0
    max_station_criticality: float = 0.0
    avg_station_vulnerability: float = 0.0
    max_station_vulnerability: float = 0.0
    avg_station_congestion: float = 0.0
    
    # Graph topology metrics along the route
    avg_betweenness: float = 0.0
    avg_closeness: float = 0.0
    avg_pagerank: float = 0.0
    avg_neighbour_stress: float = 0.0
    
    # Route structural characteristics
    critical_junctions_crossed: int = 0   # Stations in top 1% betweenness
    vulnerable_stations_count: int = 0    # Stations above 80th pct vulnerability
    community_transitions: int = 0        # Distinct graph communities traversed
    
    # Historical delay along route
    historical_avg_delay: float = 0.0
    historical_delay_variance: float = 0.0
    
    # Composite Train Risk Score [0, 1]
    train_risk_score: float = 0.0
    operational_reliability_score: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "train_number": self.train_number,
            "train_name": self.train_name,
            "train_category": self.train_category,
            "route_description": self.route_description,
            "route": {
                "total_stops": self.total_stops,
                "route_distance_km": round(self.route_distance_km, 1),
            },
            "aggregated_station_risk": {
                "avg_delay_risk": round(self.avg_station_delay_risk, 3),
                "max_delay_risk": round(self.max_station_delay_risk, 3),
                "avg_criticality": round(self.avg_station_criticality, 3),
                "max_criticality": round(self.max_station_criticality, 3),
                "avg_vulnerability": round(self.avg_station_vulnerability, 3),
                "max_vulnerability": round(self.max_station_vulnerability, 3),
                "avg_congestion": round(self.avg_station_congestion, 3),
            },
            "graph_topology_metrics": {
                "avg_betweenness": round(self.avg_betweenness, 4),
                "avg_closeness": round(self.avg_closeness, 4),
                "avg_pagerank": round(self.avg_pagerank, 4),
                "avg_neighbour_stress": round(self.avg_neighbour_stress, 4),
                "critical_junctions_crossed": self.critical_junctions_crossed,
                "vulnerable_stations_count": self.vulnerable_stations_count,
                "community_transitions": self.community_transitions,
            },
            "historical_delay": {
                "avg_delay_minutes": round(self.historical_avg_delay, 1),
                "delay_variance": round(self.historical_delay_variance, 2),
            },
            "scores": {
                "train_risk_score": round(self.train_risk_score, 3),
                "operational_reliability_score": round(self.operational_reliability_score, 3),
            }
        }


@dataclass
class TrainRecommendation:
    """A strategic planning recommendation for a train service."""
    action_type: str
    description: str
    trigger_rule: str
    train_number: str
    reasoning: str = ""
    expected_benefit: str = ""
    priority_score: float = 0.0
    priority_level: str = "LOW"
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type,
            "description": self.description,
            "trigger_rule": self.trigger_rule,
            "train_number": self.train_number,
            "reasoning": self.reasoning,
            "expected_benefit": self.expected_benefit,
            "priority_score": round(self.priority_score, 1),
            "priority_level": self.priority_level,
        }
