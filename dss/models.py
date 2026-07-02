"""Data models for the Strategic Decision Support System."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RiskProfile:
    """Predicted structural and latent risk profile for a railway hub [0, 1]."""
    station_code: str
    station_name: str
    
    # Primary Predicted Risks
    delay_risk: float       # Probability of chronic historical delay
    congestion_risk: float  # Capacity saturation based on frequency
    criticality: float      # Structural importance (Betweenness Centrality)
    vulnerability: float    # Latent vulnerability to cascading failures
    
    # Raw Graph Metrics for Dashboard Display
    degree: float = 0.0
    betweenness: float = 0.0
    closeness: float = 0.0
    pagerank: float = 0.0
    community_id: int = 0
    neighbour_stress: float = 0.0
    
    # Model Confidences
    graphsage_confidence: float = 0.0
    gcn_confidence: float = 0.0
    rf_confidence: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "station_code": self.station_code,
            "station_name": self.station_name,
            "delay_risk": round(self.delay_risk, 3),
            "congestion_risk": round(self.congestion_risk, 3),
            "criticality": round(self.criticality, 3),
            "vulnerability": round(self.vulnerability, 3),
            "graph_metrics": {
                "degree": round(self.degree, 4),
                "betweenness": round(self.betweenness, 4),
                "closeness": round(self.closeness, 4),
                "pagerank": round(self.pagerank, 4),
                "community_id": self.community_id,
                "neighbour_stress": round(self.neighbour_stress, 4),
            },
            "model_confidence": {
                "graphsage": round(self.graphsage_confidence, 3),
                "gcn": round(self.gcn_confidence, 3),
                "rf": round(self.rf_confidence, 3),
            }
        }


@dataclass
class ActionRecommendation:
    """An operational action recommended by the Expert System."""
    action_type: str        # e.g., "TIMETABLE_REVIEW"
    description: str        # Human readable instruction
    trigger_rule: str       # The rule name that triggered this action
    target_station: str     # The station this applies to
    
    # Explainability Fields
    reasoning: str = ""
    expected_benefit: str = ""
    
    # Priority Fields
    priority_score: float = 0.0
    priority_level: str = "LOW"
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type,
            "description": self.description,
            "trigger_rule": self.trigger_rule,
            "target_station": self.target_station,
            "reasoning": self.reasoning,
            "expected_benefit": self.expected_benefit,
            "priority_score": round(self.priority_score, 1),
            "priority_level": self.priority_level,
        }
