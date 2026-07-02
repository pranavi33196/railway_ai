"""Decision Support Expert System."""

import logging
from pathlib import Path
from typing import Any

import yaml

from dss.models import ActionRecommendation, RiskProfile

logger = logging.getLogger(__name__)


class DecisionSupportEngine:
    """Evaluates structural risk profiles against declarative rules to generate strategic actions."""

    def __init__(self, rules_path: Path | str | None = None) -> None:
        if rules_path is None:
            rules_path = Path(__file__).parent / "rules.yaml"
        self.rules_path = Path(rules_path)
        self.rules = self._load_rules()

    def _load_rules(self) -> list[dict[str, Any]]:
        """Load the Neuro-Symbolic strategic rules from YAML."""
        if not self.rules_path.exists():
            raise FileNotFoundError(f"Rules file not found: {self.rules_path}")
            
        with open(self.rules_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            
        rules = data.get("rules", [])
        logger.info(f"Loaded {len(rules)} strategic planning rules.")
        return rules

    def _calculate_priority(self, risk: RiskProfile) -> tuple[float, str]:
        """
        Calculate mathematical priority score [0, 100].
        Formula: P = (0.35*Criticality + 0.35*Vulnerability + 0.20*DelayRisk + 0.10*Congestion) * 100
        """
        score = (
            (0.35 * risk.criticality) +
            (0.35 * risk.vulnerability) +
            (0.20 * risk.delay_risk) +
            (0.10 * risk.congestion_risk)
        ) * 100.0
        
        # Clamp to 100 max
        score = min(100.0, max(0.0, score))
        
        if score >= 75.0:
            level = "CRITICAL"
        elif score >= 60.0:
            level = "HIGH"
        elif score >= 40.0:
            level = "MEDIUM"
        else:
            level = "LOW"
            
        return score, level

    def evaluate(self, risk: RiskProfile) -> list[ActionRecommendation]:
        """Evaluate a station's risk profile and return recommended strategic actions."""
        actions = []
        
        eval_context = {"risk": risk}
        
        priority_score, priority_level = self._calculate_priority(risk)
        
        # Skip evaluating rules if the overall structural priority is LOW
        if priority_level == "LOW":
            return actions
            
        for rule in self.rules:
            condition = rule["condition"]
            try:
                if eval(condition, {}, eval_context):
                    action = ActionRecommendation(
                        action_type=rule["action_type"],
                        description=rule["description"],
                        trigger_rule=rule["name"],
                        target_station=risk.station_code,
                        reasoning=rule.get("reasoning", ""),
                        expected_benefit=rule.get("expected_benefit", ""),
                        priority_score=priority_score,
                        priority_level=priority_level,
                    )
                    actions.append(action)
            except Exception as e:
                logger.error(f"Error evaluating rule '{rule['id']}': {e}")
                
        return actions
