"""Train-Level Strategic Analysis Engine."""

import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from config.settings import AppSettings
from dss.models import RiskProfile
from dss.train_models import TrainRiskProfile, TrainRecommendation

logger = logging.getLogger(__name__)


class TrainAnalyzer:
    """Aggregates station-level risks along train routes to analyze train-level strategic risks."""

    def __init__(self, settings: AppSettings, station_risks: Dict[str, RiskProfile]) -> None:
        self.settings = settings
        self.station_risks = station_risks
        
        # Load train rules
        self.rules_path = Path(__file__).parent / "train_rules.yaml"
        self.rules = self._load_rules()

    def _load_rules(self) -> List[Dict[str, Any]]:
        """Load the train-level strategic rules from YAML."""
        if not self.rules_path.exists():
            raise FileNotFoundError(f"Train rules file not found: {self.rules_path}")
            
        with open(self.rules_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            
        rules = data.get("rules", [])
        logger.info(f"Loaded {len(rules)} train-level strategic rules.")
        return rules

    def load_train_routes(self) -> pd.DataFrame:
        """Load clean express train data."""
        exp_path = self.settings.data_dir / "processed" / "EXP-TRAINS_clean.csv"
        if not exp_path.exists():
            raise FileNotFoundError(f"Express trains data missing: {exp_path}")
        df = pd.read_csv(exp_path)
        return df

    def analyze_all_trains(self) -> List[TrainRiskProfile]:
        """Aggregate station risks for all unique train routes."""
        df = self.load_train_routes()
        
        # Group by train number to construct routes
        train_groups = df.groupby("train_number")
        train_profiles = []
        
        for train_num, group in train_groups:
            # Sort by stop sequence to preserve route order
            group_sorted = group.sort_values("stop_sequence")
            
            # Extract basic train details
            train_name = str(group_sorted.iloc[0]["train_name"])
            train_category = str(group_sorted.iloc[0]["train_category"])
            route_desc = str(group_sorted.iloc[0]["route"])
            
            # Get station codes along route
            stations = group_sorted["station_code"].dropna().unique().tolist()
            if not stations:
                continue
                
            # Fetch station risk profiles
            route_risks = [self.station_risks[s] for s in stations if s in self.station_risks]
            if not route_risks:
                continue
                
            # Aggregate risk metrics
            delay_risks = [r.delay_risk for r in route_risks]
            criticalities = [r.criticality for r in route_risks]
            vulnerabilities = [r.vulnerability for r in route_risks]
            congestions = [r.congestion_risk for r in route_risks]
            
            betweennesses = [r.betweenness for r in route_risks]
            closenesses = [r.closeness for r in route_risks]
            pageranks = [r.pagerank for r in route_risks]
            neighbour_stresses = [r.neighbour_stress for r in route_risks]
            
            communities = list(set(r.community_id for r in route_risks))
            
            # Calculate structural features
            total_stops = len(stations)
            max_dist = float(group_sorted["distance_km"].max())
            
            avg_delay_risk = float(np.mean(delay_risks))
            max_delay_risk = float(np.max(delay_risks))
            
            avg_crit = float(np.mean(criticalities))
            max_crit = float(np.max(criticalities))
            
            avg_vuln = float(np.mean(vulnerabilities))
            max_vuln = float(np.max(vulnerabilities))
            
            avg_cong = float(np.mean(congestions))
            
            # Graph topology averages
            avg_between = float(np.mean(betweennesses))
            avg_close = float(np.mean(closenesses))
            avg_page = float(np.mean(pageranks))
            avg_n_stress = float(np.mean(neighbour_stresses))
            
            # Station categories along route
            # Critical junctions crossed (criticality >= 0.99, meaning top 1% betweenness centrality)
            crit_junctions = sum(1 for r in route_risks if r.criticality >= 0.99)
            # Vulnerable stations crossed (vulnerability >= 0.8)
            vuln_stations = sum(1 for r in route_risks if r.vulnerability >= 0.8)
            community_transitions = max(0, len(communities) - 1)
            
            # Historical delay of the train service itself if available, else average station delay
            hist_delays = group_sorted["delay_minutes"].dropna().values
            if len(hist_delays) > 0:
                hist_avg_delay = float(np.mean(hist_delays))
                hist_var_delay = float(np.var(hist_delays))
            else:
                hist_avg_delay = avg_delay_risk * 60.0 # heuristic mapping to minutes
                hist_var_delay = avg_delay_risk * 100.0
                
            # Compute composite Train Risk Score
            # P = 0.35 * avg_crit + 0.35 * avg_vuln + 0.20 * avg_delay_risk + 0.10 * avg_cong
            train_risk_score = (
                (0.35 * avg_crit) +
                (0.35 * avg_vuln) +
                (0.20 * avg_delay_risk) +
                (0.10 * avg_cong)
            ) * 100.0
            
            # Operational reliability = 100 - risk_score
            op_reliability = max(0.0, min(100.0, 100.0 - train_risk_score))
            
            profile = TrainRiskProfile(
                train_number=str(train_num),
                train_name=train_name,
                train_category=train_category,
                route_description=route_desc,
                total_stops=total_stops,
                route_distance_km=max_dist,
                avg_station_delay_risk=avg_delay_risk,
                max_station_delay_risk=max_delay_risk,
                avg_station_criticality=avg_crit,
                max_station_criticality=max_crit,
                avg_station_vulnerability=avg_vuln,
                max_station_vulnerability=max_vuln,
                avg_station_congestion=avg_cong,
                avg_betweenness=avg_between,
                avg_closeness=avg_close,
                avg_pagerank=avg_page,
                avg_neighbour_stress=avg_n_stress,
                critical_junctions_crossed=crit_junctions,
                vulnerable_stations_count=vuln_stations,
                community_transitions=community_transitions,
                historical_avg_delay=hist_avg_delay,
                historical_delay_variance=hist_var_delay,
                train_risk_score=train_risk_score,
                operational_reliability_score=op_reliability,
            )
            train_profiles.append(profile)
            
        return train_profiles

    def evaluate_train(self, train: TrainRiskProfile) -> List[TrainRecommendation]:
        """Evaluate a train's risk profile against declarative rules to generate planning actions."""
        recommendations = []
        
        eval_context = {"train": train}
        
        # Map priority score to level
        score = train.train_risk_score
        if score >= 75.0:
            level = "CRITICAL"
        elif score >= 60.0:
            level = "HIGH"
        elif score >= 40.0:
            level = "MEDIUM"
        else:
            level = "LOW"
            
        # Only evaluate if priority is not LOW
        if level == "LOW":
            return recommendations
            
        for rule in self.rules:
            condition = rule["condition"]
            try:
                if eval(condition, {}, eval_context):
                    rec = TrainRecommendation(
                        action_type=rule["action_type"],
                        description=rule["description"],
                        trigger_rule=rule["name"],
                        train_number=train.train_number,
                        reasoning=rule.get("reasoning", ""),
                        expected_benefit=rule.get("expected_benefit", ""),
                        priority_score=score,
                        priority_level=level,
                    )
                    recommendations.append(rec)
            except Exception as e:
                logger.error(f"Error evaluating train rule '{rule['id']}': {e}")
                
        return recommendations
