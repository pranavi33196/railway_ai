"""Railway Authority Command Center - Decision Support System Dashboard."""

import sys
from pathlib import Path
import json

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import plotly.graph_objects as go

from config.settings import AppSettings
from dss.pipeline import run_dss_pipeline

st.set_page_config(
    page_title="Railway Strategic Command Center",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_or_run_dss() -> dict:
    """Run the DSS pipeline or load existing report."""
    settings = AppSettings.from_env()
    report_path = settings.dss_dir / "dss_report.json"
    
    if not report_path.exists():
        with st.spinner("Initializing Strategic Decision Support System..."):
            return run_dss_pipeline(settings)
            
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_station_raw_features() -> pd.DataFrame:
    """Load the station feature matrix to extract raw historical statistics."""
    settings = AppSettings.from_env()
    path = settings.features_dir / "station_feature_matrix_normalized.csv"
    if path.exists():
        df = pd.read_csv(path)
        return df.set_index("station_code")
    return pd.DataFrame()


def render_risk_bars(risk: dict) -> None:
    """Render a horizontal bar chart of the risk profile."""
    df = pd.DataFrame({
        "Metric": ["Delay Risk", "Congestion", "Criticality", "Vulnerability"],
        "Score": [
            risk["delay_risk"],
            risk["congestion_risk"],
            risk["criticality"],
            risk["vulnerability"],
        ]
    })

    fig, ax = plt.subplots(figsize=(6, 2))
    
    colors = ["#ff4b4b" if s >= 0.7 else "#ffa421" if s >= 0.4 else "#21c354" for s in df["Score"]]
    
    sns.barplot(x="Score", y="Metric", data=df, ax=ax, palette=colors, hue="Metric", legend=False)
    
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Predicted Structural Risk (0.0 to 1.0)", fontsize=9)
    ax.set_ylabel("")
    ax.tick_params(axis='both', which='major', labelsize=9)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    st.pyplot(fig)


def render_strategic_report_tab(report: dict) -> None:
    """Render the high-level Strategic Report Tab."""
    st.header("Executive Summary")
    st.write(report["executive_summary"])
    
    col1, col2, col3 = st.columns(3)
    meta = report["metadata"]
    col1.metric("Stations Evaluated", f"{meta['stations_evaluated']:,}")
    col2.metric("Critical Hubs Flagged", meta['critical_hubs_flagged'], delta_color="inverse")
    col3.metric("Strategic Planning Actions", meta['total_planning_actions'])
    
    st.divider()
    
    # Model Comparison Section
    st.subheader("Model Comparison & Confidence (MSE)")
    st.markdown("This validates the research contribution of Graph Neural Networks over traditional baselines.")
    models = report["model_comparison"]
    
    df_models = pd.DataFrame({
        "Model": ["GraphSAGE", "GCN", "Random Forest (Baseline)"],
        "Test MSE (Lower is Better)": [models["graphsage_mse"], models["gcn_mse"], models["random_forest_mse"]]
    })
    st.dataframe(df_models, hide_index=True, use_container_width=True)
    st.info(f"**Conclusion:** {models['conclusion']}")
    
    st.divider()
    
    colA, colB = st.columns(2)
    with colA:
        st.subheader("Research Conclusions")
        for conc in report["research_conclusions"]:
            st.markdown(f"- {conc}")
            
    with colB:
        st.subheader("Future Work")
        for fw in report["future_work"]:
            st.markdown(f"- {fw}")


def render_vulnerability_matrix_tab(stations: list) -> None:
    """Render the Station-level vulnerability matrix."""
    if not stations:
        st.success("The network is operating optimally. No critical risks detected.")
        return

    st.subheader(f"⚠️ Top {len(stations)} Hubs Requiring Strategic Planning")
    
    search_query = st.text_input("Search Station Code or Name", "")
    
    raw_df = load_station_raw_features()
    
    for station_data in stations:
        risk = station_data["risk_profile"]
        actions = station_data["recommended_actions"]
        
        search_target = f"{risk['station_code']} {risk['station_name']}".lower()
        if search_query and search_query.lower() not in search_target:
            continue
            
        # We take the highest priority action score to color the border
        top_priority = actions[0]["priority_level"]
            
        with st.container(border=True):
            st.markdown(f"### {risk['station_name']} ({risk['station_code']}) - Priority: `{top_priority}`")
            
            scol1, scol2 = st.columns([1, 2])
            
            with scol1:
                # 1. Historical Statistics (Required Section 3 layout)
                st.markdown("#### 📊 Historical Statistics")
                avg_delay = 0.0
                delay_var = 0.0
                frequency = 0
                if not raw_df.empty and risk['station_code'] in raw_df.index:
                    row = raw_df.loc[risk['station_code']]
                    avg_delay = float(row.get('avg_delay', 0.0))
                    delay_var = float(row.get('delay_variance', 0.0))
                    frequency = int(row.get('train_frequency', 0))
                    
                st.code(
                    f"Average Historical Delay: {avg_delay:.2f} mins\n"
                    f"Delay Variance: {delay_var:.2f}\n"
                    f"Historical Train Frequency: {frequency} trains",
                    language="yaml"
                )
                
                # 2. Graph Metrics
                with st.expander("🔗 Graph Metrics", expanded=False):
                    gm = risk["graph_metrics"]
                    st.code(f"Degree Centrality: {gm['degree']:.6f}\nBetweenness Centrality: {gm['betweenness']:.6f}\nCloseness Centrality: {gm['closeness']:.6f}\nPageRank: {gm['pagerank']:.6f}\nCommunity ID: {gm['community_id']}\nNeighbour Stress: {gm['neighbour_stress']:.4f}", language="yaml")
                
                # 3. AI Predictions
                st.markdown("#### 🧠 AI Predictions")
                render_risk_bars(risk)
                
                with st.expander("🎯 AI Model Confidence", expanded=False):
                    mc = risk["model_confidence"]
                    st.progress(mc["graphsage"], text=f"GraphSAGE Confidence: {mc['graphsage']:.3f}")
                    st.progress(mc["gcn"], text=f"GCN Confidence: {mc['gcn']:.3f}")
                    st.progress(mc["rf"], text=f"Random Forest Confidence: {mc['rf']:.3f}")
                
            with scol2:
                # 4 & 5. Knowledge-Based Recommendation & Expected Benefit
                st.markdown("#### ⚡ Strategic Recommendations")
                for action in actions:
                    with st.container(border=True):
                        st.markdown(f"##### Recommendation: **{action['action_type']}** [Priority Score: {action['priority_score']:.1f}]")
                        st.info(f"**Action Plan:** {action['description']}")
                        st.success(f"**Expected Long-Term Benefit:** {action['expected_benefit']}")
                        st.markdown(f"**Trigger Rule:** `{action['trigger_rule']}`")
                        st.caption(f"**Academic Reasoning:** {action['reasoning']}")


def render_train_explorer_tab() -> None:
    """Render the Train Explorer tab."""
    st.header("🚆 Train Service Explorer")
    st.markdown("Explore and filter all train services across the network based on historical delay and structural risk.")
    
    settings = AppSettings.from_env()
    summary_path = settings.dss_dir / "train_summary.csv"
    if not summary_path.exists():
        st.warning("Train summary data is not generated. Please run the DSS pipeline first.")
        return
        
    df = pd.read_csv(summary_path)
    
    # Filters & Search controls
    col1, col2, col3 = st.columns(3)
    with col1:
        search_num = st.text_input("Search Train Number", "")
    with col2:
        search_name = st.text_input("Search Train Name", "")
    with col3:
        filter_priority = st.selectbox("Filter by Priority Level", ["All", "LOW", "MEDIUM", "HIGH", "CRITICAL"])
        
    col4, col5 = st.columns(2)
    with col4:
        all_types = ["All"]
        for types_str in df["recommendation_types"].dropna():
            for t in types_str.split(","):
                if t not in all_types:
                    all_types.append(t)
        filter_rec = st.selectbox("Filter by Recommendation Type", all_types)
    with col5:
        sort_by = st.selectbox("Sort By", ["Risk Score (High to Low)", "Average Delay (High to Low)", "Stops Count (High to Low)"])
        
    # Apply search filters
    filtered_df = df.copy()
    if search_num:
        filtered_df = filtered_df[filtered_df["train_number"].astype(str).str.contains(search_num, case=False)]
    if search_name:
        filtered_df = filtered_df[filtered_df["train_name"].astype(str).str.contains(search_name, case=False)]
    if filter_priority != "All":
        filtered_df = filtered_df[filtered_df["priority_level"] == filter_priority]
    if filter_rec != "All":
        filtered_df = filtered_df[filtered_df["recommendation_types"].astype(str).str.contains(filter_rec)]
        
    # Apply sorting
    if sort_by == "Risk Score (High to Low)":
        filtered_df = filtered_df.sort_values("train_risk_score", ascending=False)
    elif sort_by == "Average Delay (High to Low)":
        filtered_df = filtered_df.sort_values("historical_avg_delay", ascending=False)
    elif sort_by == "Stops Count (High to Low)":
        filtered_df = filtered_df.sort_values("num_stations", ascending=False)
        
    st.markdown(f"Found **{len(filtered_df)}** matching train services.")
    
    # Render table columns
    display_df = filtered_df[[
        "train_number", "train_name", "source_station", "destination_station",
        "route_length", "num_stations", "historical_avg_delay", "historical_delay_variance",
        "train_risk_score", "operational_reliability_score", "priority_level", "recommendation_count"
    ]].copy()
    
    display_df.columns = [
        "Train No", "Train Name", "Source", "Destination", "Distance (km)", "Stops", 
        "Avg Delay (mins)", "Delay Variance", "Risk Score", "Reliability (%)", 
        "Priority", "Recs Count"
    ]
    
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    st.divider()
    st.subheader("Detail Analysis View Trigger")
    selected_train = st.selectbox("Select a train below to load its full GNN-based risk breakdown in the Train Analysis tab:", filtered_df["train_number"].astype(str) + " - " + filtered_df["train_name"])
    if selected_train:
        t_num = selected_train.split(" - ")[0]
        st.session_state["selected_train_number"] = t_num
        st.success(f"Train {t_num} loaded! Click the **🚂 Train Analysis** tab above to view the strategic details.")


def render_train_analysis_tab(trains: list) -> None:
    """Render the Train-level strategic analysis tab."""
    if not trains:
        st.success("No train-level strategic vulnerabilities flagged.")
        return

    st.subheader("🚂 Train Service Strategic Planning")
    st.markdown("These services inherit latent vulnerabilities from the nodes and edges they traverse.")
    
    # Retrieve the train selected in the Train Explorer tab
    default_num = st.session_state.get("selected_train_number", "")
    
    train_nums = [t["train_profile"]["train_number"] for t in trains]
    
    # Default index if selected in Explorer
    default_idx = 0
    if default_num in train_nums:
        default_idx = train_nums.index(default_num)
        
    st.write("---")
    
    # Dropdown to select train
    selected_t = st.selectbox(
        "Select a critical train service to analyze:", 
        [f"{t['train_profile']['train_number']} - {t['train_profile']['train_name']}" for t in trains],
        index=default_idx
    )
    
    if not selected_t:
        return
        
    t_num = selected_t.split(" - ")[0]
    
    # Get the train details
    train_data = None
    for t in trains:
        if t["train_profile"]["train_number"] == t_num:
            train_data = t
            break
            
    if not train_data:
        return
        
    profile = train_data["train_profile"]
    actions = train_data["recommended_actions"]
    top_priority = actions[0]["priority_level"]
    
    with st.container(border=True):
        st.markdown(f"### Train {profile['train_number']}: {profile['train_name']} ({profile['train_category']})")
        st.caption(f"Route: **{profile['route_description']}** | Stops: {profile['route']['total_stops']} | Distance: {profile['route']['route_distance_km']} km")
        
        scol1, scol2 = st.columns([1, 2])
        
        with scol1:
            # 1. Historical Statistics (Required Section 3 layout)
            st.markdown("#### 📊 Historical Statistics")
            st.code(
                f"Average Historical Delay: {profile['historical_delay']['avg_delay_minutes']:.2f} mins\n"
                f"Delay Variance: {profile['historical_delay']['delay_variance']:.2f}\n"
                f"Route Length: {profile['route']['route_distance_km']:.1f} km\n"
                f"Total Stops/Frequency: {profile['route']['total_stops']} stations",
                language="yaml"
            )
            
            # 2. Graph Metrics
            with st.expander("🔗 Graph Metrics", expanded=False):
                st.write(f"**Critical Junctions Crossed:** {profile['graph_topology_metrics']['critical_junctions_crossed']}")
                st.write(f"**Vulnerable Stations Crossed:** {profile['graph_topology_metrics']['vulnerable_stations_count']}")
                st.write(f"**Community Transitions:** {profile['graph_topology_metrics']['community_transitions']}")
                st.divider()
                st.write("**Average Graph Topology Metrics:**")
                st.code(
                    f"Betweenness Centrality: {profile['graph_topology_metrics']['avg_betweenness']:.6f}\n"
                    f"Closeness Centrality: {profile['graph_topology_metrics']['avg_closeness']:.6f}\n"
                    f"PageRank: {profile['graph_topology_metrics']['avg_pagerank']:.6f}\n"
                    f"Neighbour Stress: {profile['graph_topology_metrics']['avg_neighbour_stress']:.4f}",
                    language="yaml"
                )
            
            # 3. AI Predictions
            st.markdown("#### 🧠 AI Predictions")
            st.metric("Train Risk Score", f"{profile['scores']['train_risk_score']:.1f}", f"Priority: {top_priority}", delta_color="inverse")
            st.metric("Operational Reliability", f"{profile['scores']['operational_reliability_score']:.1f}%")
            
            with st.expander("🎯 AI Route Risk Averages", expanded=False):
                st.code(
                    f"Avg Delay Risk: {profile['aggregated_station_risk']['avg_delay_risk']:.3f}\n"
                    f"Max Delay Risk: {profile['aggregated_station_risk']['max_delay_risk']:.3f}\n"
                    f"Avg Criticality: {profile['aggregated_station_risk']['avg_criticality']:.3f}\n"
                    f"Max Criticality: {profile['aggregated_station_risk']['max_criticality']:.3f}\n"
                    f"Avg Vulnerability: {profile['aggregated_station_risk']['avg_vulnerability']:.3f}\n"
                    f"Avg Congestion: {profile['aggregated_station_risk']['avg_congestion']:.3f}",
                    language="yaml"
                )
            
        with scol2:
            # 4 & 5. Knowledge-Based Recommendation & Expected Benefit
            st.markdown("#### ⚡ Strategic Train Recommendations")
            for action in actions:
                with st.container(border=True):
                    st.markdown(f"##### Recommendation: **{action['action_type']}** [Priority Score: {action['priority_score']:.1f}]")
                    st.info(f"**Action Plan:** {action['description']}")
                    st.success(f"**Expected Long-Term Benefit:** {action['expected_benefit']}")
                    st.markdown(f"**Trigger Rule:** `{action['trigger_rule']}`")
                    st.caption(f"**Academic Reasoning:** {action['reasoning']}")
                    st.caption("**Explanation:** This train's risk is computed by aggregating GNN embeddings and centralities across all stations on its path, highlighting inherited bottleneck vulnerability.")


def render_railway_network_tab() -> None:
    """Render the Network Topology Visualization tab using Plotly."""
    st.header("🌐 Railway Network Topology Visualization")
    st.markdown("Interactive network topology visualization. Nodes represent railway stations; edges represent track corridors.")
    
    settings = AppSettings.from_env()
    stats_path = settings.output_dir / "graph" / "graph_statistics.json"
    if stats_path.exists():
        with open(stats_path, "r") as f:
            stats = json.load(f)
        
        node_count = stats["build_report"]["node_count"]
        edge_count = stats["build_report"]["edge_count"]
        communities = stats["community_detection"]["community_count"]
        avg_degree = (2.0 * edge_count) / node_count
        
        # Display Network Summary Above Graph
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Total Stations", f"{node_count:,}")
        col2.metric("Total Corridors", f"{edge_count:,}")
        col3.metric("Communities", communities)
        col4.metric("Average Degree", f"{avg_degree:.2f}")
        col5.metric("Connected Components", stats["graph_summary"]["connected_components"])
        
    st.divider()
    
    # Subgraph control
    st.subheader("Sub-Network Filtering & Visualization")
    st.caption("Rendering 8,600+ nodes directly lags the browser. Select a structural filtering mode below:")
    
    vis_mode = st.radio("Visualization Mode", [
        "Top 100 Most Critical Hubs & Connected Routes", 
        "Specific Graph Community (Regional Subgraph)"
    ], horizontal=True)
    
    raw_df = load_station_raw_features()
    if raw_df.empty:
        st.error("Station feature matrix not found. Please build features first.")
        return
        
    G = nx.Graph()
    df_feats = raw_df.copy()
    
    # Calculate Priority Scores for all stations
    df_feats["delay_pct"] = df_feats["avg_delay_normalized"].rank(pct=True)
    df_feats["freq_pct"] = df_feats["train_frequency_normalized"].rank(pct=True)
    df_feats["bet_pct"] = df_feats["betweenness_centrality_normalized"].rank(pct=True)
    df_feats["deg_pct"] = df_feats["degree_centrality_normalized"].rank(pct=True)
    
    df_feats["vulnerability"] = df_feats["delay_pct"] * (1.0 - df_feats["deg_pct"])
    df_feats["vulnerability_pct"] = df_feats["vulnerability"].rank(pct=True)
    
    df_feats["priority_score"] = (
        (0.35 * df_feats["bet_pct"]) +
        (0.35 * df_feats["vulnerability_pct"]) +
        (0.20 * df_feats["delay_pct"]) +
        (0.10 * df_feats["freq_pct"])
    ) * 100.0
    
    if vis_mode == "Top 100 Most Critical Hubs & Connected Routes":
        top_stations = df_feats.sort_values("priority_score", ascending=False).head(100)
        top_codes = set(top_stations.index)
        
        edge_path = settings.output_dir / "graph" / "edge_list.csv"
        df_edges = pd.read_csv(edge_path)
        filtered_edges = df_edges[df_edges["source_station"].isin(top_codes) & df_edges["target_station"].isin(top_codes)]
        
        for code, row in top_stations.iterrows():
            G.add_node(code, name=row["station_name"], score=row["priority_score"], betweenness=row["betweenness_centrality"])
            
        for _, row in filtered_edges.iterrows():
            G.add_edge(row["source_station"], row["target_station"], freq=row["train_frequency"])
            
        st.write(f"Displaying **{G.number_of_nodes()}** critical nodes and **{G.number_of_edges()}** connecting edges.")
        
    else:
        community_id = st.number_input("Select Graph Community ID (0 to 68)", min_value=0, max_value=68, value=5)
        df_comm = raw_df[raw_df["community_id"] == community_id]
        comm_codes = set(df_comm.index)
        
        if df_comm.empty:
            st.warning(f"No stations found in community {community_id}.")
            return
            
        if len(df_comm) > 200:
            df_comm = df_comm.sort_values("betweenness_centrality", ascending=False).head(200)
            comm_codes = set(df_comm.index)
            st.info(f"Showing top 200 stations by Betweenness Centrality in Community {community_id} for performance.")
            
        edge_path = settings.output_dir / "graph" / "edge_list.csv"
        df_edges = pd.read_csv(edge_path)
        filtered_edges = df_edges[df_edges["source_station"].isin(comm_codes) & df_edges["target_station"].isin(comm_codes)]
        
        for code, row in df_comm.iterrows():
            p_score = df_feats.loc[code, "priority_score"]
            G.add_node(code, name=row["station_name"], score=p_score, betweenness=row["betweenness_centrality"])
            
        for _, row in filtered_edges.iterrows():
            G.add_edge(row["source_station"], row["target_station"], freq=row["train_frequency"])
            
        st.write(f"Displaying **{G.number_of_nodes()}** nodes in Community {community_id} with **{G.number_of_edges()}** internal edges.")

    if G.number_of_nodes() == 0:
        st.warning("Selected subgraph is empty. Check filtering parameters.")
        return
        
    pos = nx.spring_layout(G, k=0.3, seed=42)
    
    node_x = []
    node_y = []
    node_text = []
    node_color = []
    node_size = []
    
    edge_traces = []
    
    dss_report_path = settings.dss_dir / "dss_report.json"
    station_recs = {}
    if dss_report_path.exists():
        with open(dss_report_path, "r", encoding="utf-8") as f:
            dss_data = json.load(f)
            for cs in dss_data.get("critical_stations", []):
                code = cs["risk_profile"]["station_code"]
                station_recs[code] = cs["recommended_actions"][0]["action_type"]
                
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        row = df_feats.loc[node]
        p_score = G.nodes[node]["score"]
        
        if p_score >= 75.0:
            color = "red"
            p_level = "CRITICAL"
        elif p_score >= 60.0:
            color = "orange"
            p_level = "HIGH"
        elif p_score >= 40.0:
            color = "yellow"
            p_level = "MEDIUM"
        else:
            color = "green"
            p_level = "LOW"
            
        node_color.append(color)
        node_size.append(10 + (p_score / 5.0))
        
        rec_text = station_recs.get(node, "Routine Monitoring")
        
        tooltip = (
            f"<b>Station Name:</b> {row['station_name']}<br>"
            f"<b>Station Code:</b> {node}<br>"
            f"<b>Avg Historical Delay:</b> {row['avg_delay']:.2f} mins<br>"
            f"<b>Delay Variance:</b> {row['delay_variance']:.2f}<br>"
            f"<b>Degree Centrality:</b> {row['degree_centrality']:.6f}<br>"
            f"<b>Betweenness Centrality:</b> {row['betweenness_centrality']:.6f}<br>"
            f"<b>Closeness Centrality:</b> {row['closeness_centrality']:.6f}<br>"
            f"<b>PageRank:</b> {row['pagerank']:.6f}<br>"
            f"<b>Community ID:</b> {int(row['community_id'])}<br>"
            f"<b>Neighbour Stress:</b> {row['avg_neighbor_degree_centrality_normalized']:.4f}<br>"
            f"<b>Delay Risk (GNN Input):</b> {row['avg_delay_normalized']:.3f}<br>"
            f"<b>Congestion Risk (GNN Input):</b> {row['train_frequency_normalized']:.3f}<br>"
            f"<b>Criticality:</b> {df_feats.loc[node, 'bet_pct']:.3f}<br>"
            f"<b>Latent Vulnerability:</b> {df_feats.loc[node, 'vulnerability_pct']:.3f}<br>"
            f"<b>Priority Level:</b> {p_level} (Score: {p_score:.1f})<br>"
            f"<b>Recommendation:</b> {rec_text}"
        )
        node_text.append(tooltip)
        
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        
        freq = G.edges[edge]["freq"]
        if freq >= 30:
            edge_color = "rgba(255, 75, 75, 0.7)"
        elif freq >= 10:
            edge_color = "rgba(255, 164, 33, 0.7)"
        else:
            edge_color = "rgba(33, 195, 84, 0.5)"
            
        edge_trace = go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            line=dict(width=1.5, color=edge_color),
            hoverinfo="none",
            mode="lines"
        )
        edge_traces.append(edge_trace)
        
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        hoverinfo="text",
        text=[G.nodes[n]["name"][:8] for n in G.nodes()],
        textposition="bottom center",
        hovertext=node_text,
        marker=dict(
            showscale=False,
            colorscale=[[0, "green"], [0.4, "yellow"], [0.7, "orange"], [1.0, "red"]],
            color=node_color,
            size=node_size,
            line_width=1.5
        )
    )
    
    fig = go.Figure(
        data=edge_traces + [node_trace],
        layout=go.Layout(
            showlegend=False,
            hovermode="closest",
            margin=dict(b=0, l=0, r=0, t=0),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Double-click zoom to navigate is listed under Future Work. Use scroll to zoom and drag to pan.")


def main():
    st.title("🏢 Railway Strategic Command Center")
    st.markdown("""
    **Graph-Based Strategic Railway Planning and Decision Support System using Graph Neural Networks** 
    This system uses historical data to predict latent structural vulnerabilities and identify long-term planning priorities.
    """)

    try:
        report = load_or_run_dss()
    except Exception as e:
        st.error(f"Failed to load DSS: {e}. Please ensure Phase 4 (Features) is completed.")
        return

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📄 Strategic Planning Report", 
        "🗺️ Station Analysis", 
        "🚆 Train Explorer", 
        "🚂 Train Analysis", 
        "🌐 Railway Network"
    ])
    
    with tab1:
        render_strategic_report_tab(report)
        
    with tab2:
        render_vulnerability_matrix_tab(report["critical_stations"])
        
    with tab3:
        render_train_explorer_tab()
        
    with tab4:
        render_train_analysis_tab(report.get("critical_trains", []))
        
    with tab5:
        render_railway_network_tab()

if __name__ == "__main__":
    main()
