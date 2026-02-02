import streamlit as st
import numpy as np
import torch
import yaml
import os
import sys
import time
import logging
import warnings
import plotly.graph_objects as go
from PIL import Image
import gymnasium as gym

# Suppress warnings
warnings.filterwarnings('ignore')
logging.getLogger('matplotlib').setLevel(logging.ERROR)

# Ensure src is in path
sys.path.append(os.path.abspath("."))

from src.environments.adaptive_cartpole import AdaptiveCartPoleEnv
from src.agents.enhanced_dqn_agent import EnhancedDQNAgent

# Page Config
st.set_page_config(page_title="Adaptive RL CartPole", layout="wide")

# Sidebar - Controls
st.sidebar.title("🎮 Agent Controls")
model_files = [f for f in os.listdir("data/models") if f.endswith(".pth")]
model_option = st.sidebar.selectbox("Select Model", model_files)
sim_speed = st.sidebar.slider("Simulation Speed", 1, 100, 80)
render_mode = st.sidebar.checkbox("Render Visuals", value=True)
manual_mode = st.sidebar.toggle("Manual Override (Human Control)", value=False)

st.sidebar.title("🌍 Environment Parameters")
gravity = st.sidebar.slider("Gravity", 1.0, 50.0, 9.8)
masscart = st.sidebar.slider("Cart Mass", 0.1, 5.0, 1.0)
masspole = st.sidebar.slider("Pole Mass", 0.01, 1.0, 0.1)
length = st.sidebar.slider("Pole Length (Half)", 0.1, 2.0, 0.5)

# Initialize Session State
if 'agent' not in st.session_state:
    st.session_state.agent = None
if 'env' not in st.session_state:
    st.session_state.env = AdaptiveCartPoleEnv(render_mode="rgb_array")
if 'history' not in st.session_state:
    st.session_state.history = []

def load_agent(filename):
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    env = st.session_state.env
    agent = EnhancedDQNAgent(env.observation_space.shape[0], env.action_space.n, config['agent'], seed=42)
    
    full_path = os.path.join("data/models", filename)
    if os.path.exists(full_path):
        agent.load(full_path)
        st.sidebar.success(f"Loaded {filename}")
    else:
        st.sidebar.warning("Model file not found.")
    return agent

if st.sidebar.button("Load Selected Model"):
    st.session_state.agent = load_agent(model_option)

# Main Dashboard
st.title("🎢 Adaptive RL: CartPole Dashboard")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Simulation")
    placeholder = st.empty()
    q_placeholder = st.empty()
    
    if manual_mode:
        m_col1, m_col2 = st.columns(2)
        push_left = m_col1.button("⬅️ Push Left")
        push_right = m_col2.button("Push Right ➡️")

    if st.button("Run Episode"):
        if st.session_state.agent is None and not manual_mode:
            st.warning("Please load an agent or enable manual mode!")
        else:
            env = st.session_state.env
            env.change_parameters(gravity=gravity, masscart=masscart, masspole=masspole, length=length)
            
            state, _ = env.reset()
            score = 0
            done = False
            truncated = False
            
            while not (done or truncated):
                if manual_mode:
                    # Very simple manual control for demonstration
                    action = 0 if push_left else (1 if push_right else env.action_space.sample())
                else:
                    action = st.session_state.agent.act(state, eps=0.0)
                    q_values = st.session_state.agent.get_q_values(state)
                    
                    # Live Q-value bar chart
                    fig_q = go.Figure(go.Bar(x=["Left", "Right"], y=q_values, marker_color=['blue', 'orange']))
                    fig_q.update_layout(height=200, margin=dict(l=20, r=20, t=40, b=20), title="Agent's Confidence (Q-Values)")
                    q_placeholder.plotly_chart(fig_q, use_container_width=True)

                state, reward, done, truncated, _ = env.step(action)
                score += reward
                
                if render_mode:
                    img = env.render()
                    placeholder.image(img, caption=f"Score: {score}", use_container_width=True)
                    time.sleep(0.01 * (100 - sim_speed) / 100)
                
                if manual_mode: break # Just one step for manual for now or handle loop
            
            if not manual_mode:
                st.session_state.history.append(score)
                st.success(f"Episode Finished! Score: {score}")

with col2:
    st.subheader("Metrics & History")
    if st.session_state.history:
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=st.session_state.history, mode='lines+markers', name='Reward'))
        fig.update_layout(title="Reward History", xaxis_title="Episode", yaxis_title="Score")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data yet.")

st.divider()
st.subheader("🔬 Adaptation Module: Zero-Shot Challenge")
st.write("Compare the agent's performance in different gravity levels.")

scen_col1, scen_col2 = st.columns(2)

def run_test_set(params, name):
    env = AdaptiveCartPoleEnv(render_mode=None)
    env.change_parameters(**params)
    scores = []
    for _ in range(5):
        s, _ = env.reset()
        score = 0
        for _ in range(500):
            a = st.session_state.agent.act(s, eps=0.0)
            s, r, d, t, _ = env.step(a)
            score += r
            if d or t: break
        scores.append(score)
    return np.mean(scores)

if st.session_state.agent:
    if st.button("🚀 Run Comparative Adaptation Test"):
        with st.spinner("Testing..."):
            score_normal = run_test_set({"gravity": 9.8}, "Earth")
            score_jupiter = run_test_set({"gravity": 24.79}, "Jupiter")
            
            scen_col1.metric("Earth Score (Baseline)", f"{score_normal:.1f}")
            scen_col2.metric("Jupiter Score (Zero-Shot)", f"{score_jupiter:.1f}", 
                            delta=f"{score_jupiter - score_normal:.1f}", delta_color="inverse")
            
            if score_jupiter < score_normal * 0.7:
                st.warning("⚠️ Critical Performance Drop! This agent is not adapted to high gravity.")
            else:
                st.success("✅ Robust Performance! The agent handled the gravity change well.")
else:
    st.info("Load an agent to run tests.")
