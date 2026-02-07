"""
Enhanced Adaptive RL CartPole - Interactive Dashboard
Group 17 | AI Course Project
"""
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
st.set_page_config(
    page_title="Adaptive RL CartPole - Group 17", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .analysis-box {
        background-color: #1e1e1e;
        border-left: 4px solid #4CAF50;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .status-running { color: #4CAF50; }
    .status-analyzing { color: #FFC107; }
    .status-complete { color: #2196F3; }
    .metric-card {
        background-color: #2b2b2b;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ==================== Session State ====================
if 'agent' not in st.session_state:
    st.session_state.agent = None
if 'env' not in st.session_state:
    st.session_state.env = AdaptiveCartPoleEnv(render_mode="rgb_array")
if 'history' not in st.session_state:
    st.session_state.history = []
if 'analysis_log' not in st.session_state:
    st.session_state.analysis_log = []
if 'current_status' not in st.session_state:
    st.session_state.current_status = "Idle"

# ==================== Helper Functions ====================
def add_analysis_log(message, status="info"):
    """Add timestamped message to analysis log"""
    timestamp = time.strftime("%H:%M:%S")
    st.session_state.analysis_log.append({
        "time": timestamp,
        "message": message,
        "status": status
    })
    # Keep only last 20 messages
    if len(st.session_state.analysis_log) > 20:
        st.session_state.analysis_log = st.session_state.analysis_log[-20:]

def load_agent(filename):
    """Load trained agent with error handling"""
    try:
        add_analysis_log(f"🔄 Loading model: {filename}", "analyzing")
        
        with open("configs/default.yaml", "r") as f:
            config = yaml.safe_load(f)
        
        env = st.session_state.env
        agent = EnhancedDQNAgent(
            env.observation_space.shape[0], 
            env.action_space.n, 
            config['agent'], 
            seed=42
        )
        
        full_path = os.path.join("data/models", filename)
        agent.load(full_path)
        
        add_analysis_log(f"✅ Successfully loaded {filename}", "complete")
        st.success(f"✅ Model loaded: {filename}")
        return agent
    except FileNotFoundError:
        add_analysis_log(f"❌ Model file not found: {filename}", "error")
        st.error(f"❌ Model file not found: {filename}")
        return None
    except Exception as e:
        add_analysis_log(f"❌ Error: {str(e)}", "error")
        st.error(f"❌ Error loading agent: {str(e)}")
        return None

def get_parameter_description(param_name, value):
    """Get description of what a parameter change means"""
    descriptions = {
        "gravity": {
            "low": "🌙 **Moon-like gravity** (1.62 m/s²) - Easier to balance, slower falling",
            "normal": "🌍 **Earth gravity** (9.8 m/s²) - Standard physics, balanced difficulty",
            "high": "🪐 **Jupiter-like gravity** (24.79 m/s²) - Much harder, pole falls quickly"
        },
        "masscart": {
            "low": "🪶 **Light cart** - More responsive but harder to stabilize",
            "normal": "⚖️ **Standard cart** - Balanced responsiveness",
            "high": "🏋️ **Heavy cart** - Sluggish movements, requires more force"
        },
        "masspole": {
            "low": "🎈 **Light pole** - Swings quickly, very sensitive",
            "normal": "📏 **Standard pole** - Moderate inertia",
            "high": "🔨 **Heavy pole** - High momentum, slower response"
        },
        "length": {
            "low": "📌 **Short pole** - Easier to balance, less leverage",
            "normal": "📐 **Medium pole** - Standard lever arm",
            "high": "🎣 **Long pole** - Harder to control, more leverage effect"
        }
    }
    
    # Determine category based on value ranges
    if param_name == "gravity":
        if value < 5: return descriptions["gravity"]["low"]
        elif value < 15: return descriptions["gravity"]["normal"]
        else: return descriptions["gravity"]["high"]
    elif param_name == "masscart":
        if value < 0.5: return descriptions["masscart"]["low"]
        elif value < 2: return descriptions["masscart"]["normal"]
        else: return descriptions["masscart"]["high"]
    elif param_name == "masspole":
        if value < 0.05: return descriptions["masspole"]["low"]
        elif value < 0.3: return descriptions["masspole"]["normal"]
        else: return descriptions["masspole"]["high"]
    elif param_name == "length":
        if value < 0.3: return descriptions["length"]["low"]
        elif value < 0.8: return descriptions["length"]["normal"]
        else: return descriptions["length"]["high"]
    
    return ""

# ==================== SIDEBAR ====================
st.sidebar.title("🎮 Agent Controls")
st.sidebar.markdown("**Load and configure your trained RL agent**")

# Model Selection
model_files = [f for f in os.listdir("data/models") if f.endswith(".pth")]
model_option = st.sidebar.selectbox(
    "Select Model",
    model_files,
    help="Choose a trained model file to load. 'best' models typically have highest scores."
)

if st.sidebar.button("🚀 Load Selected Model", type="primary"):
    st.session_state.agent = load_agent(model_option)

st.sidebar.divider()

# Simulation Controls
st.sidebar.subheader("⚙️ Simulation Settings")
sim_speed = st.sidebar.slider(
    "Simulation Speed", 
    1, 100, 80,
    help="Higher = faster simulation. Useful for quick testing."
)
render_mode = st.sidebar.checkbox(
    "Render Visuals", 
    value=True,
    help="Show live CartPole animation. Disable for faster processing."
)

st.sidebar.divider()

# Manual Override
st.sidebar.subheader("🕹️ Manual Control")
manual_mode = st.sidebar.toggle(
    "Manual Override", 
    value=False
)
if manual_mode:
    st.sidebar.info("**Manual Mode Active**\n\n" +
                   "Use keyboard arrows:\n" +
                   "- ⬅️ **Left Arrow**: Push cart left\n" +
                   "- ➡️ **Right Arrow**: Push cart right\n\n" +
                   "Test your own balancing skills!")

st.sidebar.divider()

# Environment Parameters
st.sidebar.subheader("🌍 Environment Parameters")
st.sidebar.markdown("Adjust physics to test agent adaptation")

gravity = st.sidebar.slider(
    "Gravity (m/s²)", 
    1.0, 50.0, 9.8,
    help="Gravitational acceleration. Earth=9.8, Moon=1.62, Jupiter=24.79"
)
st.sidebar.caption(get_parameter_description("gravity", gravity))

masscart = st.sidebar.slider(
    "Cart Mass (kg)", 
    0.1, 5.0, 1.0,
    help="Mass of the moving cart"
)
st.sidebar.caption(get_parameter_description("masscart", masscart))

masspole = st.sidebar.slider(
    "Pole Mass (kg)", 
    0.01, 1.0, 0.1,
    help="Mass of the pole to be balanced"
)
st.sidebar.caption(get_parameter_description("masspole", masspole))

length = st.sidebar.slider(
    "Pole Length (m)", 
    0.1, 2.0, 0.5,
    help="Half-length of the pole"
)
st.sidebar.caption(get_parameter_description("length", length))

# ==================== MAIN DASHBOARD ====================
st.title("🎢 Adaptive Reinforcement Learning: CartPole Dashboard")
st.markdown("**Group 17** | AI Course Project | Demonstrating RL Adaptation to Environmental Changes")

# Top Metrics Row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(
        "Agent Status",
        "Loaded ✅" if st.session_state.agent else "Not Loaded ❌",
        help="Whether a trained model is currently loaded"
    )
with col2:
    st.metric(
        "Episodes Run",
        len(st.session_state.history),
        help="Total number of episodes simulated this session"
    )
with col3:
    avg_score = np.mean([h['score'] for h in st.session_state.history]) if st.session_state.history else 0
    st.metric(
        "Avg Score",
        f"{avg_score:.1f}",
        help="Average reward across all episodes"
    )
with col4:
    st.metric(
        "Current Mode",
        "Manual 🕹️" if manual_mode else "AI 🤖",
        help="Who's controlling the cart: Human or AI"
    )

st.divider()

# Main Content Area
main_col1, main_col2 = st.columns([2, 1])

with main_col1:
    st.subheader("📺 Live Simulation")
    
    simulation_placeholder = st.empty()
    status_placeholder = st.empty()
    
    # Manual control buttons (shown when manual mode is active)
    if manual_mode:
        st.markdown("### 🎮 Manual Controls")
        col_left, col_center, col_right = st.columns([1, 1, 1])
        with col_left:
            left_pressed = st.button("⬅️ Push LEFT", use_container_width=True, key="manual_left")
        with col_center:
            st.markdown("<div style='text-align: center; padding-top: 8px;'>Choose your move!</div>", unsafe_allow_html=True)
        with col_right:
            right_pressed = st.button("➡️ Push RIGHT", use_container_width=True, key="manual_right")
        
        # Store manual action in session state
        if left_pressed:
            st.session_state.manual_action = 0
        elif right_pressed:
            st.session_state.manual_action = 1
    
    # Run Episode Button
    if st.button("▶️ Run Episode", type="primary"):
        if st.session_state.agent is None:
            st.error("⚠️ Please load a model first!")
        else:
            add_analysis_log("🎬 Starting new episode...", "running")
            status_placeholder.info("🔄 **Status**: Running episode...")
            
            # Reset environment with current parameters
            st.session_state.env.change_parameters(
                gravity=gravity,
                masscart=masscart,
                masspole=masspole,
                length=length
            )
            
            add_analysis_log(f"🌍 Environment configured: g={gravity:.1f}, cart={masscart:.1f}kg", "info")
            
            state, info = st.session_state.env.reset()
            done = False
            total_reward = 0
            steps = 0
            
            add_analysis_log("🧠 AI analyzing initial state...", "analyzing")
            
            # Import matplotlib for rendering
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches
            from io import BytesIO
            
            # Create progress bar for real-time updates
            progress_bar = st.progress(0)
            
            while not done and steps < 500:
                # Get action from agent or manual control
                if manual_mode:
                    # In manual mode, use a simple heuristic or let user control via buttons
                    # For now, use a simple angle-based policy as placeholder
                    action = 1 if state[2] > 0 else 0  # Simple: move right if pole leaning right
                    q_values = [0, 0]  # Placeholder
                    
                    # Note: Real-time button control in Streamlit is limited
                    # This is a simplified version for demonstration
                else:
                    action = st.session_state.agent.act(state, eps=0.0)
                    q_values = st.session_state.agent.get_q_values(state)
                
                # Render CartPole visualization every 1 step for smooth animation
                if render_mode:
                    # Update progress bar
                    progress_bar.progress(min(steps / 500, 1.0))
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.set_xlim(-2.5, 2.5)
                    ax.set_ylim(-0.5, 2.5)
                    ax.set_aspect('equal')
                    ax.grid(True, alpha=0.3)
                    ax.set_title(f"CartPole Balance - Step {steps} | Score: {total_reward:.1f}", 
                                fontsize=14, fontweight='bold')
                    
                    # Extract state
                    cart_pos, cart_vel, pole_angle, pole_vel = state
                    
                    # Draw track
                    ax.plot([-2.5, 2.5], [-0.15, -0.15], 'k-', linewidth=3)
                    
                    # Draw cart
                    cart_width, cart_height = 0.5, 0.3
                    cart_rect = patches.Rectangle(
                        (cart_pos - cart_width/2, -cart_height/2),
                        cart_width, cart_height,
                        facecolor='steelblue', edgecolor='black', linewidth=2.5
                    )
                    ax.add_patch(cart_rect)
                    
                    # Draw pole
                    pole_length = length * 2  # Full length
                    pole_x = cart_pos + pole_length * np.sin(pole_angle)
                    pole_y = pole_length * np.cos(pole_angle)
                    ax.plot([cart_pos, pole_x], [0, pole_y], 'brown', linewidth=6)
                    ax.plot(pole_x, pole_y, 'ro', markersize=12)
                    
                    # Draw force arrow
                    arrow_color = 'red' if action == 1 else 'blue'
                    arrow_direction = 0.4 if action == 1 else -0.4
                    ax.arrow(cart_pos, -0.4, arrow_direction, 0,
                            head_width=0.15, head_length=0.12, 
                            fc=arrow_color, ec=arrow_color, linewidth=2)
                    ax.text(cart_pos + arrow_direction/2, -0.65, 
                           f"{'RIGHT' if action == 1 else 'LEFT'}", 
                           ha='center', fontsize=10, fontweight='bold', color=arrow_color)
                    
                    # Convert to image
                    buf = BytesIO()
                    plt.savefig(buf, format='png', dpi=80, bbox_inches='tight')
                    plt.close(fig)
                    buf.seek(0)
                    
                    # Display in placeholder with immediate update
                    simulation_placeholder.image(buf, use_container_width=True)
                    
                    # Force a small delay to allow UI update
                    time.sleep(0.05)
                
                # Log AI decision every 50 steps
                if steps % 50 == 0:
                    action_name = "LEFT" if action == 0 else "RIGHT"
                    confidence = max(q_values)
                    add_analysis_log(
                        f"🎯 Step {steps}: AI chose {action_name} (confidence: {confidence:.3f})",
                        "analyzing"
                    )
                
                # Take step
                next_state, reward, terminated, truncated, info = st.session_state.env.step(action)
                done = terminated or truncated
                
                total_reward += reward
                state = next_state
                steps += 1
            
            # Clear progress bar when done
            progress_bar.empty()
            
            # Episode complete
            st.session_state.history.append({
                'score': total_reward,
                'steps': steps,
                'gravity': gravity
            })
            
            add_analysis_log(
                f"🏁 Episode complete! Score: {total_reward:.1f}, Steps: {steps}",
                "complete"
            )
            
            status_placeholder.success(f"✅ **Episode Complete!** Score: {total_reward:.1f} | Steps: {steps}")
            st.balloons()

with main_col2:
    st.subheader("🔍 Live AI Analysis")
    st.markdown("**Real-time insights into agent decision-making**")
    
    # Analysis Log Display
    analysis_container = st.container(height=400)
    with analysis_container:
        if st.session_state.analysis_log:
            for entry in reversed(st.session_state.analysis_log[-15:]):
                status_class = "status-complete" if "✅" in entry["message"] else \
                              "status-analyzing" if "🔄" in entry["message"] or "🧠" in entry["message"] else \
                              "status-running"
                
                st.markdown(
                    f"<div class='analysis-box'>"
                    f"<span style='opacity: 0.6;'>[{entry['time']}]</span><br>"
                    f"<span class='{status_class}'>{entry['message']}</span>"
                    f"</div>",
                    unsafe_allow_html=True
                )
        else:
            st.info("📝 **No activity yet**\n\nLoad a model and run an episode to see AI analysis here.")
    
    if st.button("🗑️ Clear Log"):
        st.session_state.analysis_log = []
        st.rerun()

st.divider()

# Historical Performance
st.subheader("📊 Historical Performance")
st.markdown("**Track agent performance across different episodes and environments**")

if st.session_state.history:
    # Create performance chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=[h['score'] for h in st.session_state.history],
        mode='lines+markers',
        name='Episode Score',
        line=dict(color='#4CAF50', width=3),
        marker=dict(size=8)
    ))
    fig.update_layout(
        title="Episode Scores Over Time",
        xaxis_title="Episode Number",
        yaxis_title="Total Reward",
        hovermode='x unified',
        template='plotly_dark'
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("📈 **No data yet** - Run some episodes to see performance trends")

# Adaptation Experiment
st.divider()
st.subheader("🧪 Comparative Adaptation Test")
st.markdown("**Test how the agent performs across different physics environments**")

if st.button("🔬 Run Adaptation Experiment"):
    if st.session_state.agent is None:
        st.error("⚠️ Please load a model first!")
    else:
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        results = {}
        environments = {
            "Earth (Default)": {"gravity": 9.8},
            "Moon (Low G)": {"gravity": 1.62},
            "Jupiter (High G)": {"gravity": 24.79}
        }
        
        add_analysis_log("🔬 Starting adaptation experiment...", "analyzing")
        
        for idx, (env_name, params) in enumerate(environments.items()):
            status_text.info(f"🧪 Testing environment: **{env_name}**")
            add_analysis_log(f"Testing {env_name} environment...", "analyzing")
            
            st.session_state.env.change_parameters(**params)
            
            scores = []
            for trial in range(3):
                state, _ = st.session_state.env.reset()
                done = False
                total_reward = 0
                steps = 0
                
                while not done and steps < 500:
                    action = st.session_state.agent.act(state, eps=0.0)
                    state, reward, terminated, truncated, _ = st.session_state.env.step(action)
                    done = terminated or truncated
                    total_reward += reward
                    steps += 1
                
                scores.append(total_reward)
            
            results[env_name] = np.mean(scores)
            progress_bar.progress((idx + 1) / len(environments))
        
        progress_bar.empty()
        status_text.empty()
        
        # Display results
        add_analysis_log("✅ Adaptation experiment complete!", "complete")
        
        st.success("**✅ Experiment Complete!**")
        
        col1, col2, col3 = st.columns(3)
        for col, (env_name, score) in zip([col1, col2, col3], results.items()):
            with col:
                emoji = "🌍" if "Earth" in env_name else "🌙" if "Moon" in env_name else "🪐"
                st.markdown(f"### {emoji} {env_name}")
                st.metric("Avg Score", f"{score:.1f}")
        
        st.markdown("---")
        st.markdown("### 📊 Analysis")
        baseline = results["Earth (Default)"]
        st.write(f"**Baseline (Earth):** {baseline:.1f} points")
        
        for env_name, score in results.items():
            if env_name != "Earth (Default)":
                change = ((score - baseline) / baseline * 100)
                emoji = "✅" if abs(change) < 20 else "⚠️"
                st.write(f"{emoji} **{env_name}:** {score:.1f} ({change:+.1f}% vs baseline)")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; opacity: 0.6; padding: 20px;'>
    <p><strong>Group 17: Adaptive Reinforcement Learning Project</strong></p>
    <p>Demonstrating DQN agent adaptation to environmental changes | CartPole-v1 Environment</p>
</div>
""", unsafe_allow_html=True)
