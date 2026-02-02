"""
Group 17: Adaptive RL CartPole - Demonstration Interface
Run with: python ui/gradio_app.py
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import patches
import io
from PIL import Image
import yaml

from src.environments.adaptive_cartpole import AdaptiveCartPoleEnv
from src.agents.enhanced_dqn_agent import EnhancedDQNAgent

# ==================== Configuration ====================
MODEL_PATH = "data/models/baseline_model_best.pth"
ENV_CONFIGS = {
    "Default (Earth)": {"gravity": 9.8},
    "High Gravity (Jupiter)": {"gravity": 24.79},
    "Low Gravity (Moon)": {"gravity": 1.62},
    "Long Pole": {"length": 1.0},
    "Heavy Cart": {"masscart": 2.0},
}

# ==================== Core Simulation Engine ====================
class CartPoleVisualizer:
    def __init__(self):
        self.env = None
        self.agent = None
        self.config = None
        self.current_env_name = "Default (Earth)"
        self.current_state = None
        self.total_reward = 0
        self.episode_rewards = []
        self.q_history = []
        
    def load_agent(self):
        """Load the trained DQN agent"""
        if not os.path.exists(MODEL_PATH):
            return "❌ Error: Model file not found at " + MODEL_PATH
        
        try:
            # Load config
            with open("configs/default.yaml", "r") as f:
                self.config = yaml.safe_load(f)
            
            self.env = AdaptiveCartPoleEnv()
            state_dim = self.env.observation_space.shape[0]
            action_dim = self.env.action_space.n
            
            self.agent = EnhancedDQNAgent(
                state_size=state_dim,
                action_size=action_dim,
                config=self.config['agent'],
                seed=42
            )
            self.agent.load(MODEL_PATH)
            self.reset_simulation()
            return "✅ Agent loaded successfully from baseline_model_best.pth"
        except Exception as e:
            return f"❌ Error loading agent: {str(e)}"
    
    def switch_environment(self, env_name):
        """Switch to a different physics configuration"""
        self.current_env_name = env_name
        params = ENV_CONFIGS.get(env_name, {})
        self.env = AdaptiveCartPoleEnv()
        self.env.change_parameters(**params)
        self.reset_simulation()
        return f"✅ Switched to: {env_name}"
    
    def reset_simulation(self):
        """Reset the current episode"""
        if self.env:
            self.current_state, _ = self.env.reset()
            self.total_reward = 0
            return "✅ Simulation reset"
        return "❌ Environment not loaded"
    
    def get_q_values(self, state):
        """Get Q-values for the current state"""
        if self.agent:
            q_vals = self.agent.get_q_values(state)
            return {"left": float(q_vals[0]), "right": float(q_vals[1])}
        return {"left": 0, "right": 0}
    
    def step_simulation(self):
        """Take one simulation step"""
        if not self.env or not self.agent or self.current_state is None:
            return None, 0, 0, "❌ System not initialized"
        
        # Get action from agent
        action = self.agent.act(self.current_state, eps=0.0)
        q_vals = self.get_q_values(self.current_state)
        
        # Take step
        next_state, reward, done, truncated, _ = self.env.step(action)
        self.total_reward += reward
        self.current_state = next_state
        
        # Check if episode ended
        status = f"✅ Running (Score: {self.total_reward})"
        if done or truncated:
            self.episode_rewards.append(self.total_reward)
            status = f"🎯 Episode ended! Score: {self.total_reward}"
            self.reset_simulation()
        
        return self.create_visualization(), q_vals["left"], q_vals["right"], status
    
    def create_visualization(self):
        """Create matplotlib visualization of the CartPole"""
        if self.current_state is None:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(0.5, 0.5, "Load Agent to Start", ha='center', va='center', fontsize=20)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            plt.close(fig)
            buf.seek(0)
            return Image.open(buf)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # ===== LEFT: CartPole Visualization =====
        ax1.clear()
        ax1.set_xlim(-2.5, 2.5)
        ax1.set_ylim(-0.5, 2.5)
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3)
        ax1.set_title(f"CartPole - {self.current_env_name}\nScore: {self.total_reward}", 
                     fontsize=14, fontweight='bold')
        
        # Extract state
        cart_pos, cart_vel, pole_angle, pole_vel = self.current_state
        
        # Draw track
        ax1.plot([-2.5, 2.5], [-0.15, -0.15], 'k-', linewidth=3)
        
        # Draw cart
        cart_width, cart_height = 0.5, 0.3
        cart_rect = patches.Rectangle(
            (cart_pos - cart_width/2, -cart_height/2),
            cart_width, cart_height,
            facecolor='steelblue', edgecolor='black', linewidth=2.5
        )
        ax1.add_patch(cart_rect)
        
        # Draw pole
        pole_length = 1.0
        pole_x = cart_pos + pole_length * np.sin(pole_angle)
        pole_y = pole_length * np.cos(pole_angle)
        ax1.plot([cart_pos, pole_x], [0, pole_y], 'brown', linewidth=6)
        ax1.plot(pole_x, pole_y, 'ro', markersize=12)
        
        # Draw force arrow
        q_vals = self.get_q_values(self.current_state)
        action = 0 if q_vals["left"] > q_vals["right"] else 1
        arrow_color = 'red' if action == 1 else 'blue'
        arrow_direction = 0.4 if action == 1 else -0.4
        ax1.arrow(cart_pos, -0.4, arrow_direction, 0,
                 head_width=0.15, head_length=0.12, fc=arrow_color, ec=arrow_color, linewidth=2)
        ax1.text(cart_pos + arrow_direction/2, -0.65, 
                f"{'RIGHT' if action == 1 else 'LEFT'}", 
                ha='center', fontsize=10, fontweight='bold', color=arrow_color)
        
        # ===== RIGHT: Q-Value Bar Chart =====
        ax2.clear()
        actions = ['LEFT', 'RIGHT']
        q_values = [q_vals["left"], q_vals["right"]]
        colors = ['#3498db' if q == max(q_values) else '#95a5a6' for q in q_values]
        
        bars = ax2.bar(actions, q_values, color=colors, edgecolor='black', linewidth=2)
        ax2.set_ylabel('Q-Value (Scaled)', fontsize=11, fontweight='bold')
        ax2.set_title('Agent Decision Confidence', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
        
        # Add value labels on bars
        for bar, val in zip(bars, q_values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, height + (0.02 if height > 0 else -0.08),
                    f'{val:.3f}', ha='center', va='bottom' if height > 0 else 'top', 
                    fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        
        # Convert matplotlib figure to PIL Image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf)

# ==================== Gradio Interface ====================
visualizer = CartPoleVisualizer()

def create_interface():
    """Create the Gradio interface"""
    
    with gr.Blocks(title="Adaptive RL CartPole - Group 17", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🎮 Adaptive Reinforcement Learning: CartPole Balance
        **Group 17** | AI Course Project | Demonstrating RL Adaptation to Environmental Changes
        
        This interface showcases a Deep Q-Network (DQN) agent trained to balance a pole on a moving cart, 
        and its ability to adapt to different physics environments.
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                # ===== Control Panel =====
                gr.Markdown("### ⚙️ Control Panel")
                
                load_btn = gr.Button("🚀 Load Trained Agent", variant="primary", size="lg")
                load_status = gr.Textbox(label="Status", value="Click 'Load Trained Agent' to begin", interactive=False)
                
                gr.Markdown("---")
                
                env_dropdown = gr.Dropdown(
                    choices=list(ENV_CONFIGS.keys()),
                    value="Default (Earth)",
                    label="🌍 Environment Configuration",
                    info="Select different physics to test adaptation"
                )
                
                gr.Markdown("---")
                
                with gr.Row():
                    reset_btn = gr.Button("🔄 Reset", size="sm")
                    step_btn = gr.Button("▶️ Step", size="sm", variant="secondary")
                
                auto_btn = gr.Button("⚡ Auto-Run Episode", variant="primary")
                
                gr.Markdown("---")
                
                # ===== Metrics Panel =====
                gr.Markdown("### 📊 Performance Metrics")
                current_score = gr.Number(label="Current Episode Score", value=0, interactive=False)
                avg_score = gr.Number(label="Session Average", value=0, interactive=False, precision=2)
                episode_count = gr.Number(label="Episodes Completed", value=0, interactive=False, precision=0)
                
                gr.Markdown("**Q-Values (Agent's Confidence)**")
                q_left = gr.Number(label="Q(LEFT)", value=0, interactive=False, precision=4)
                q_right = gr.Number(label="Q(RIGHT)", value=0, interactive=False, precision=4)
                
                gr.Markdown("---")
                
                # ===== Adaptation Test =====
                gr.Markdown("### 🔬 Adaptation Experiment")
                gr.Markdown("Compare performance across environments")
                test_btn = gr.Button("🧪 Run Adaptation Test", variant="secondary")
            
            with gr.Column(scale=2):
                # ===== Main Visualization =====
                gr.Markdown("### 📺 Live Simulation")
                video_output = gr.Image(label="CartPole Visualization", type="pil", height=400)
                status_text = gr.Textbox(label="Simulation Status", value="Ready", interactive=False)
                
                # ===== Results Panel =====
                test_output = gr.Markdown("", visible=False)
        
        # ===== Event Handlers =====
        def on_load():
            status = visualizer.load_agent()
            viz = visualizer.create_visualization()
            q_vals = visualizer.get_q_values(visualizer.current_state) if visualizer.current_state is not None else {"left": 0, "right": 0}
            return status, viz, 0, 0, 0, q_vals["left"], q_vals["right"], "Agent loaded. Click 'Auto-Run Episode' or 'Step' to begin.", ""
        
        def on_reset():
            visualizer.reset_simulation()
            viz = visualizer.create_visualization()
            q_vals = visualizer.get_q_values(visualizer.current_state) if visualizer.current_state is not None else {"left": 0, "right": 0}
            return viz, 0, q_vals["left"], q_vals["right"], "Simulation reset"
        
        def on_step():
            if not visualizer.agent:
                return None, 0, 0, 0, 0, 0, "❌ Load agent first"
            
            viz, q_left_val, q_right_val, status = visualizer.step_simulation()
            current = visualizer.total_reward
            avg = np.mean(visualizer.episode_rewards) if visualizer.episode_rewards else 0
            count = len(visualizer.episode_rewards)
            
            return viz, current, avg, count, q_left_val, q_right_val, status
        
        def on_env_change(env_name):
            # Immediate feedback
            status = f"⏳ Switching to {env_name}..."
            
            # Actually switch
            visualizer.switch_environment(env_name)
            viz = visualizer.create_visualization()
            q_vals = visualizer.get_q_values(visualizer.current_state) if visualizer.current_state is not None else {"left": 0, "right": 0}
            
            return f"✅ Switched to: {env_name}", viz, 0, 0, 0, q_vals["left"], q_vals["right"], f"Environment changed to {env_name}"
        
        def on_auto_run():
            if not visualizer.agent:
                return None, 0, 0, 0, 0, 0, "❌ Load agent first"
            
            # Run until episode ends
            max_steps = 500
            for _ in range(max_steps):
                viz, q_left_val, q_right_val, status = visualizer.step_simulation()
                if "ended" in status:
                    break
            
            current = visualizer.total_reward
            avg = np.mean(visualizer.episode_rewards) if visualizer.episode_rewards else 0
            count = len(visualizer.episode_rewards)
            
            return viz, current, avg, count, q_left_val, q_right_val, status
        
        def on_adaptation_test():
            if not visualizer.agent:
                return gr.update(value="❌ Load agent first", visible=True)
            
            results = []
            
            # Test each environment
            for env_name in ["Default (Earth)", "High Gravity (Jupiter)", "Low Gravity (Moon)"]:
                visualizer.switch_environment(env_name)
                scores = []
                
                for trial in range(3):
                    visualizer.reset_simulation()
                    for _ in range(500):
                        _, _, _, status = visualizer.step_simulation()
                        if "ended" in status:
                            scores.append(visualizer.episode_rewards[-1])
                            break
                
                avg_score = np.mean(scores) if scores else 0
                results.append((env_name, avg_score))
            
            # Generate report
            report = f"""
## 🧪 Adaptation Test Results

| Environment | Avg Score (3 trials) | Performance |
|-------------|---------------------|-------------|
"""
            baseline = results[0][1]
            for env_name, score in results:
                drop_percent = ((baseline - score) / baseline * 100) if baseline > 0 else 0
                emoji = "✅" if drop_percent < 20 else "⚠️" if drop_percent < 50 else "❌"
                report += f"| {env_name} | **{score:.1f}** | {emoji} {-drop_percent:+.1f}% |\n"
            
            report += f"""
### 📊 Key Findings:
- **Baseline Performance:** {baseline:.1f} points in Default (Earth) environment
- **Adaptation Challenge:** Performance varies with environmental changes
- **Zero-Shot Transfer:** Agent demonstrates {results[1][1]/baseline*100:.0f}% retention in high gravity
            """
            
            # Reset to default
            visualizer.switch_environment("Default (Earth)")
            
            return gr.update(value=report, visible=True)
        
        # ===== Connect Events =====
        load_btn.click(
            fn=on_load,
            outputs=[load_status, video_output, current_score, avg_score, episode_count, q_left, q_right, status_text, test_output]
        )
        
        reset_btn.click(
            fn=on_reset,
            outputs=[video_output, current_score, q_left, q_right, status_text]
        )
        
        step_btn.click(
            fn=on_step,
            outputs=[video_output, current_score, avg_score, episode_count, q_left, q_right, status_text]
        )
        
        env_dropdown.change(
            fn=on_env_change,
            inputs=[env_dropdown],
            outputs=[status_text, video_output, current_score, avg_score, episode_count, q_left, q_right, status_text]
        )
        
        auto_btn.click(
            fn=on_auto_run,
            outputs=[video_output, current_score, avg_score, episode_count, q_left, q_right, status_text]
        )
        
        test_btn.click(
            fn=on_adaptation_test,
            outputs=[test_output]
        )
    
    return demo

# ==================== Main Execution ====================
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Launching Adaptive RL CartPole Interface - Group 17")
    print("=" * 60)
    print("📁 Model path:", MODEL_PATH)
    print("🌐 Opening web interface at: http://localhost:7860")
    print("=" * 60)
    
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
