from src.adaptation.manager import AdaptationManager
import json

def main():
    manager = AdaptationManager()
    
    # Define experiment scenarios
    # 1. Increased Gravity
    # 2. Increased Pole Length
    # 3. Increased Cart Mass
    # 4. Combined changes
    
    scenarios = {
        "HighGravity": {"gravity": 15.0},
        "LongPole": {"length": 1.0}, # Default is 0.5
        "HeavyCart": {"masscart": 2.0},
        "FastPhysics": {"tau": 0.04}
    }
    
    results = manager.run_experiment(scenarios)
    
    print("\nExperiments Completed.")
    print("Summary:")
    for res in results:
        print(f"Scenario: {res['variation']}")
        print(f"  Zero-shot Score: {res['zero_shot_score']:.2f}")
        print(f"  Fine-tune Recovery: {res['fine_tune_recovery_episodes']} eps")
        print(f"  Scratch Recovery: {res['scratch_recovery_episodes']} eps")
        print("-" * 30)

if __name__ == "__main__":
    main()
