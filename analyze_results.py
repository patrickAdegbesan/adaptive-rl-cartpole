import json
import numpy as np

print("="*70)
print("COMPREHENSIVE PROJECT ANALYSIS")
print("="*70)

# 1. Training Analysis
print("\n📊 TRAINING RESULTS:")
print("-"*70)
scores = np.load('data/results/training_scores.npy')
print(f"Total training episodes: {len(scores)}")
print(f"Maximum possible score in CartPole: 500.0 (episode terminates at 500 steps)")
print(f"Success threshold: 195.0 (considered 'solved')")
print(f"\nBest score achieved: {max(scores):.1f}")
print(f"Average of final 100 episodes: {np.mean(scores[-100:]):.2f}")
print(f"\nFirst episode reaching 180+ score: Episode #{next((i for i, s in enumerate(scores) if s >= 180), -1) + 1}")
print(f"First episode reaching 490+ score: Episode #{next((i for i, s in enumerate(scores) if s >= 490), -1) + 1}")

# Analyze when model started consistently performing well
consistent_good = []
for i in range(len(scores) - 100):
    if np.mean(scores[i:i+100]) >= 180:
        consistent_good.append(i)
        
if consistent_good:
    print(f"First episode where 100-episode average >= 180: Episode #{consistent_good[0] + 1}")
else:
    print("Never achieved 100-episode average >= 180")

# 2. Adaptation Results
print("\n🌍 ADAPTATION TEST RESULTS:")
print("-"*70)
with open('data/results/adaptation_results.json', 'r') as f:
    adaptation_data = json.load(f)

print(f"Number of scenarios tested: {len(adaptation_data)}")
print()

for scenario in adaptation_data:
    print(f"Scenario: {scenario['variation']}")
    print(f"  Parameters changed: {scenario['params']}")
    print(f"  Zero-shot score (no retraining): {scenario['zero_shot_score']:.2f}")
    print()

# 3. Paper Claims vs Reality
print("\n⚠️  DISCREPANCIES FOUND:")
print("-"*70)
print("\nPAPER CLAIMS:")
print("  - Earth baseline: 197.74")
print("  - Moon (low gravity): 500.00")  
print("  - Jupiter (high gravity): 85.30")
print("\nACTUAL DATA (from adaptation_results.json):")
print(f"  - HighGravity (g=15.0): {adaptation_data[0]['zero_shot_score']:.2f}")
print(f"  - LongPole (length=1.0): {adaptation_data[1]['zero_shot_score']:.2f}")
print(f"  - HeavyCart (mass=2.0): {adaptation_data[2]['zero_shot_score']:.2f}")
print(f"  - FastPhysics (tau=0.04): {adaptation_data[3]['zero_shot_score']:.2f}")
print("\n❌ The paper mentions Moon (1.62 g) and Jupiter (24.79 g)")
print("❌ But the actual test used High Gravity (15.0 g), NOT Jupiter")
print("❌ NO Moon test was actually run!")
print("❌ The diagram in the paper shows FAKE data!")

# 4. What was actually tested
print("\n✅ WHAT WAS ACTUALLY TESTED:")
print("-"*70)
print("The code tested these variations:")
print("  1. HighGravity: gravity increased to 15.0 m/s²")
print("  2. LongPole: pole length doubled to 1.0 m")
print("  3. HeavyCart: cart mass doubled to 2.0 kg")
print("  4. FastPhysics: simulation timestep doubled to 0.04s")
print("\nNONE of these match the 'Moon' and 'Jupiter' scenarios claimed in the paper!")

print("\n" + "="*70)
print("SUMMARY: The document contains fabricated data that doesn't match")
print("         the actual experiments that were run!")
print("="*70)
