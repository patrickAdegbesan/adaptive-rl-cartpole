
import shutil
import os

# User uploaded these files in the last turn
uploaded_files = [
    "C:/Users/seuna/.gemini/antigravity/brain/f14d2a20-e701-4ec9-81fb-c8812ebcacf6/uploaded_media_0_1770068511954.png",
    "C:/Users/seuna/.gemini/antigravity/brain/f14d2a20-e701-4ec9-81fb-c8812ebcacf6/uploaded_media_1_1770068511954.png",
    "C:/Users/seuna/.gemini/antigravity/brain/f14d2a20-e701-4ec9-81fb-c8812ebcacf6/uploaded_media_2_1770068511954.png",
    "C:/Users/seuna/.gemini/antigravity/brain/f14d2a20-e701-4ec9-81fb-c8812ebcacf6/uploaded_media_3_1770068511954.png",
    "C:/Users/seuna/.gemini/antigravity/brain/f14d2a20-e701-4ec9-81fb-c8812ebcacf6/uploaded_media_4_1770068511954.png",
    "C:/Users/seuna/.gemini/antigravity/brain/f14d2a20-e701-4ec9-81fb-c8812ebcacf6/uploaded_media_0_1770068817025.png",
    "C:/Users/seuna/.gemini/antigravity/brain/f14d2a20-e701-4ec9-81fb-c8812ebcacf6/uploaded_media_1_1770068817025.png",
    "C:/Users/seuna/.gemini/antigravity/brain/f14d2a20-e701-4ec9-81fb-c8812ebcacf6/uploaded_media_2_1770068817025.png",
    "C:/Users/seuna/.gemini/antigravity/brain/f14d2a20-e701-4ec9-81fb-c8812ebcacf6/uploaded_media_3_1770068817025.png",
    "C:/Users/seuna/.gemini/antigravity/brain/f14d2a20-e701-4ec9-81fb-c8812ebcacf6/uploaded_media_4_1770068817025.png"
]

target_dir = r"c:/Users/seuna/project/RL game/docs/assets"
if not os.path.exists(target_dir):
    os.makedirs(target_dir)

# Map specific images to meaningful names based on their visual content (implied order)
# The user sent 2 batches. The second batch (latest) has the "Action" shots.
# Batch 1: 0-4 (likely dashboard setup)
# Batch 2: 5-9 (likely running episode & results)

mapping = {
    # From Batch 1 (Setup/Static)
    "uploaded_media_0_1770068511954.png": "dashboard_overview.png",
    
    # From Batch 2 (Action/Results) - Replacing names if duplicates exist to use the best ones
    "uploaded_media_1_1770068817025.png": "live_simulation.png", # Action shot
    "uploaded_media_3_1770068817025.png": "adaptation_results.png", # Results table
    "uploaded_media_4_1770068817025.png": "env_parameters.png"  # Side panel
}

for src in uploaded_files:
    filename = os.path.basename(src)
    if filename in mapping:
        dst = os.path.join(target_dir, mapping[filename])
        shutil.copy2(src, dst)
        print(f"Saved {dst}")
    else:
        # Save others just in case with generic names
        dst = os.path.join(target_dir, filename)
        shutil.copy2(src, dst)

print("✅ Artifacts saved to docs/assets/")
