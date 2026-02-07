# Deployment Guide

This project is deployed on **FREE** platforms - no payment required!

## 🚀 Live Demo (Streamlit Community Cloud)

### Deploy the Interactive Dashboard

1. **Go to** [Streamlit Community Cloud](https://share.streamlit.io/)
2. **Sign in** with your GitHub account
3. **Click** "New app"
4. **Fill in:**
   - Repository: `patrickAdegbesan/adaptive-rl-cartpole`
   - Branch: `main`
   - Main file path: `ui/enhanced_app.py`
5. **Click** "Deploy" (takes 2-3 minutes)
6. **Done!** You'll get a public URL like: `https://adaptive-rl-cartpole.streamlit.app`

### Requirements
- ✅ Public GitHub repository (already done)
- ✅ `requirements.txt` in root (already included)
- ✅ Streamlit app file (already at `ui/enhanced_app.py`)
- ✅ Pre-trained model files (already in `data/models/`)

**Cost:** 100% FREE forever for public repos!

---

## 📄 Academic Paper (GitHub Pages)

### Deploy the Documentation Website

1. **Go to** your repo settings: https://github.com/patrickAdegbesan/adaptive-rl-cartpole/settings/pages
2. **Under "Source"**, select:
   - Branch: `main`
   - Folder: `/ (root)` or `/docs`
3. **Click** "Save"
4. **Wait 1-2 minutes**, then visit:
   - Paper: `https://patrickadegbesan.github.io/adaptive-rl-cartpole/docs/paper.html`
   - Or custom domain: Follow GitHub's instructions

**Cost:** 100% FREE (included with all GitHub repos)

---

## 🎯 What Gets Deployed

### Streamlit App Features:
- ✅ Live CartPole simulation with real-time rendering
- ✅ Adjustable environment parameters (gravity, mass, pole length)
- ✅ AI decision log showing Q-values and actions
- ✅ Performance metrics and episode tracking
- ✅ Adaptation experiment runner

### GitHub Pages Features:
- ✅ Full academic paper with mathematical equations (MathJax)
- ✅ All figures and visualizations embedded
- ✅ Professional formatting with responsive design

---

## 📦 Local Testing Before Deployment

### Test Streamlit App Locally:
```bash
streamlit run ui/enhanced_app.py
```

### Test Paper HTML Locally:
1. Open `docs/paper.html` in any browser
2. Or use Live Server in VS Code

---

## 🔧 Troubleshooting

### Streamlit App Won't Start?
- Check that all model files exist in `data/models/`
- Verify `requirements.txt` has all dependencies
- Check the Streamlit Cloud logs for errors

### Paper Math Not Rendering?
- Make sure you're viewing the deployed GitHub Pages version (not raw HTML)
- MathJax requires internet connection to load

### Missing Files?
- Ensure all necessary files are committed and pushed to GitHub
- Check `.gitignore` isn't excluding important files

---

## 💡 Tips for Presentation

1. **Share the Streamlit URL** with your professor/reviewers
2. **Demo live** during your presentation using the deployed app
3. **Reference the paper** via the GitHub Pages link for the write-up
4. **Show the GitHub repo** for code inspection

Both platforms are trusted by academics and widely used for student projects!
