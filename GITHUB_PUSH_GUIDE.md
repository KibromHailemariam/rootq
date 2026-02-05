# How to Push Your Project to GitHub - Step by Step

## Prerequisites

Before starting, make sure you have:
- Git installed on your computer
- A GitHub account
- Your project folder ready

---

## Step 1: Check if Git is Installed

```bash
git --version
```

**If not installed:**
- Ubuntu/Linux: `sudo apt install git`
- Mac: `brew install git`
- Windows: Download from https://git-scm.com/

---

## Step 2: Configure Git (First Time Only)

```bash
# Set your name
git config --global user.name "Your Name"

# Set your email (use your GitHub email)
git config --global user.email "your.email@example.com"

# Verify configuration
git config --list
```

---

## Step 3: Initialize Git in Your Project

```bash
# Navigate to your project folder
cd ~/Downloads/AI-Driven_Credit_Scoring_Model-main

# Initialize git repository
git init

# Check status
git status
```

**Output:** You'll see all your files listed as "untracked"

---

## Step 4: Create .gitignore File

**Why?** Don't push unnecessary files (virtual environments, cache, etc.)

```bash
# Create .gitignore file
cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Jupyter Notebook
.ipynb_checkpoints
*.ipynb_checkpoints/

# Virtual Environment
venv/
ENV/
env/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Model files (too large for GitHub)
*.pkl
*.joblib
*.h5
*.model

# Data files (if large)
*.csv
*.xlsx
*.json
data/
datasets/

# Logs
*.log
EOF
```

---

## Step 5: Add Files to Git

```bash
# Add all files (respecting .gitignore)
git add .

# Check what will be committed
git status
```

**You should see files in green (staged for commit)**

---

## Step 6: Make Your First Commit

```bash
# Commit with a message
git commit -m "Initial commit: Credit Scoring Model project"

# Verify commit
git log
```

---

## Step 7: Create Repository on GitHub

### Option A: Using GitHub Website

1. Go to https://github.com
2. Click the **"+"** icon (top right)
3. Click **"New repository"**
4. Fill in details:
   - **Repository name:** `credit-scoring-model`
   - **Description:** "AI-Driven Credit Scoring Model for Buy-Now-Pay-Later Service"
   - **Public** or **Private** (your choice)
   - **DO NOT** check "Initialize with README" (you already have files)
5. Click **"Create repository"**

### Option B: Using GitHub CLI (if installed)

```bash
gh repo create credit-scoring-model --public --source=. --remote=origin
```

---

## Step 8: Connect Local Repository to GitHub

**After creating the repository, GitHub shows you commands. Use these:**

```bash
# Add remote repository
git remote add origin https://github.com/YOUR_USERNAME/credit-scoring-model.git

# Verify remote
git remote -v
```

**Replace `YOUR_USERNAME` with your actual GitHub username!**

---

## Step 9: Push to GitHub

```bash
# Push to GitHub (first time)
git push -u origin main
```

**If you get an error about "master" vs "main":**

```bash
# Rename branch to main
git branch -M main

# Then push
git push -u origin main
```

**You'll be asked for GitHub credentials:**
- Username: Your GitHub username
- Password: Use a **Personal Access Token** (not your password!)

---

## Step 10: Create Personal Access Token (If Needed)

**GitHub no longer accepts passwords for git operations. You need a token.**

1. Go to https://github.com/settings/tokens
2. Click **"Generate new token"** → **"Generate new token (classic)"**
3. Give it a name: "Git Push Token"
4. Select scopes:
   - ✓ **repo** (all)
5. Click **"Generate token"**
6. **COPY THE TOKEN** (you won't see it again!)
7. Use this token as your password when pushing

---

## Step 11: Verify Upl