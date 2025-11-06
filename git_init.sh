#!/bin/bash

# Git Repository Initialization Script
# Author: Tadanobu Chuyo Kamijo
# Date: 2025-11-06

echo "=========================================="
echo "Git Repository Initialization"
echo "=========================================="
echo ""

# 現在のディレクトリ確認
echo "📁 Current directory: $(pwd)"
echo ""

# Git初期化
echo "🔧 Initializing Git repository..."
git init

if [ $? -ne 0 ]; then
    echo "❌ Error: Git initialization failed"
    exit 1
fi

echo "   ✅ Git repository initialized"
echo ""

# Git設定確認
echo "👤 Checking Git configuration..."
GIT_NAME=$(git config user.name)
GIT_EMAIL=$(git config user.email)

if [ -z "$GIT_NAME" ] || [ -z "$GIT_EMAIL" ]; then
    echo "⚠️  Warning: Git user not configured"
    echo ""
    echo "Please run:"
    echo "  git config --global user.name \"Tadanobu Chuyo Kamijo\""
    echo "  git config --global user.email \"tadanobu@cs.u-ryukyu.ac.jp\""
    echo ""
    read -p "Configure now? (y/n): " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        git config --global user.name "Tadanobu Chuyo Kamijo"
        git config --global user.email "tadanobu@cs.u-ryukyu.ac.jp"
        echo "   ✅ Git user configured"
    fi
else
    echo "   ✅ Git user: $GIT_NAME <$GIT_EMAIL>"
fi
echo ""

# ファイル追加
echo "📦 Adding files to Git..."
git add .

if [ $? -ne 0 ]; then
    echo "❌ Error: Failed to add files"
    exit 1
fi

echo "   ✅ Files added"
echo ""

# ファイル数確認
FILE_COUNT=$(git diff --cached --numstat | wc -l)
echo "   📊 Number of files to commit: $FILE_COUNT"
echo ""

# コミット
echo "💾 Creating initial commit..."
git commit -m "Initial commit: Complete research code and data

- Experimental scripts for differential inhibition analysis
- Statistical analysis and visualization code
- Complete results (JSON) and figures (PNG/TIFF)
- Documentation and README

Author: Tadanobu Chuyo Kamijo
Email: tadanobu@cs.u-ryukyu.ac.jp
Institution: University of the Ryukyus
"

if [ $? -ne 0 ]; then
    echo "❌ Error: Commit failed"
    exit 1
fi

echo "   ✅ Initial commit created"
echo ""

# ブランチ名をmainに変更
echo "🌿 Setting default branch to 'main'..."
git branch -M main
echo "   ✅ Branch set to 'main'"
echo ""

# 状態確認
echo "=========================================="
echo "📊 Repository Status"
echo "=========================================="
git log --oneline -1
echo ""
git status
echo ""

echo "=========================================="
echo "✅ Git initialization complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Create GitHub repository:"
echo "   https://github.com/new"
echo ""
echo "2. Add remote origin:"
echo "   git remote add origin https://github.com/YOUR_USERNAME/dentate-gyrus-differential-inhibition.git"
echo ""
echo "3. Push to GitHub:"
echo "   git push -u origin main"
echo ""
