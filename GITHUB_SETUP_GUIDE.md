# GitHub準備完全ガイド - Tadanobu Chuyo Kamijo

作成日: 2025年11月6日  
ステータス: ✅ すぐにアップロード可能

---

## 🎯 概要

このガイドでは、`src`ディレクトリをGitHubリポジトリとして公開する手順を説明します。

**現在のディレクトリ構造**:
```
/Users/tadanobu/.../src/
├── experiments/
├── analysis/
├── visualization/
├── models/
├── utils/
├── figures/
└── results/
```

**目標**: `dentate-gyrus-differential-inhibition` として GitHub公開

---

## 📦 ステップ0: 必要ファイルの配置

以下のファイルを `src/` ディレクトリにダウンロードして配置してください：

### ダウンロードするファイル:

1. **README.md** - メインのREADMEファイル（既存のものを置き換え）
2. **LICENSE** - MITライセンス（既存のものを置き換え）
3. **.gitignore** - Git管理除外ファイル（新規追加）
4. **requirements.txt** - Python依存関係（新規追加または更新）
5. **git_init.sh** - Git初期化スクリプト（新規追加）

### 配置場所:

```bash
cd /Users/tadanobu/Library/CloudStorage/Dropbox/0_琉球大学/03_ろ_論文/2025_Neuronシミュレータ_03/main/src

# ダウンロードしたファイルを配置
# README.md（既存を置き換え）
# LICENSE（既存を置き換え）
# .gitignore（新規作成）
# requirements.txt（新規作成または更新）
# git_init.sh（新規作成）
```

---

## 🚀 ステップ1: Git初期化

### 1.1 ディレクトリ移動

```bash
cd /Users/tadanobu/Library/CloudStorage/Dropbox/0_琉球大学/03_ろ_論文/2025_Neuronシミュレータ_03/main/src
```

### 1.2 スクリプト実行権限付与

```bash
chmod +x git_init.sh
```

### 1.3 Git初期化実行

```bash
./git_init.sh
```

**期待される出力**:
```
==========================================
Git Repository Initialization
==========================================

📁 Current directory: /Users/tadanobu/.../src
🔧 Initializing Git repository...
   ✅ Git repository initialized
👤 Checking Git configuration...
   ✅ Git user: Tadanobu Chuyo Kamijo <tadanobu@cs.u-ryukyu.ac.jp>
📦 Adding files to Git...
   ✅ Files added
   📊 Number of files to commit: XX
💾 Creating initial commit...
   ✅ Initial commit created
🌿 Setting default branch to 'main'...
   ✅ Branch set to 'main'
==========================================
✅ Git initialization complete!
==========================================
```

---

## 🌐 ステップ2: GitHubリポジトリ作成

### 2.1 GitHubにアクセス

1. https://github.com にログイン
2. 右上の **「+」** → **「New repository」** をクリック

### 2.2 リポジトリ設定

以下の情報を入力：

- **Repository name**: `dentate-gyrus-differential-inhibition`
- **Description**: `Computational analysis of differential lateral inhibition in dentate gyrus pattern separation`
- **Public/Private**: **Public** を選択（論文投稿用）
- ⚠️ **重要**: 以下を**すべてチェックしない**:
  - ❌ Add a README file
  - ❌ Add .gitignore
  - ❌ Choose a license

### 2.3 リポジトリ作成

「**Create repository**」をクリック

---

## 📤 ステップ3: GitHubへPush

GitHubのページに表示される指示に従うか、以下を実行：

### 3.1 リモートリポジトリ追加

```bash
# あなたのGitHubユーザー名に置き換えてください
git remote add origin https://github.com/YOUR_USERNAME/dentate-gyrus-differential-inhibition.git
```

**例**（ユーザー名が`kamijo-t`の場合）:
```bash
git remote add origin https://github.com/kamijo-t/dentate-gyrus-differential-inhibition.git
```

### 3.2 ブランチ確認

```bash
git branch -M main
```

### 3.3 Push実行

```bash
git push -u origin main
```

---

## 🔐 認証（Personal Access Tokenが必要な場合）

### Token作成手順:

1. GitHub → **Settings** → **Developer settings**
2. **Personal access tokens** → **Tokens (classic)**
3. **Generate new token (classic)**
4. 設定:
   - **Note**: `dentate-gyrus-repo`
   - **Expiration**: `90 days`
   - **Scopes**: ✅ **repo** にチェック
5. **Generate token**
6. トークンをコピー（⚠️ 一度しか表示されません）

### 認証情報:

```
Username: あなたのGitHubユーザー名
Password: 生成したトークン（パスワードではない）
```

---

## ✅ ステップ4: 確認

### 4.1 ローカルで確認

```bash
# リモートリポジトリ確認
git remote -v

# ログ確認
git log --oneline

# 状態確認
git status
```

### 4.2 GitHub上で確認

1. https://github.com/YOUR_USERNAME/dentate-gyrus-differential-inhibition
2. 以下を確認:
   - ✅ すべてのファイルが表示される
   - ✅ README.mdが正しく表示される
   - ✅ 図（images in README）が表示される
   - ✅ LICENSEが表示される

---

## 📊 リポジトリ内容確認

### ファイル数（予想）:

```
Python scripts: 15個
JSON results: 7個
PNG figures: 12個
TIFF figures: 7個
Documents: 1個 (README.md)
Total: 約42個のファイル
```

### ディレクトリ構造:

```
dentate-gyrus-differential-inhibition/
├── experiments/          # 6 Python files
├── analysis/            # 3 Python files
├── visualization/       # 3 Python files
├── models/             # 1 Python file
├── utils/              # 2 Python files
├── figures/
│   ├── main/           # 14 image files
│   └── supplementary/  # 5 image files
├── results/
│   ├── phase1/         # 1 JSON
│   ├── phase2/         # 4 JSON
│   └── temporal_structure/  # 2 JSON
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
└── git_init.sh
```

---

## 🔧 トラブルシューティング

### エラー: Permission denied

```bash
chmod +x git_init.sh
```

### エラー: Git user not configured

```bash
git config --global user.name "Tadanobu Chuyo Kamijo"
git config --global user.email "tadanobu@cs.u-ryukyu.ac.jp"
```

### エラー: Push failed

```bash
# 詳細確認
git push -u origin main -v

# 認証情報を再度入力
# Username: GitHubユーザー名
# Password: Personal Access Token
```

### エラー: Large files

もしファイルサイズが大きすぎる場合:

```bash
# Git LFSをインストール
brew install git-lfs  # macOS
git lfs install

# 大きなファイルをトラック
git lfs track "*.tiff"
git add .gitattributes
git commit -m "Add Git LFS for TIFF files"
git push -u origin main
```

---

## 📝 次のステップ

### リポジトリ公開後:

1. ✅ **README確認**: 図が正しく表示されるか
2. ✅ **Citation準備**: DOI取得（Zenodoなど）
3. ✅ **論文投稿**: Manuscript準備
4. ✅ **Code Ocean**: 再現性プラットフォーム検討

### 論文投稿時:

```bibtex
@misc{kamijo2025dentate,
  author = {Tadanobu Chuyo Kamijo},
  title = {Computational Analysis of Differential Lateral Inhibition},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/YOUR_USERNAME/dentate-gyrus-differential-inhibition}
}
```

---

## 🎊 完了チェックリスト

### 準備段階
- [ ] 5つのファイルをダウンロード
- [ ] `src/`ディレクトリに配置
- [ ] README.md確認（名前・メール正しいか）
- [ ] LICENSE確認（名前正しいか）

### Git初期化
- [ ] `git_init.sh`実行権限付与
- [ ] `./git_init.sh`実行成功
- [ ] エラーなく完了

### GitHub作成
- [ ] GitHubでNew repository作成
- [ ] Repository name入力
- [ ] Publicに設定
- [ ] チェックボックスすべて外す
- [ ] Create repository

### Push
- [ ] `git remote add origin`実行
- [ ] `git push -u origin main`実行
- [ ] 認証成功
- [ ] GitHub上で確認

### 最終確認
- [ ] GitHub上でREADME表示確認
- [ ] 全ファイル表示確認
- [ ] 図の表示確認
- [ ] ライセンス表示確認

---

## 📧 サポート

問題が発生した場合:

1. エラーメッセージをコピー
2. `git status`の出力を確認
3. 上記のトラブルシューティング参照

---

**作成日**: 2025-11-06  
**対象**: `src/` ディレクトリのGitHub公開  
**所要時間**: 約10分  
**信頼度**: ⭐⭐⭐⭐⭐

---

**これですべての準備が整いました！**  
自信を持ってGitHubに公開してください！🚀✨
