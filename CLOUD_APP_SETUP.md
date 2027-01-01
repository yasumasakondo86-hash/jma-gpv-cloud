# 📱 JMA GPV クラウド解析 Android スマホアプリ (PWA) セットアップ手順書

このガイドに沿って初回設定（約10〜15分・完全無料）を行うと、**このWindows PCの電源が切れていても、24時間いつでも Android スマホから `MSM_*.py` (58本) / `GSM_*.py` (17本) をクラウド実行し、生成された MP4動画 ＋ 全フレーム個別PNG画像 を Google ドライブに自動保存**できるようになります。

---

## Step 1：Google ドライブ保存用のトークンを取得する（PCで初回1回のみ）

クラウド（GitHub Actions）からご自身の Google ドライブへファイルを保存できるようにするため、Google 公式の OAuth 2.0 認証トークンを発行します（クレジットカード登録不要・完全無料）。

1. [Google Cloud Console](https://console.cloud.google.com/) にアクセスし、Google アカウントでログインします。
2. 画面左上のプロジェクト選択から **「新しいプロジェクト」** を作成します（名前例：`jma-gpv-drive`）。
3. 左メニュー **「APIとサービス」 → 「ライブラリ」** を開き、**`Google Drive API`** を検索して **「有効にする」** を押します。
4. 左メニュー **「APIとサービス」 → 「OAuth 同意画面」**（または Google Auth Platform）を開きます：
   - 対象（User Type）：**外部（External）** を選択して作成
   - アプリ名：`JMA GPV Uploader`、サポートメールと連絡先メールにご自身の Gmail アドレスを入力して保存
   - **「対象（Audience / テストユーザー）」** の **「＋ Add users（ユーザーを追加）」** に **ご自身の Gmail アドレスを追加** します（※重要：テストモードのままご自身専用で安全に使えます）
   - ※さらに **「アプリの公開ステータス」を「本番環境に公開（Publish App）」** にしておくと（個人利用で審査提出は不要）、リフレッシュトークンの7日間有効期限切れがなくなり半永久的にそのまま使えます。
5. 左メニュー **「APIとサービス」 → 「認証情報」**（または クライアント）を開き、**「＋ 認証情報を作成」 → 「OAuth クライアント ID」** をクリックします：
   - アプリケーションの種類：**「デスクトップ アプリ」**
   - 名前：`JMA GPV Cloud Runner`
   - 作成後に表示される画面で **「JSON をダウンロード」** を押し、ダウンロードされた `client_secret_xxx.json` の場所を確認します。
6. この PC の PowerShell（またはコマンドプロンプト）を開き、以下の2行をコピー＆ペーストして実行します：

```powershell
cd "C:\Users\yasum\OneDrive\Documents\JMA_Numerical_Prediction_GPV_Data\01_python"
python cloud/setup_gdrive_token.py "C:\Users\yasum\Downloads\client_secret_xxx.json"
```

7. ブラウザが自動で開くので、ご自身の Google アカウントを選択（「Googleで確認されていません」と出た場合は「詳細」→「JMA GPV Uploader（安全ではないページ）に移動」→「続行」）して許可します。
8. ターミナルに **`🎉 Google ドライブ接続テスト成功！`** と表示され、マイドライブ内に **`JMA_GPV_Output`** フォルダが自動作成されます。画面に表示された以下の **3つの値** をメモ（または開いたままに）しておきます：
   - `GDRIVE_CLIENT_ID`
   - `GDRIVE_CLIENT_SECRET`
   - `GDRIVE_REFRESH_TOKEN`

---

## Step 2：GitHub リポジトリの作成とコードのアップロード（PCで初回1回のみ）

1. [GitHub](https://github.com/) にログインし、右上の **「＋」 → 「New repository」** を開きます。
   - **Repository name**：`jma-gpv-cloud`（任意の名前でOK）
   - **Public / Private**：**Public** を選択
     - ※ **Public にするメリット**：GitHub Actions の実行時間が **完全無制限（0円）** になり、高速な4コアサーバーと無料の **GitHub Pages（スマホPWA配信）** がそのまま利用できます。
     - ※ [`.gitignore`](file:///c:/Users/yasum/OneDrive/Documents/JMA_Numerical_Prediction_GPV_Data/01_python/.gitignore) により、認証情報を含む `JRA3Q_*.py` や `client_secret*.json`、ローカル画像・動画は自動的に除外されるため安全です。
   - 「Add a README file」等はチェックせず **「Create repository」** を押します。
2. PowerShell で `01_python` フォルダに移動し、以下のコマンドを順番に実行してアップロードします（`<あなたのGitHubユーザー名>` と `<リポジトリ名>` はご自身のものに置き換えてください）：

```powershell
cd "C:\Users\yasum\OneDrive\Documents\JMA_Numerical_Prediction_GPV_Data\01_python"
git init
git branch -M main
git add .
git status   # MSM_*.py, GSM_*.py, cloud/, docs/ 等のみが含まれ、JRA3Q_*.py が含まれていないことを確認
git commit -m "Initial commit: JMA GPV Cloud Runner & Android PWA"
git remote add origin https://github.com/<あなたのGitHubユーザー名>/<リポジトリ名>.git
git push -u origin main
```

---

## Step 3：GitHub Secrets と GitHub Pages を有効化する（ブラウザで2分）

### 3-1. Googleドライブ保存用シークレットの登録
1. GitHub リポジトリ画面の上部メニュー **「Settings」** → 左メニュー **「Secrets and variables」 → 「Actions」** を開きます。
2. **「New repository secret」** ボタンを押し、Step 1 で表示された3つを1つずつ登録します：
   - Name: `GDRIVE_CLIENT_ID` / Secret: （Step 1 の値）
   - Name: `GDRIVE_CLIENT_SECRET` / Secret: （Step 1 の値）
   - Name: `GDRIVE_REFRESH_TOKEN` / Secret: （Step 1 の値）
   - ※ 保存先ルートフォルダ名を `JMA_GPV_Output` 以外に変えたい場合は、「Variables」タブに `GDRIVE_ROOT_FOLDER_NAME` を追加するだけで変更できます。

### 3-2. GitHub Pages（スマホPWA配信）の有効化
1. 同じくリポジトリの **「Settings」 → 左メニュー「Pages」** を開きます。
2. **Build and deployment** の Source を **`Deploy from a branch`** にします。
3. Branch を **`main`**、その右のフォルダを **`/docs`** に変更して **「Save」** を押します。
4. 約1分待つと、`https://<あなたのGitHubユーザー名>.github.io/<リポジトリ名>/` にスマホアプリが公開されます！

---

## Step 4：スマホ操作用の GitHub トークンを発行し、Android にインストールする

### 4-1. Fine-grained Personal Access Token の発行（対象リポジトリ限定で安全）
1. GitHub 右上のアイコン → **「Settings」**（アカウント設定）→ 左メニュー最下部 **「Developer settings」** → **「Personal access tokens」 → 「Fine-grained tokens」** を開きます。
2. **「Generate new token」** をクリックします：
   - **Token name**：`Android GPV PWA`
   - **Expiration**：`1 year`（または任意）
   - **Repository access**：**`Only select repositories`** を選び、先ほど作成した `jma-gpv-cloud` のみを選択
   - **Permissions** → **Repository permissions** を開き、以下の2つを設定：
     - **`Actions`** ： **`Read and write`**（クラウド実行の開始・停止・状態確認用）
     - **`Contents`** ： **`Read-only`**（進捗・Googleドライブ直リンク取得用）
3. **「Generate token」** を押し、表示された `github_pat_...` で始まる文字列をコピーします。

### 4-2. Android スマホ（Chrome）へのアプリインストール
1. Android スマホの **Chrome** で `https://<あなたのGitHubユーザー名>.github.io/<リポジトリ名>/` を開きます。
2. 画面下部の **「⚙️ 設定」** タブをタップします（ユーザー名とリポジトリ名はURLから自動入力されます）。
3. 先ほどコピーした **`github_pat_...`** を貼り付けて **「🔌 接続テスト ＆ 保存」** をタップし、**`✅ 接続成功！`** と出れば連携完了です。
4. 設定タブ内の **「📲 ホーム画面にインストール」** ボタン（または Chrome 右上の `⋮` メニュー → **「ホーム画面に追加」→「インストール」**）をタップすると、Android のホーム画面に専用アプリアイコンが追加されます！

---

## 💡 今後の使い方・PCでコードを更新した時の反映方法

### スマホからの普段の使い方（PC電源オフでOK）
1. Android ホーム画面の **「GPV解析」** アイコンをタップして起動
2. クイックセット（冬型JPCZセット等）または任意のスクリプト（単一・複数可）と初期時刻を選択
3. **「🚀 クラウド実行開始」** をタップ（あとはスマホ画面を閉じてOK！）
4. 完了後、アプリの **「⏳ 進捗・履歴」** タブにある **「📁 Googleドライブ保存フォルダを開く」**（または直接 Android の Google ドライブ アプリの `JMA_GPV_Output` フォルダ）を開くと、**MP4動画** と **`frames/` 内の全フレーム個別PNG画像** がすべて保存されています。

### PC上で新しい `MSM_*.py` / `GSM_*.py` を追加・修正した時
`01_python` フォルダ内で以下の更新スクリプトを実行するだけで、カタログ再生成からクラウドへの反映まで一括で行われます：

```powershell
powershell -ExecutionPolicy Bypass -File cloud/sync_to_github.ps1
```
