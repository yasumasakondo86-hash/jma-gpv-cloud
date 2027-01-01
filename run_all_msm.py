import os
import sys
import glob
import subprocess

def main():
    print("=== MSM 全スクリプト一括実行ツール ===")
    print("初期時刻（UTC）を指定してください。")
    print("  Enterのみ: 最新のデータを自動取得")
    print("  YYYYMMDDHH: 指定した時刻のデータを取得 (例: 2024040500)")
    try:
        init_time = input(">> ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\n取り消されました。")
        sys.exit(0)

    # 緯度の指定
    print("\n解析対象の緯度（20-50）を指定してください。")
    print("  Enterのみ: 各プログラムのデフォルト値を使用")
    try:
        lat_input = input(">> ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\n取り消されました。")
        sys.exit(0)

    # 経度の指定
    print("\n解析対象の経度（120-150）を指定してください。")
    print("  Enterのみ: 各プログラムのデフォルト値を使用")
    try:
        lon_input = input(">> ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\n取り消されました。")
        sys.exit(0)

    # MSMで始まるPythonコードを検索
    scripts = sorted(glob.glob("MSM_*.py"))
    
    if not scripts:
        print("実行対象の MSM_*.py ファイルが見つかりません。")
        sys.exit(1)

    print(f"\n以下の {len(scripts)} 個のスクリプトを順次実行します:")
    for idx, script in enumerate(scripts, 1):
        print(f"  {idx:2d}. {script}")
    
    print("\n処理を開始します。ステップ画像および動画は削除されずに保持されます。")
    print("-" * 60)

    success_count = 0
    failed_scripts = []

    for idx, script in enumerate(scripts, 1):
        print(f"\n[{idx}/{len(scripts)}] 実行中: {script} ...")
        
        # スクリプトの種類に応じて、渡す標準入力を分岐させる
        if "Point_CrossSection" in script:
            # 1:初期時刻、2:緯度、3:経度、4:続行確認、5:削除確認
            input_data = f"{init_time}\n{lat_input}\n{lon_input}\n\n\n\n\n"
        elif "Meridional_CrossSection" in script:
            # 1:初期時刻、2:経度、3:削除確認
            input_data = f"{init_time}\n{lon_input}\n\n\n\n\n"
        else:
            # 1:初期時刻、2:削除確認
            input_data = f"{init_time}\n\n\n\n\n"

        try:
            # text=True と input を指定することで、子プロセスに自動的に入力を送る
            # stdout/stderr は指定しないため、リアルタイムに進捗がコンソールに直接表示される
            result = subprocess.run(
                [sys.executable, script],
                input=input_data,
                text=True,
                check=True
            )
            print(f"[{idx}/{len(scripts)}] 正常終了: {script}")
            success_count += 1
        except subprocess.CalledProcessError as e:
            print(f"[{idx}/{len(scripts)}] エラー発生: {script} (終了コード: {e.returncode})")
            failed_scripts.append(script)
        except Exception as e:
            print(f"[{idx}/{len(scripts)}] 予期せぬエラー: {script} - {e}")
            failed_scripts.append(script)

    print("\n" + "=" * 60)
    print("実行完了レポート")
    print("-" * 60)
    print(f"総スクリプト数: {len(scripts)}")
    print(f"成功: {success_count}")
    print(f"失敗: {len(failed_scripts)}")
    if failed_scripts:
        print("失敗したスクリプト:")
        for fs in failed_scripts:
            print(f"  - {fs}")
    print("=" * 60)

if __name__ == "__main__":
    main()
