# Desktop Task Memory

[English](README.md)

**普段のWindows作業から「どんな画面で、何をすると、何ができるか」を覚えるプロジェクトです。**

記録を有効にして、いつもどおりにPCで作業します。操作前後の画面、クリック先、キーやマウスの入力、任意の音声説明を手がかりに、再利用できる技能や手順を整理します。仕事ごとの手順書や、実演の開始・終了の宣言は不要です。

あとで「いつもの売上表を開いて」と頼むと、記憶から候補を探し、今の画面で操作先を確認して進みます。操作ごとに承認でき、目的の画面が出たかも確かめます。対象や結果を確かめられないときは止まります。

現在は実験段階のWindows用アプリです。人や外部AIの実演を記憶として蓄積し、**12GB級GPUで動くローカルモデルだけで同じ作業を完遂できること**を目指しています。実演で確認した結果と、ローカルモデルが自力で出した結果は分けて評価します。

## 試す

Windows 10 バージョン2004以降またはWindows 11、Tkを利用できるPython 3.11以降が必要です。リポジトリのフォルダーでPowerShellを開き、以下を実行します。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e ".[dev]"
& $py run.py --replay-check
& $py run.py --demo --no-model-start --data .\data-demo
```

最初の検証は合成画面上の3操作です。デモは専用の記憶フォルダーを使い、モデルをダウンロードせずに試せます。

実際に記録するときは `& $py run.py` または `Start-Desktop-Task-Memory.cmd` から起動します。初回は画面・入力の記録とマイクがオフです。「記録を開始」で画面と入力を記録し、音声も残すときは「音声も記録する」を押します。「記録を終了して保存」で保存します。依頼実行中はF12か停止パネルで止められます。

保存した操作は、すぐに探せます。全履歴を手順と768次元の索引にまとめる整理は、別の長い工程です。「全履歴から手順を整理」を押すか、アプリを閉じて `& $py run.py --nightly-now` を実行します（PCを離れる前など）。Ctrl+C で止められ、次回は終わった所から続けます。パスワードや番号・コードらしい文字は索引に入れません。ほかに文字の無い手順は、検索では出ませんが、時間帯とIDからたどれます。

## 技術とデータ

- 画面と操作結果の根拠はSQLiteに記録し、ノードと有向エッジでたどります。EmbeddingGemma 2のローカルCPU索引で、画像や説明を768次元で意味検索します。
- AIはMCPで手順、関連ノード、操作前後の根拠、記録の時系列を参照できます。外部からの報告は専用DBに保存します。[構成・モデル・MCPの設定](docs/architecture.md)
- `data/` または `--data` で指定した場所に記録を保存します。画面やキー入力、音声に機密情報が入ることがあります。パスワード入力前などには記録を止めてください。MCP接続先にも、参照を許可する記憶だけを指定してください。

## ライセンス

Desktop Task Memory は `AGPL-3.0-only` です。[LICENSE](LICENSE) と [NOTICE.md](NOTICE.md) を見てください。書面での合意があれば、別の条件も可能です（[COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)）。コントリビューションには [CLA](CLA.md) が要ります。名前は [TRADEMARKS.md](TRADEMARKS.md) の対象です。モデルとランタイムは、それぞれの配布条件に従います。

Desktop Task Memory は R10 Astra の名前で開発していて、いっしょに働く4つのリポジトリの1つです。[OpenCEO](https://github.com/openceo2025/openceo)（自分の PC で動く AI 社員の会社）、[Mind Atlas](https://github.com/openceo2025/mind-atlas)（共有する木の形のノートと、コーディングエージェントを動かすブリッジ）、[QOLONY](https://github.com/openceo2025/qolony)（チーム・タスク・進捗）、そして Desktop Task Memory です。OpenCEO の社員は、ここで覚えた知識を MCP サーバー経由で読めます。社員の代わりに画面を操作させることは、まだつながっていません。
