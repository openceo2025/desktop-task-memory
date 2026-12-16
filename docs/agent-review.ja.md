# 保存した手順を使う前の確認

## 夜間整理が終わったら

PowerShell で次を実行します。夜間整理をもう一度走らせる必要はありません。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py tools/nightly_acceptance.py --data .\data
```

- **GPU**：発話分類用モデルの起動指定、llama.cpp が報告した層数、CUDA 上のモデル領域を区別します。今回の起動の証拠がなければ未確認です。これは使用率や高速化の証明ではありません。画面・文の索引を作る別のモデルは、このアプリが起動する場合は CPU 指定です。
- **時間**：音声と画面の照合には、埋め込みや発話分類も含まれます。「うち埋め込み」は埋め込み全体にも含むので、合計しません。以前の版で記録していない項目は後からは測れません。
- **検索**：古い仕事と新しい仕事で、検索順位、操作順、入力欄、最後の画面を別々に検査します。入力欄の裏付けがなければ合格にはしません。記録にない依頼で候補が出ても、確認用の機能が手順を渡さず保留できたかを調べます。

普段の言い方でも試す場合は、出力された `cases.json` の `expected` をキーにして、`reports\paraphrases.json` に例えば `{"手順IDをここに入れる":"在庫数を確認したい"}` と保存します。対象は一部でも構いません。入力値や秘密は書かず、これらのファイルは手元に残します。`report.json` に含まれるのは集計と動作設定です。

```powershell
& $py tools/nightly_acceptance.py --data .\data --paraphrases .\reports\paraphrases.json
```

## Astra などから読み取り専用で参照する

最初に MCP の `r10_prepare_task` に依頼を渡します。保存された見出しと違う言い方のときは、依頼文と現在の画面の両方にある短い対象名も指定できます。例は合成画面です。

```powershell
& $py tools/r10_knowledge.py --data .\data --start-embedding prepare "Check Inventory" --screen-anchor "Inventory"
```

`review_candidate` の場合だけ、過去の記録を同じ版で確かめるための参照先を返します。必要な範囲で `procedure` を `r10_get_procedure` に、`before` と `after` を `r10_get_evidence` に渡します。それ以外の結果は保留です。別の人や日付の手順、移動した入力欄、違う結果が見つかったら中止します。

**候補は操作許可ではありません。** 昔の座標や入力を再生せず、今回の対象と値を照合して、変更や送信の前には人に確認します。完了には現在の画面の結果が必要です。検索検査だけでは実際の操作は検証できません。
