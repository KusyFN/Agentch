# Mac 上で 1 回だけ行う本人の声のローカルパイロット（Issue #66、限定的な較正の試行）

[English](voice-owner-pilot.md)

[`scripts/voice_owner_pilot.py`](../scripts/voice_owner_pilot.py) は、本人（オーナー）の声を録音した 3 つの WAV ファイルを、本人の Mac 上で 1 回だけ比較し、3 つの類似度を表示します。何も保持しません。音声、特徴ベクトル、スコア、文字起こし、名前、パス、ハッシュ値を書き出さず、ファイルの作成、コピー、名前の変更、削除も行いません。ファイルの読み取りには[ファイル検査](voice-pilot-file-check.ja.md)を、特徴の抽出には既存の ERes2Net による抽出処理（[区間の埋め込み](voice-span-embedding.md)）をそのまま使います。サービス、設定、登録処理は追加せず、`agentch voice-reference-pilot` のコマンドも変更しません。

テストでは、生成したファイルとテスト用の代替の埋め込みバックエンドだけを使っています。実際の録音や実際のモデルでは、まだ実行していません。実際の録音で実行するには、先に本人の明示的な承認が必要です。

## 結果の意味

- 出力は、ERes2Net の特徴どうしのコサイン類似度 3 つで、小数第 2 位に丸めます。`reference_pair`（参照 1 と参照 2）、`query_vs_reference_1`（照会と参照 1）、`query_vs_reference_2`（照会と参照 2）です。
- 値は状態を記述するためだけのものです。しきい値は較正しておらず、判定もしません（`decision: none`）。他人を本人と誤って受け入れる率（他人受入率）も測りません（`false_accept_rate: not_measured`）。値が高くても、話者が本人であることは示せません。1 人の 3 つの録音からは、他人が同じくらい高い値になる頻度も分かりません。
- このコマンドは人物の特定も登録も行いません。

## 実行前の準備（本人が行う）

1. 自分だけがアクセスできる専用のフォルダーを、Mac のローカルディスク上に作ります。iCloud Drive、デスクトップ、書類（Documents）、同期クライアントのフォルダーは避けます。例：`mkdir -m 700 ~/agentch-owner-pilot`
   Time Machine などのバックアップは、このフォルダーもコピーすることがあります。バックアップの対象から外すか、次のバックアップが始まる前にファイルを削除してください。
2. 自分の声だけ（ほかの話者や音楽を含まない）を別々に 3 回録音し、標準形式の WAV としてフォルダーに保存します。形式は 16 kHz、モノラル、16 ビット PCM、長さ 3〜120 秒で、メタデータのチャンクを含まないものです（[ファイル検査](voice-pilot-file-check.ja.md)を参照）。1 つ目と 2 つ目が参照用、3 つ目が話者を伏せた照会用（ホールドアウト）です。比較するのは各ファイルの先頭 15 秒だけです。
3. 確認済みの ERes2Net モデルファイル（`3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`、SHA-256 は `f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498`、[diarization-model-smoke.md](diarization-model-smoke.md) を参照）を Mac 上に用意し、`agentch[diarization]` をインストールしておきます。このコマンドは何もダウンロードしません。
4. 3 つのファイルの識別情報を表示します。この手順は `lstat` を呼ぶだけで、ファイルを開きません。

   ```sh
   python -m scripts.voice_owner_pilot bind \
     --reference /Users/me/agentch-owner-pilot/a.wav --reference /Users/me/agentch-owner-pilot/b.wav \
     --query /Users/me/agentch-owner-pilot/c.wav
   ```

5. 同意ファイル `consent.json` を同じフォルダーにモード `0600` で作成します。`files` には手順 4 で表示された内容を使い、有効期間は UTC で 15 分以内にします。

   ```json
   {
     "format": "agentch.voice-owner-pilot-consent.v1",
     "purpose": "owner_solo_pairwise_similarity_once",
     "subject": "owner_self",
     "retention": "none",
     "attests_solo_separate_capture": true,
     "issued_at": "2026-12-13T10:00:00Z",
     "expires_at": "2026-12-13T10:10:00Z",
     "model_sha256": "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498",
     "files": {"reference_1": {"device": 0, "inode": 0, "size": 0, "mtime_ns": 0},
               "reference_2": {"device": 0, "inode": 0, "size": 0, "mtime_ns": 0},
               "query": {"device": 0, "inode": 0, "size": 0, "mtime_ns": 0}}
   }
   ```

   `attests_solo_separate_capture: true` によって、本人は 3 つのファイルが自分の声だけを別々に録音したものであると申告します。コマンドはこの申告を検証できません。

## 実行

```sh
python -m scripts.voice_owner_pilot run --consent /Users/me/agentch-owner-pilot/consent.json \
  --reference /Users/me/agentch-owner-pilot/a.wav --reference /Users/me/agentch-owner-pilot/b.wav \
  --query /Users/me/agentch-owner-pilot/c.wav \
  --model /Users/me/models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx \
  --model-sha256 f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498
```

パスは絶対パスで、シンボリックリンクを含めることはできません。次の順に処理し、最初に失敗した時点で実行を終えます。

1. **モデルの固定。** 固定したダイジェスト以外を指定した場合は、何も開かずに拒否します（`model_not_pinned`）。
2. **同意の確認（音声を読む前）。** 同意ファイルが存在し（`consent_missing`）、本人が所有する通常のファイルで、グループやほかのユーザーが書き込めないこと（`consent_not_private`）を確認します。上記のフィールドをちょうど持つこと（`consent_invalid`）、固定値とモデルのダイジェストが一致すること（`consent_out_of_scope`）も確認します。有効期間は 15 分以内（`consent_window_invalid`）で、現在時刻を含む必要があります（`consent_not_yet_valid`、`consent_expired`）。同意ファイルは排他ロックを掛けて開いたままにするため、同じ同意で同時に実行すると拒否します（`consent_in_use`）。
3. **フォルダーと識別情報の照合（メタデータのみ）。** 3 つの WAV は同意ファイルと同じフォルダーに置く必要があります（`folder_mismatch`）。フォルダーは本人の所有でモード `0700` とし（`folder_not_private`）、既知の同期対象の場所に置くことはできません（`folder_synced`）。各 WAV の `lstat` の値が、同意ファイルに記載した識別情報と一致する必要があります（`binding_mismatch`）。
4. **モデルの読み込み。** モデルのハッシュ値を計算してダイジェストと比較し、指定のパスから CPU で読み込みます。失敗した場合は `model_refused` を返します。
5. **検査済みの読み取り。** 同意を再確認した後、ファイル検査の `snapshot_roles` が各 WAV を 1 回だけ読み、すべての検査（形式、長さ、メタデータがないこと、読み取り中に変更がないこと、役割をまたぐファイルや内容の重複がないこと）を行います。ファイル検査のコードは、`duplicate_content` や `trailing_bytes` のようにそのまま返します。読み取りの後にも、各パスが記載した識別情報と一致することを確認します。
6. **メモリ上での特徴の抽出。** 3 回の埋め込みのそれぞれの前に、同意を再確認します。特徴はメモリ上の読み取り済みのバイト列から求め、パスを開き直すことはありません。無音の音声は拒否します（`embedding_refused`）。
7. **出力。** 最後にもう一度同意を確認し、まだ有効な場合だけ結果を表示します。

撤回済み（`consent_revoked`）は、読み取った後に同意ファイルが削除、置き換え、編集されたことを表します。実行中に撤回するには、同意ファイルを削除するか編集します。実行は次の確認で止まり、類似度は表示しません。実行中に期限が切れた場合も同様に止まります（`consent_expired`）。

## 出力

終了コード 0 の場合は、JSON オブジェクトを 1 つ表示します。例は次のとおりです。

```json
{"calibration": "not_calibrated", "code": "similarity_reported", "decision": "none",
 "durations_ms": {"consent_and_bindings": 2, "embedding": 410, "file_check": 3, "model_load": 820},
 "false_accept_rate": "not_measured",
 "files": {"query": {"duration_ms": 9000, "embedded_ms": 9000},
           "reference_1": {"duration_ms": 12000, "embedded_ms": 12000},
           "reference_2": {"duration_ms": 20000, "embedded_ms": 15000}},
 "format": "agentch.voice-owner-pilot.v1", "measure": "cosine_similarity_eres2net_leading_span", "ok": true,
 "retained": "nothing_written",
 "similarity": {"query_vs_reference_1": 0.71, "query_vs_reference_2": 0.68, "reference_pair": 0.74},
 "speaker_identity": "not_verified"}
```

上の数値は説明用の仮の値で、測定値ではありません。終了コード 2 の場合は `{"ok": false, "code": ..., "stage": ..., "role": ...}` を表示し、標準エラー出力に短いメッセージを 1 行出します。どちらの出力にも、パス、ファイル名、ハッシュ値、特徴の値は含みません。予期しないファイルシステムのエラーは、メッセージにパスが含まれるため、メッセージを出さずに `io_error` として報告します。

## 実行後（本人が行う）

コマンドは何も削除しません。3 つの WAV と同意ファイルは、フォルダーごと削除するなどして本人が削除してください。表示された値を書き留めた場合、それは本人のメモです。Agentch は保持しません。

## 制約

- Python は終了前に音声とベクトルへの参照を破棄しますが、メモリを安全に消去するわけではありません。OS のスワップやクラッシュレポートにデータが残る可能性があります。
- 「1 回だけ」の実行は、15 分の有効期間、ファイルの識別情報の照合、同時実行を防ぐロックで担保します。使用済みの同意を記録するにはファイルが必要になるため、有効期間内の 2 回目の実行は拒否しません。実行後は同意ファイルを削除してください。
- 同期対象の場所の確認は、既知のフォルダー名と名前の一覧によるものです。すべての同期ツールやバックアップツールを検出できるわけではありません。
- 区間の品質（話者が 1 人で、重なりや雑音がないこと）は本人の申告です。コマンドは確認しません。
- 読み取ったファイルのアクセス時刻は、ファイルシステムが更新することがあります。

## テスト

```sh
python -m pytest tests/test_voice_owner_pilot.py
```

テストでは、生成した WAV と、`backend_factory` で渡す代替バックエンドを使い、モデルファイルは使いません。IPv4 と IPv6 のソケットと名前解決はすべて拒否します。対象は次のとおりです。通過する実行とその出力、長いファイル、ファイルを開かない `bind`、同意ファイルがない場合・不正な場合・期限切れの場合・有効期間前の場合・範囲外の場合、ほかのユーザーが書き込める同意ファイル、同時実行、固定していないモデル、フォルダー外のファイル、ほかのユーザーがアクセスできるフォルダー、同期対象のフォルダー、実行前や実行中に変更されたファイル、シンボリックリンク、生成した重複内容、壊れたファイル、モデルの読み込み中と埋め込み中の撤回、出力前の期限切れ、モデルの拒否、無音の音声、予期しないファイルシステムのエラーです。

固定したモデルと生成したファイルを使う Mac 上での実機確認は、別途承認を得て後で行う手順です。
