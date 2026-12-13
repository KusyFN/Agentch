# 声の参照の運用者向けパイロット（Issue #66、ローカル CLI、既定で無効）

[English](voice-reference-pilot.md)

`agentch voice-reference-pilot` は、アーカイブを持つホストで運用者が声の参照の各手順を手動で実行するためのコマンドです。既存のライブラリの確認処理をつなぐだけで、独自の判定規則は追加しません。

| 手順 | 呼び出すライブラリ |
| --- | --- |
| `init` | [停止記録ウィットネス](voice-reference-revocation-witness.ja.md)を作成し、次に[暗号化保存先](voice-reference-store.ja.md)を作成します。 |
| `authorize-retention` | 名前を指定して確認した[インテント](voice-reference-intents.ja.md) 1 件を確かめた後、`ReferenceStore.register_consent` で同意 B を登録します。 |
| `enroll` | 範囲を限ったローカルの抽出器で [`enroll_reference`](voice-reference-enrollment.ja.md) を実行します。 |
| `candidate` | [アーカイブ側を確認する保存先ソース](voice-reference-snapshot.ja.md)を使い、[`propose_speaker_candidate`](voice-speaker-candidate.ja.md) を実行します。 |
| `chunk-hint-candidate` | チャンク内の話者ヒントが付いた区間を読み取り、同じ参照で照合します（手順6b）。 |
| `revoke-consent` | `RevocationWitness.publish_consent_revocation` で停止を公開し、`replay_stops` で保存先に適用します。 |
| `replay` | `replay_stops` を実行します。 |

このコマンドで行わないこと:

- HTTP のルート、ワーカーの処理、定期実行、バックグラウンドでの割り当ては追加しません。運用者がコマンドを入力したときだけ動きます。
- 話者の紐付け、名前付け、ラベルの変更は行いません。`candidate` が出力するのは提案です。管理者が確認し、正しければ既存の紐付け操作で確定します。
- ネットワークには何も送りません。音声、ベクトル、鍵はホストの外に出ません。
- 本番の既定値は変えません。パイロット設定に `"enabled": true` があり、かつ `AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED=1` でない限り、`revoke-consent`、`replay`、`new-id` 以外の手順はファイルに触れる前に拒否します。

## 始める前に

- 任意の追加依存を導入します: `pip install 'agentch[voice-references,diarization]'`。埋め込みモデルの実行には `diarization` が導入する sherpa-onnx を使います。Agentch はモデルをダウンロードしません。Python 環境がない場合は、代わりに任意の Docker ターゲットをビルドします（[パイロットのイメージ](voice-reference-pilot-image.ja.md)）。
- 埋め込みモデルの `.onnx` ファイルを、自分だけが書き込めるディレクトリに 1 つ置き、SHA-256 を記録します（`shasum -a 256 model.onnx`）。
- アーカイブが存在し、現在のスキーマで動いている必要があります。パイロットはアーカイブを作成も移行もしません。
- インテントは、これまでどおり既存の管理者 API で許可します（`docs/voice-reference-intents.ja.md`）。パイロットはインテントの許可も取り消しも行いません。
- 実在の人を対象にした確認が終わるまでは合成データだけを使います。実際の録音や実名では試さないでください。

## 1. 3 つの別々のディレクトリを決める

| ディレクトリ | 保存するもの | バックアップの規則 |
| --- | --- | --- |
| 保存先ディレクトリ | `voice-reference-store.sqlite3` を保存します。 | アーカイブと一緒にバックアップしてかまいません。 |
| ウィットネスのディレクトリ | `voice-reference-revocation-witness.sqlite3` を保存します。 | 別の復元単位として扱います。バックアップから復元せず、新しい版の上に古い版を戻しません。 |
| 鍵のディレクトリ | 32 バイトの鍵ファイルを保存します。 | 保存先と同じバックアップに含めません。 |

すべてのパスは絶対パスで、シンボリックリンクを含めないでください。macOS では `/tmp/...` ではなく `/private/tmp/...` と書きます。3 つのディレクトリとアーカイブのデータディレクトリ（`AGENTCH_DATA_DIR`）は互いに分け、どれも他のディレクトリの中に置かないでください。各ディレクトリの親は事前に作成しておきます。最後の階層は `init` がモード `0700` で作成します。

## 2. パイロット設定を書く

```sh
agentch voice-reference-pilot new-id store     # {"id": "vrs_..."}
```

```json
{
  "format": "agentch.voice-reference-pilot.v1",
  "enabled": true,
  "archive_data_dir": "/srv/agentch/data",
  "store_id": "vrs_<new-id が出力した 16 進 32 桁>",
  "store_dir": "/srv/agentch-voice/store",
  "witness_dir": "/srv/agentch-witness/witness",
  "key_file": "/srv/agentch-keys/voice/pilot.key",
  "key_id": "pilot-key-1",
  "embedding_model": {"path": "/srv/agentch-models/speaker.onnx", "sha256": "<16 進 64 桁>"}
}
```

`chmod 600` で保存し、自分が所有者であることを確認します。他人が書き込める設定、シンボリックリンク、未知のキー、実行中の `AGENTCH_DATA_DIR` と異なる `archive_data_dir` は拒否されます。最後の規則により、1 つの設定を別のアーカイブに使うことはできません。`embedding_model.namespace` は省略できます。

## 3. パイロットを有効にして初期化する

```sh
export AGENTCH_DATA_DIR=/srv/agentch/data
export AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED=1
agentch voice-reference-pilot init --config pilot.json --create-key
```

`init` は、先にウィットネスを作成し、次に保存先を作成します。`--create-key` は、ランダムな 32 バイトをモード `0600` と `O_EXCL` で書き込みます。既存のファイルがあれば拒否し、鍵は出力しません。手元の鍵を使う場合は、`key_file` に置き（正確に 32 バイトの生データ、モード `0600`）、`--create-key` を付けずに実行します。`init` は既存の保存先やウィットネスを再利用しません。

## 4. 1 件のインテントについて保持を認める

誰が、いつ、どのように同意したかを Agentch の外に記録してから、次を実行します。

```sh
agentch voice-reference-pilot new-id consent
agentch voice-reference-pilot authorize-retention --config pilot.json \
  --consent-id vrc_... --person-id per_... \
  --intent vri_... --confirm-intent vri_... \
  --expires-at 2027-06-30T23:59:59+09:00 \
  --purpose retain_reference --purpose suggest_for_human_review \
  --subject-consented
```

次の条件をすべて満たさない場合、パイロットは拒否します。`--confirm-intent` が `--intent` と完全に一致すること、インテントが現在利用可能であること、インテントの人物が `--person-id` であることです。`--subject-consented` がなければ `explicit_consent_missing` を返し、何も書き込みません。続いて保存先が、ウィットネスが一度でも停止した同意、期限切れの日時、ほかの目的を拒否します。同じ値で再試行すると `changed: false` を返します。

## 5. 登録する

```sh
agentch voice-reference-pilot new-id reference
agentch voice-reference-pilot enroll --config pilot.json \
  --intent vri_... --confirm-intent vri_... --consent-id vrc_... --reference-id vrr_...
```

エラーの後や応答を受け取れなかった後は、同じ `--reference-id` で同じコマンドを再実行します。応答は `already_enrolled` になります。1 件のインテントから作れる参照は最大 1 件です。書き込みを行う各手順は、事前にウィットネスの未適用の停止を適用します。

## 6. 候補を求める（読み取りのみ）

```sh
agentch voice-reference-pilot candidate --config pilot.json \
  --recording-id rec_... --label A --start-cs 120 --end-cs 520
```

区間は 3〜15 秒の長さで、その話者区分の文字起こしセグメント 1 つの中に収まり、ほかのセグメントと重ならず、書き込み時の記録（ブロックの照合値）がある保持中のチャンクから読める必要があります。名前を提案するのは、ほかの 2 つ以上の録音から作った参照があり、各参照の元のインテントがまだ利用可能な場合だけです。`candidate` は何も書き込まず、停止の再適用も行いません。復元の後に `references_unavailable` が返ったら、先に `replay` を実行します。結果には `requires_human_confirmation: true` と `calibrated: false` が含まれます。

## 6b. クラウドの話者ヒントから候補を求める（読み取りのみ）

`gpt-4o-transcribe-diarize` では、録音全体のラベルではなく、チャンク内に限ったヒント（例: `c1-s2`）が付きます。通常の `candidate` では `slot_not_found` が返るため、録音 ID、チャンク番号、話者番号と区間を次のように指定します。

```sh
agentch voice-reference-pilot chunk-hint-candidate --config pilot.json \
  --recording-id rec_... --chunk-index 1 --ordinal 2 --start-cs 1450 --end-cs 1850
```

別のチャンクで同じ番号やラベルが使われても、同じ人とはみなしません。文字起こしの本文も読みません。指定区間は3〜15秒で、書き込み時の照合値がある保持中のチャンクに収まり、ヒント付きの発話1件だけに含まれる必要があります。消去された発話や、ラベルのない発話も含め、他の発話と重なる区間は使えません。

| コード | 意味 |
| --- | --- |
| `chunk_not_found` | 指定した文字起こし済みのチャンクがありません。 |
| `hint_not_found` | 指定した話者番号のヒントがないか、発話と一緒に消去されました。 |
| `span_not_in_hint_segment` | 指定区間の全体を含むヒント付きの発話がありません。 |
| `hint_segment_ambiguous` | 指定区間を含むヒント付きの発話が複数あります。 |
| `span_overlapped` | 別の発話や消去された発話と重なります。 |
| `source_not_canonical` | 保持中の正規ファイルではないか、区間が照合済みの範囲を超えています。 |
| `authorization_changed` | 抽出または照合中に、ヒント、発話、話者名の割り当て、訂正、消去、チャンク、照合値のいずれかが変わりました。 |

候補が出ると、その人の ID と対象の `segment_id`、`requires_human_confirmation: true`、`calibrated: false` が返ります。自動では保存しません。確認できた場合だけ、既存の管理 API でその発話を割り当てます。同じヒントが付いた別の発話には反映しません。同じ発話内の話者混在や、話者が切り替わる時刻の誤りは検出できません。

## 7. 取り消しと再適用

```sh
agentch voice-reference-pilot new-id stop
agentch voice-reference-pilot revoke-consent --config pilot.json \
  --consent-id vrc_... --confirm-consent vrc_... --stop-id vst_...
agentch voice-reference-pilot replay --config pilot.json
```

`revoke-consent` は、まずウィットネスに停止を公開します。次に保存先で、その同意のすべての参照に終了記録（トゥームストーン）を付け、暗号化エンベロープを削除します。同じ `--stop-id` での再試行は安全です。この 2 つの手順はパイロットが無効でも実行できるため、保持の停止がスイッチの状態に左右されることはありません。再起動の後や保存先を復元した後は `replay` を実行します。復元した古い保存先は、再適用が停止を適用し直すまで、すべてのアクセスを拒否します。

同意を取り消しても、アーカイブ側のインテントは終了しません。インテントを終了するには、管理者 API でインテントを取り消します。その後、`candidate` は、その参照を含むすべての組を拒否します。

## 出力と終了コード

各手順は JSON オブジェクトを 1 つ出力します。含まれるのは ID と固定のコードだけで、鍵、ベクトル、パス、名前は含みません。

| 終了コード | 意味 |
| --- | --- |
| 0 | 許可されました（`ok: true`）。 |
| 1 | 判定規則が拒否しました。理由は `code` を見てください。 |
| 2 | 設定、パス、鍵ファイル、入力のいずれかを拒否したか、パイロットが無効です。拒否された手順は何も変更していません。ただし、既知の制約に記載した `revoke-consent` の場合を除きます。 |

## 既知の制約

- 途中の手順が失敗すると、`init` が新しく作った空のディレクトリや鍵ファイルが残ることがあります。削除するか、`--create-key` を付けずに `init` を再実行してください。
- `revoke-consent` が停止を公開した後に保存先を開けなかった場合、停止は公開されたまま残ります。`replay` が成功するまで、保存先へのアクセスはすべて拒否されます。
- インテントの取り消しは、まだウィットネスに伝わりません。保存先は、同意が取り消されるまで参照を保持します。その間は、アーカイブ側の確認が候補の提示だけを止めます。
- 問い合わせの区間は、文字起こしで重なるセグメントがなければ、話者が 1 人で雑音もないものとみなします。雑音や話者数を判定する仕組みはありません。
- 実際のモデル、実際の録音、長期間の運用は検証していません。テストでは代わりの埋め込み処理、合成した音、分離した SQLite ファイルを使っています。
