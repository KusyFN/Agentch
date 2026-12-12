# 声の参照に使う許可（Issue #66、管理者専用の許可の記録）

[English](voice-reference-intents.md)

スキーマ18では、管理者が明示的に取り消せる**許可（intent）**を記録できます。許可の対象は、ある1つの区間（segment）のうち厳密に指定した1つの範囲で、これを確認済みの人物1人の声の参照として*将来*使うことを認めます。範囲は人が選び、その話者スロットはすでにその人物に対応付けられている必要があります（[confirmed-people.md](confirmed-people.md)）。許可は認可のメタデータにすぎません。

この機能が**行わない**こと：

- 音声の読み込み、デコード、複製は行いません。声のベクトルの抽出、計算、保存、比較も行いません。範囲を限定した特徴量の抽出（[voice-span-embedding.md](voice-span-embedding.md)）と照合のプレビュー（[voice-match-preview.md](voice-match-preview.md)）は、引き続きどこからも呼び出されません。
- 話者の対応付け、名前付け、名前の変更は行いません。ラベル、区間、タスク、人物も変更しません。
- 読み取りスコープ、MCP、検索、録音の表示には許可を一切出しません。
- ワーカーの処理、スケジューラー、CLIコマンドは追加しません。許可を使う処理はまだありません。Issue #66 は**完了していません**。

## 既定は無効

| 設定 | 既定値 | 効果 |
| --- | --- | --- |
| `AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED` | `false` | 無効の間、事前確認（preflight）と許可の登録（grant）は 404 Not Found（機能が無効）として `voice_reference_intents_disabled` を返し、何も書き込みません。一覧、最新状態での確認を含む読み取り、取り消しは、設定にかかわらず管理者が使えます。このため、機能を無効にしても取り消しができなくなることはありません。 |

Docker Composeでは `.env` に設定し、APIサービスを作り直します。無効の間も管理者は登録済みの許可を確認・取り消しできますが、最新状態の確認では `usable: false` を返します。

どのルートも、他の管理ルートと同じく管理者のBearerトークンが必要です。読み取りトークンと取り込みトークンには 403 Forbidden（スコープ違い）を、トークンがない場合は 401 Unauthorized（未認証）を返します。APIはCookieを使わないため、クロスサイトリクエストフォージェリ（CSRF）の対象になる経路はありません。

## 事前確認で確かめること

要求では、すべての識別子を明示します。具体的には、`person_id` と `expected_person_revision`、`recording_id`、`label` と `speaker_id`、`segment_id` と `expected_segment_revision_version`、元の録音の時間軸での範囲を表す整数のセンチ秒 `start_cs`/`end_cs` です。1センチ秒はちょうど10ミリ秒で、16 kHzでは160サンプルにあたるため、確認はすべて整数で計算します。存在しない人物、録音、区間、スロットは 404 Not Found（`person_not_found`、`recording_not_found`、`segment_not_found`、`speaker_not_found`）を返します。それ以外の問題はブロッカー（blocker）として、常に次の順で報告します。

| ブロッカー | 意味 |
| --- | --- |
| `recording_not_transcribed`、`job_not_finished`、`transcript_erased` | 文字起こしが確定していない、ジョブがまだ結果を書き込む可能性がある、または文字起こしが消去されています。 |
| `person_revision_mismatch` | 管理者が読んだ後に人物が変更されています（名前または属性）。 |
| `speaker_slot_mismatch`、`slot_not_linked_to_person` | スロットの `speaker_id` が異なるか、スロットが現在この人物に対応付けられていません。 |
| `segment_revision_mismatch` | 区間の文字起こしの改訂番号が、管理者が読んだものと異なります。 |
| `segment_speaker_unknown`、`segment_speaker_mismatch` | 区間に話者が割り当てられていないか、別のスロットの区間です。 |
| `segment_overlap`、`erased_segment_extent_unknown` | 別の区間（消去済みの区間を含む）が選んだ区間と重なっているか、消去済み区間の範囲が分かりません。この場合は話者が1人だけだと確認できません。 |
| `span_not_in_segment`、`span_length_out_of_bounds`、`span_not_in_chunk`、`recording_duration_unknown`、`span_not_in_recording` | 範囲は区間、そのチャンク、録音の内側にあり、長さが3〜15秒（300〜1500センチ秒）である必要があります。この長さは特徴量抽出の上下限と同じです。範囲外の要求は切り詰めずに拒否します。 |
| `audio_purged`、`audio_expired`、`original_audio_missing`、`original_audio_conflict`、`chunk_audio_missing` | 音声が保持され、期限切れでないことが必要です。確認はデータベースのメタデータだけで行い、ファイルは開きません。 |
| `segment_has_active_intent` | 有効な許可は1つの区間につき1つまでです。 |

ブロッカーがなければ、事前確認は `preflight_token` を返します。このトークンは、要求、上の表のすべての事実、録音の `transcript_mutations` カウンターをまとめたSHA-256のフィンガープリントです。このカウンターは増えるだけで、録音の対応付け、区間、許可のどれかが変わると変化します。トークンに時刻は含まないため、何も変わらなければ同じ値のままです。事前確認は何も書き込みません。

## 登録、再送、最新状態での確認、取り消し

```sh
BASE=http://127.0.0.1:8000/v1/admin/voice-reference-intents
ADMIN="Authorization: Bearer $AGENTCH_ADMIN_TOKEN"
REQ='{"person_id":"per_...","expected_person_revision":1,"recording_id":"rec_...","label":"A",
      "speaker_id":"spk_...","segment_id":42,"expected_segment_revision_version":0,"start_cs":130,"end_cs":530}'

# 1. 読み取り専用の事前確認：ブロッカーか、トークンを返す。
curl -s -X POST "$BASE/preflight" -H "$ADMIN" -H 'Content-Type: application/json' -d "$REQ"

# 2. 登録。管理者が聞いて、範囲内の話者がこの人物だけであることと、本人の同意を確認したうえで送る。
#    本文は同じ要求に3つの項目を加えたもの。
curl -s -X POST "$BASE" -H "$ADMIN" -H 'Content-Type: application/json' \
  -d '{"person_id":"per_...","expected_person_revision":1,"recording_id":"rec_...","label":"A",
       "speaker_id":"spk_...","segment_id":42,"expected_segment_revision_version":0,"start_cs":130,"end_cs":530,
       "preflight_token":"vrp_...","confirm_single_speaker":true,"confirm_consent":true}'
# -> 201 {"intent_id": "vri_...", "state": "active", "span": {"start_cs":130, ..., "start_sample":20800, ...}}

# 3. 最新状態での確認：保存した許可と、現在の状態に対する check.usable を返す（読み取り専用）。
curl -s "$BASE/vri_..." -H "$ADMIN"

# 4. 取り消し（本文でIDを繰り返す）。終了は取り消せない。
curl -s -X POST "$BASE/vri_.../revoke" -H "$ADMIN" -H 'Content-Type: application/json' \
  -d '{"intent_id":"vri_...","confirm":true}'
```

- **古い事前確認での登録。** 登録では、1つの `BEGIN IMMEDIATE` トランザクションの中で事前確認をやり直します。トークンが異なる場合は 409 Conflict（状態が変わった）として `stale_preflight` を返します。同じミリ秒の間に対応付けを外して同じ人物に付け直した場合も、これで検出します。ブロッカーがある登録には 409 Conflict として `preflight_blocked` と `blockers` を返します。どちらの場合も何も書き込みません。
- **同じ要求の再送。** トークンは許可ごとに一意です。成功した登録を再送すると、同じ許可を `200` と `changed: false` で返します。同じトークンで他の項目が異なる要求には 409 Conflict として `preflight_token_mismatch` を返します。
- **復活の防止。** 取り消した後に登録を再送すると 409 Conflict として `intent_revoked` を返します。自動で終了した後は `intent_invalidated` を、音声の期限を過ぎた後は `intent_expired` を、いずれも 409 Conflict で返します。新しく登録するには新しい事前確認が必要で、新しい `intent_id` が作られます。
- **最新状態での確認。** `check.usable` が true になるのは、有効な許可の要求が今も事前確認を通り、許可に結び付いた事実が変わっていない場合だけです。結び付いた事実とは、人物の改訂番号、対応付け、録音内容のハッシュ、区間、改訂番号、音声ファイル、音声の期限です。許可を後で使う処理は、必ず先にこの確認を行う必要があります。
- **取り消し**は、有効な許可と期限切れの許可に使えます。すでに終了した許可を取り消すと `changed: false` を返します。

## 範囲を限定した失効

データベースのトリガーは、許可が依存する事実が変わったときだけ、その有効な許可を終了させます（`state: "ended"` と `ended_reason`）。他の範囲、スロット、録音の許可はそのまま残ります。

| 出来事 | `ended_reason` | 影響を受ける許可 |
| --- | --- | --- |
| 対応付けの解除、対応付けの訂正、区間の消去に伴うスロットの削除 | `link_removed` | その録音とラベルの許可です。付け直しても復活しません。 |
| 人物の更新（名前または属性） | `person_changed` | その人物のすべての許可です。名前を変えても、新しい名前が指す別の人に許可が引き継がれることはありません。 |
| 区間の文字起こしの訂正または訂正の解除 | `segment_revised` | その区間の許可です。 |
| 区間の話者の割り当て変更 | `segment_speaker_changed` | その区間の許可です。 |
| 許可に結び付いた区間と重なる新しい区間の追加 | `segment_overlap` | その録音のうち、重なる許可です。 |
| 保持期限による削除、または元の音声や範囲を含むチャンクのファイルの削除 | `audio_deleted` | その録音またはそのファイルの許可です。 |
| 音声の期限の変更（例えば録音時刻の訂正） | `audio_retention_changed` | その録音の許可です。 |
| 音声の期限の経過 | （`state: "expired"` として計算し、何も書き込まない） | その録音の許可です。 |

人物の削除、区間の消去、文字起こし全体の消去では、許可を**削除**します。関係するIDはすべてランダム（`per_`、`rec_`、`spk_`、`vri_`）か、再利用されません（`segments.id` は AUTOINCREMENT で、消去の記録も残ります）。このため、同じ識別子を作り直すことはできません。同じ名前で人物を作り直すと新しい `person_id` になり、新しい対応付け、事前確認、登録が必要です。

## 保存するデータ

許可の行には、ID、センチ秒単位の範囲、改訂番号、録音内容のハッシュ、元の音声とチャンクの音声ファイルのID、音声の期限、時刻、管理者トークンのIDを保存します。音声、テキスト、名前、属性、ベクトルは保存しません。識別子と範囲は更新できず、許される変更は終了理由 `ended_reason` を1回だけ設定することです。この制約はデータベースのトリガーで強制します。挿入時のトリガーも、念のため現在の事実を確認し直します。挿入、更新、削除のたびに `transcript_mutations` を増やすため、それ以前に作った消去のプレビューは古いものとして扱われます。

## 互換性と切り戻し

- **スキーマ17から18への移行**では、空のテーブル1つと、そのインデックスとトリガーを1つのトランザクションで作ります。既存の行は変わりません。既定の応答、検索、MCPのツール、録音の表示も変わりません。
- 古いビルドはバージョン18のデータベースでは起動しません。切り戻すにはバージョン17のバックアップを復元します。そのバックアップに許可は存在しません。
- 古いバックアップを復元すると、後で取り消したり削除したりした許可が戻ることがあります。取り消しの記録を別に残し、復元したアーカイブを使う前に適用し直してください。

## まだ行っていないこと

- 稼働中のサービスには許可を使う抽出処理がなく、ベクトルの保存、暗号化、保持も行いません。ライブラリとしてのみ提供するプローブ（[voice-reference-probe.ja.md](voice-reference-probe.ja.md)）は、有効な許可1件の範囲を保存済みのチャンクから読み取り、特徴量を計算できるかを確認します。結果は状態だけで、ベクトルは破棄します。APIのルート、コマンド、ワーカーからは呼び出しません。
- 範囲内の話者が1人だけであることを自動で確認する仕組みはありません。根拠は、管理者の `confirm_single_speaker` と、上で説明した重なりの確認だけです。
- 同意そのもの（誰が、いつ、どのように同意したか）はAgentchの外で記録します。`confirm_consent` が記録するのは、管理者が同意を確認したと表明したことだけです。
