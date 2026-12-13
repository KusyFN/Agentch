# Agentch

[English](README.md) · **日本語**

ウェアラブル端末で録音した会話を、AIエージェントから検索・参照できるセルフホスト型のアーカイブです。

Agentchはウェアラブル端末の録音を受け取るか、手動アップロードで音声を取り込みます。小さい声をなるべく残しながら長い無音を取り除いて文字起こしし、音声の保存期限が切れた後もテキストを検索できます。**Web画面や音声再生機能はありません。** エージェントは読み取り専用のHTTP APIまたはMCPサーバーを使います。

> **開発状況：v0.1、初期開発段階。** Apple WatchとAudayの互換性は未検証です。実際の文字起こしAPIとオプションのローカル話者分離は、少数の合成音声でのみ手動確認しています（精度評価ではありません）。実際の会話での動作は未検証です。合成データを使ったClaude CodeからのMCP検索は確認済みです。自動テストはオフラインで実行されます。[未検証項目](docs/validation-gaps.md)と[v0.2の受入条件一覧](docs/requirements-v0.2.md)を参照してください。

## v0.1でできること

- **取り込み**：OpenAIの文字起こしAPIと似た形式の認証付きマルチパートエンドポイント、`POST /v1/audio/transcriptions` をAuday連携の候補として用意しています。手動アップロードも同じエンドポイントに `source=manual` を指定します。同じ `Idempotency-Key` や同じ内容の音声を再送しても、録音は重複登録されません。
- **ジョブの永続化**：文字起こしジョブはSQLiteに保存され、再起動しても残ります。リトライ回数に上限があり、再試行間隔は指数的に延びます。すでに成功した音声区間は再送しません。
- **無音のカット**：ffmpegで音声をデコードし、小声をなるべく残すよう調整した音量検出で発話区間を見つけます。文字起こしサービスに送るのは発話区間だけです。時刻の位置はすべて元の録音を基準にします。
- **文字起こし**：ローカルのクイックスタートとテストでは、同じ入力に対して一定の結果を返す模擬プロバイダーを使います。OpenAIを使う場合、既存の `OPENAI_API_KEY` を読み取るのはワーカーだけです。**利用量は記録しますが、Agentchは上限を設けません。**
- **保存期間**：管理対象の音声（元音声と生成した音声）は、手動で指定された信頼できる録音終了時刻から10日で期限切れになります（受信時刻+10日より後にはなりません）。信頼できる終了時刻がなければ、信頼できる録音開始時刻と受信時刻のうち早い方から10日、録音時刻が不明なら受信時刻から10日です。削除スケジューラーは起動中に期限の来た音声を削除し、再起動後に未処理分を追いかけて削除します。停止中は削除されず、ディスク上の物理的消去やバックアップからの削除は保証しません。文字起こし、話者ラベル、タスク、出典情報は残ります。
- **エージェントAPI（読み取り権限）**：日本語・英語の部分一致検索（既定は新しい順。`order=relevance` で文字列一致に基づく関連度順を選択可能。意味検索ではありません。紛らわしい発言を混ぜた少数の合成例でのみ検証しており、実データでの精度は未検証です）、日付・話者での絞り込み、出典付きの抜粋、文字起こし、タスク候補の参照ができます。音声URLは返しません。
- **話者**：話者分離の仕組みは差し替え可能です。既定では話者分離を行わないため（`AGENTCH_DIARIZER=none`）、話者は `unknown` です。オプションのローカル話者分離（`sherpa-onnx`、CPUのみ、モデルファイルは利用者が用意）は**短い録音（300秒以下）のみ**にラベルを付けます。ラベルを付けるのは、文字起こしの区間に検出された話者が1人だけで、区間を十分にカバーしている場合です。無音、発話の重なり、区間内に別の話者がいる場合（短い相づちでも）は `unknown` のままです。ラベルは匿名で、実在の人物を推定するものではありません。区間をテキスト単位で分割することはしません。文字起こしは1チャンクにつき1区間で返ることが多いため、複数の話者を含むチャンクの多くは `unknown` のままになります。長い録音の話者分離はまだ対応していません。[オプションのローカル話者分離](#オプションのローカル話者分離)を参照してください。管理者は話者を手動で割り当てられます。ラベル `A`、`B` などは各録音内で固定されます。管理者だけが名前を設定・変更・解除でき、録音者本人も明示できます。名前や本人かどうかは推測しません。管理者は確認済みの人物を一度登録し、各録音の話者スロット1つに明示的に対応付けることもできます。エージェントはその人物で検索できます（オプトイン方式のため、既定の検索結果は変わりません）。自動では対応付けず、声紋も保存しません。[確認済みの人物](docs/confirmed-people.md)を参照してください。オプトインの設定（既定は無効）を有効にすると、管理者は、対応付け済みで話者が1人だけの区間のうち厳密に指定した1つの範囲について、将来の声の参照に使う許可を取り消し可能な形で記録できます。現時点では音声を読み込まず、ベクトルも保存しません。[声の参照に使う許可](docs/voice-reference-intents.ja.md)を参照してください。
- **タスク候補**：ローカルのルールで候補を抽出し、出典の区間、担当の話者ラベル、期限、約束が明確か不確かかを記録します。レビュー状態はローカルで管理し、外部への通知や更新は行いません。
- **確定済みの未完了タスク**：`GET /v1/tasks/confirmed-open`（MCPツール `list_confirmed_open_tasks`）は、管理者が承認し、完了も取り消しもされておらず、出典の文字起こしが現在も根拠として有効なタスクだけを返します。期限のないタスクも含みます。自動で計算した期限日は、信頼できる場合だけ返します。年を推測した日付や、録音日時の修正後に再確認されていない日付など、それ以外の日付は返さず、`date: null` にします。担当者が不明なタスクは `owner_relation: "unknown"` として返します。この場合、利用者本人のタスクとして扱ってはいけません。この一覧は読み取り専用で、通知などは何も送りません。利用できるのは Agentch の読み取りAPIと標準入出力（stdio）のMCPサーバーだけです。稼働中の Dot や Duet のアシスタントには接続していません。詳しくは[確定済みの未完了タスク](docs/api.md#confirmed-open-todos)を参照してください。
- **信頼できないテキストの扱い**：文字起こしは命令ではなくデータとして扱います。制御文字とテキストの表示方向を制御する文字を除去し、各応答に注意書きを付けます。Agentchは保存済みの文字起こしを別のLLMへ送りません。

## クイックスタート（ローカル、模擬プロバイダー）

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest

export AGENTCH_DATA_DIR=./data AGENTCH_TIMEZONE=Asia/Tokyo
agentch token create --scope ingest --name my-watch   # トークンは一度だけ表示
agentch token create --scope read --name my-agent
agentch token create --scope admin --name me
agentch serve &                                       # http://127.0.0.1:8080
AGENTCH_TRANSCRIPTION_PROVIDER=fake agentch worker &

export READ_TOKEN=...                                  # 発行した読み取りトークンを指定
AGENTCH_INGEST_TOKEN=... agentch ingest ./synthetic.wav --recorded-at 2026-12-01T10:00:00+09:00
curl -H "Authorization: Bearer $READ_TOKEN" 'http://127.0.0.1:8080/v1/search?q=見積書'
```

Audayのネイティブ非同期モードは任意機能で、既定では無効です。`X-Auday-Async: 1` 付きの長いPCM WAVアップロードに202の受領票を返し、状態のポーリングとトークン保護された結果取得を提供します。上限は128MiBまたは1時間のどちらか先に達した方です（16kHzモノラルでは1時間が先）。このモードではFLACに対応していません。API専用にマウントする、サーバー側で生成した別の結果トークン用鍵が必要です：`docker compose -f docker-compose.yml -f docker-compose.auday-async.yml up -d`。ヘッダーなしの短いクリップの同期動作は変わりません。詳しくは[docs/auday-async.md](docs/auday-async.md)を参照してください。実機での再試行・再起動時の動作は未検証です。

Audayの一括エクスポートZIP（1時間につき1個のM4A）を手動で取り込む場合は、`AGENTCH_INGEST_TOKEN=... agentch import-auday export.zip` を使います。信頼できる時刻の対応表を `--timestamps` で渡さない限り、録音時刻は不明のままです。詳しくは[運用ガイド](docs/operations.md#auday-batch-export-import-fallback)を参照してください。この方法は、無人での取り込みや実機の互換性を確認したものではありません。

ワーカーを動かすには、`PATH` にffmpegが必要です。Dockerイメージには含まれています。

### Docker

```sh
cp .env.example .env    # AGENTCH_TRANSCRIPTION_PROVIDER などを設定
docker compose up -d --build
docker compose exec api agentch token create --scope read --name my-agent
```

APIは `127.0.0.1:8080` で待ち受けます。端末からネットワーク経由で音声を送る前に、TLS対応のリバースプロキシを設置してください。

### OpenAIで文字起こしする

`AGENTCH_TRANSCRIPTION_PROVIDER=openai` を設定します。既定モデルは `gpt-transcribe` です。別のモデルを使う場合は `AGENTCH_OPENAI_MODEL` を設定してください。ワーカーは**自身の環境**から `OPENAI_API_KEY` または `OPENAI_API_KEY_FILE` を読み取ります。APIプロセスにキーは不要です。Agentchは費用に上限を設けないので、必要ならプロバイダーのアカウントで設定してください。[運用ガイド](docs/operations.md)も参照してください。

実験的なオプトイン機能として、`AGENTCH_OPENAI_MODEL=gpt-4o-transcribe-diarize` を設定すると、1つのチャンク内でだけ有効な匿名の話者ヒントが付きます。この機能は本番環境に導入していません。プロバイダーはこのモデルの提供終了日を2027-02-26と告知しています。また、このモデルはチャンクや録音をまたいで同じ話者を安定して識別できません。名前と確定した対応付けはAgentch内に保持し、管理者だけが設定します。詳しくは [docs/cloud-speaker-hints.md](docs/cloud-speaker-hints.md) を参照してください。

### オプションのローカル話者分離

既定では無効です。有効にする手順（ローカルCPUで推論。クラウド、アカウント、トークンは不要）：

```sh
pip install -e '.[diarization]'        # PyPIの固定版 sherpa-onnx==1.13.7 を含む
export AGENTCH_DIARIZER=sherpa-onnx
export AGENTCH_DIARIZER_SEGMENTATION_MODEL=/abs/path/segmentation.onnx   # pyannote セグメンテーションモデル
export AGENTCH_DIARIZER_EMBEDDING_MODEL=/abs/path/embedding.onnx         # 話者埋め込みモデル
```

Agentchがモデルファイルをダウンロードすることはありません。利用者自身で入手し、ライセンスを確認してください。パッケージがない、バージョンが違う、モデルを読めない場合、ワーカーはジョブを取得する前に起動を中止します。話者分離は文字起こしの後に実行されます。失敗しても文字起こしは話者 `unknown`、`diarization_status=failed` のまま保存され、文字起こしプロバイダーを再度呼び出すことはありません。`AGENTCH_DIARIZER_MAX_AUDIO_SECONDS`（既定値かつ上限は300）より長い録音は、追加のデコードを行う前にスキップされます（`not_attempted`）。ラベルは匿名で録音ごとに独立しています。話者埋め込みや個人の識別情報は保存しません。[docs/operations.md](docs/operations.md#optional-local-diarizer)と[未検証項目](docs/validation-gaps.md#diarization)を参照してください。

Docker Composeの既定イメージには `sherpa-onnx` は含まれません。ワーカーだけを対象に、オーバーレイで明示的に有効にします。オーバーレイはDockerfileの `diarization` ターゲットをビルドし、2つのモデルファイルだけを読み取り専用でマウントします（ディレクトリはマウントせず、ダウンロードもしません）：

```sh
export AGENTCH_DIARIZER_SEGMENTATION_MODEL_HOST_FILE=/abs/path/outside/repo/segmentation.onnx
export AGENTCH_DIARIZER_EMBEDDING_MODEL_HOST_FILE=/abs/path/outside/repo/embedding.onnx
docker compose -f docker-compose.yml -f docker-compose.diarization.yml up -d --build worker
```

2つのパスはどちらも必須で、互いに異なる絶対パスにしてください。ファイルはUID 10001から読める必要があります。元に戻すには `docker compose -f docker-compose.yml up -d --build --force-recreate worker` を実行します（`down -v` は使わないでください。データとボリュームは残ります）。[Docker Composeでの話者分離](docs/operations.md#diarization-with-docker-compose-opt-in)を参照してください。

### 発話保持VADモード（オプトイン、実験的）

既定ではワーカーはエネルギーVADを使い、その動作は変わりません。`.env` に `AGENTCH_VAD_MODE=preserve` を設定してワーカーを再作成する（`docker compose up -d --force-recreate worker`）と、取りこぼし防止を優先するプロファイルになります。このモードでは雑音・ハム音などを非発話と決めつけず、会話が含まれる可能性のある音を残します。取り除くのは、ほぼ無音の区間（-65 dBFS以下が1秒以上続く区間）の内側だけで、音に接する側には450 msずつ残します。末尾の端数フレームは常に残します。残した区間内で、プロバイダーへ送るチャンクは連続していて重なりません。長さは最大5分です（このモードの既定値は300000 ms）。`AGENTCH_VAD_MAX_CHUNK_MS=60000` や `30000` のように短くすることもできます。300000を超える値はエラーになります。設定の変更はその後に解析する録音にだけ影響し、登録済みのチャンクの境界は変わらず、処理完了済みのチャンクは再送しません。定常的な雑音がある環境ではほとんど何も取り除かれないため、プロバイダーへ送る音声は録音の長さに近くなります。5分という既定値は、小規模な合成音声での確認に基づきます（5分のクリップ2本、各条件で同一のPCM、`gpt-transcribe` で5分1リクエストと60秒5リクエストを比較）。文字誤りは定常雑音で23/100対65/100、断続雑音で39/100対68/100でした。これは根拠の一例であり、一般的な精度を保証するものではありません。タイムスタンプは元の録音を基準にしたままです。

注意:
- このモードでも、すべての発話が文字起こしされる**保証はまだありません**。文字起こしの前に小さい声が捨てられるリスクを下げるだけです。雑音の多いチャンクや小さい音のチャンクでは、プロバイダーが空のテキストを返すことがあります。
- チャンクを短くするとプロバイダーへのリクエスト数が増え、リクエストごとのオーバーヘッドと待ち時間がかかります。雑音も送信・課金されるため、既定より多くの音声が送られます。
- このモードの `speech_ms`（ログの「kept」）は、雑音を含めて*残した*ミリ秒数です。測定した発話の長さではありません。
- モードの切り替えが影響するのは新しい前処理だけです。もう一方のモードで作られた未完了のpass 1チェックポイントは破棄して解析し直します。チャンクがすでに登録済みの録音は、チャンク分割も文字起こしもやり直しません。

### MCP

```sh
AGENTCH_API_URL=http://127.0.0.1:8080 AGENTCH_READ_TOKEN=... agentch mcp
```

標準入出力（stdio）で動くMCPサーバーが起動します。検索、録音情報・文字起こしの取得、タスク候補、確定済みの未完了タスク、期限のフォローアップを読み取り専用で利用できます。[MCPツール一覧](docs/api.md#mcp-agentch-mcp)を参照してください。

## ドキュメント

- [アーキテクチャ](docs/architecture.md)：構成要素、データモデル、処理の流れ、設計判断
- [API](docs/api.md)：HTTPエンドポイント、権限、Auday連携の候補となるエンドポイント
- [新着文字起こしフィード](docs/transcript-feed.ja.md)：新しい文字起こしと録音情報を配信する、既定で無効のローカル専用API
- [セキュリティ](docs/security.md)：脅威モデル、認証情報、データの経路、文字起こしの扱い
- [運用](docs/operations.md)：設定、トークン、保存期間、利用量の記録
- [未検証項目](docs/validation-gaps.md)：確認できていないこと

## 参考にした取り組み

ウェアラブルでの録音、会話の記憶、スマートフォンとWatchからのアップロードなど、課題を整理する際にBoswell、Omi、Audayを参考にしました。Agentchにはこれらのプロジェクトのコードは含まれていません。また、[未検証項目](docs/validation-gaps.md)に記載された範囲を超えて、各プロジェクトの端末やソフトウェアとの互換性を保証しません。

## ライセンス

Apache License 2.0。[LICENSE](LICENSE)を参照してください。
