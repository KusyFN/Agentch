# 声の参照の抽出プローブ（Issue #66、ライブラリのみ、未接続）

[English](voice-reference-probe.md)

`agentch/voice_reference_probe.py` は、登録済みの[声の参照に使う許可](voice-reference-intents.ja.md)1件について、許可された範囲を録音の保存済みチャンクから読み取り、許可が途中で変わらないまま特徴量を計算できるかを確認します。結果は状態だけです。このプローブは登録（enrollment）に向けた一段階であり、登録そのものではありません。

この機能が**行わない**こと：

- ベクトルを返しません。ベクトルはメモリ上で計算して検査した後に破棄します。保存、暗号化、比較、ログ出力は行わず、データベースとファイルシステムにも書き込みません。
- APIのルート、CLIコマンド、ワーカーの処理、スケジューラー、マイグレーション、設定、モデルのダウンロードは追加しません。現時点でこの機能を呼び出すのはテストだけです。参照を保存する処理は、別の変更として個別にレビューします。
- 元のアップロードファイルは開かず、録音全体もデコードしません。呼び出し元からパスを受け取ることもありません。

## 使い方

```python
from agentch.db import connect
from agentch.timeutil import utc_now
from agentch.voice_reference_probe import probe_reference_extraction

result = probe_reference_extraction(conn, settings, "vri_...", backend, clock=utc_now)
# ProbeResult(succeeded=True, code="succeeded") または ProbeResult(succeeded=False, code="source_changed")
```

`backend` には、[voice-span-embedding.md](voice-span-embedding.md) の `EmbeddingBackend` を渡します。通常は、バージョンを固定し、ハッシュを確認した sherpa-onnx のバックエンドです。`conn` はトランザクションの外で渡します。結果に含まれるのは `succeeded` と `code` だけで、ベクトル、サンプル、パス、ID、時刻は含みません。

## 手順

| 手順 | 確認すること | 失敗時のコード |
| --- | --- | --- |
| 1 | `AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED` が有効であることを確認します。無効の場合は、有効な間に登録した許可であっても何も読みません。 | `feature_disabled` |
| 2 | バックエンドが有効な `ExtractorSpec` を持つことを確認します。 | `invalid_backend` |
| 3 | 1つの読み取りスナップショット（書き込みロックなし）で、指定したIDと完全に一致する許可が存在し、[voice-reference-intents.ja.md](voice-reference-intents.ja.md) の最新状態での確認に現在時刻で合格することを確認します。合格の条件は、有効で期限切れでなく、引き続き要件を満たし、許可に結び付いた事実が変わっていないことです。 | `intent_not_found`、`intent_not_usable` |
| 4 | 許可に結び付いたチャンクの行とその `audio_files` の行が、許可と同じ録音に属し、許可が指すチャンクとファイルであり、削除されておらず、許可と同じ音声の期限を持ち、範囲を含むことを確認します。保存されている `relative_path` は、`chunks/<recording_id>/<index:04d>.wav`（メモリ上で処理するワーカー）か `chunks/<recording_id>/generation-<n>/<index:04d>.wav`（ストリーミング処理のワーカー）のどちらかと完全に一致する必要があります。`n` は先頭に0を付けない整数で、ジョブの `lease_generation` 以下です。それ以外のパスは拒否します。 | `source_not_canonical` |
| 5 | 保存されている `byte_size` が、ワーカーが書き込むサイズ（ヘッダー44バイトと、1サンプルあたり2バイト）と等しいことを確認します。チャンク `[start_ms, end_ms)` は、16 kHzの元の時間軸でサンプル `[start_ms × 16, end_ms × 16)` を保持します。 | `source_size_mismatch` |
| 6 | スナップショットの外で、音声のルートからパスの要素を1つずつ、ディレクトリの記述子を基準に `O_NOFOLLOW` で開きます。`Path.resolve()` で解決したパスを開き直す方法は使いません。音声のルートより下にシンボリックリンクがある場合、ファイルがない場合、複数のハードリンクがある場合、通常のファイルでない場合は拒否します。開いたファイルのサイズは、保存されているサイズと等しい必要があります。 | `source_unavailable`、`source_size_mismatch` |
| 7 | 同じ記述子から範囲を読みます。WAVは16 kHz・モノラル・16ビットの標準形式で、チャンクのサンプル数をそのまま宣言している必要があります。チャンク内の読み取り位置は「許可の `start_ms` − チャンクの `start_ms`」で、整数で正確に求まります。範囲を切り詰めることはしません。 | `source_layout_mismatch` |
| 8 | データベースのトランザクションを開いていない状態でバックエンドを実行します。無音、バックエンドのエラー、不正なベクトルは拒否します。 | `extraction_refused` |
| 9 | 保持している記述子と、パスをたどり直して開いたファイルが、同じファイルを指すことを確認します。比較するのは、デバイス、iノード、サイズ、更新時刻、変更時刻、モード、リンク数です。置き換え、削除、変更されたファイルは拒否します。 | `source_changed` |
| 10 | 時刻を読み直し、新しいスナップショットで手順3〜5を再実行します。結果は最初と完全に一致する必要があります。取り消し、自動の終了、音声の期限の経過、許可・チャンク・ファイル・ジョブの行の変更があれば拒否し、計算したベクトルを破棄します。 | `authorization_changed` |

例外として呼び出し元に伝えるのは、データベースのエラーと、`KeyboardInterrupt` などの割り込みだけです。それ以外の結果は、すべて上のいずれかのコードで返します。

## 前提と制約

- プローブは抽出処理に `SpanQuality(speech_ms=範囲の長さ, overlap=False, noisy=False)` を渡します。根拠は許可そのものです。管理者は範囲全体で対応付けた人物だけが話していることを確認し、事前確認では重なる区間を除外しています。雑音を自動で検出する仕組みはありません。抽出処理の無音の確認は引き続き適用します。
- `AudioStore` と同じく、音声のルート自体は運用者が置いたシンボリックリンクでも構いません。ルートより下のリンクは拒否します。
- 2回の確認の間にファイルが変更され、メタデータまで同じ値に戻された場合は検出できません。アーカイブの他の部分と同じく、音声のディレクトリはAgentchだけが書き込める状態にしてください。プローブはチャンクごとの内容の記録を使わないため、初回確認より前に、同じサイズ・形式の別のWAVへ置き換わっていた場合は区別できません。この記録、新しくストリーミング処理で書き込むチャンクでの記録（既定では無効）、プローブで使うための残りの段階は [wav-block-commitments.ja.md](wav-block-commitments.ja.md) で説明します。
- プローブには、`dir_fd` 付きの `os.open`、`O_NOFOLLOW`、`O_DIRECTORY`（LinuxとmacOSで利用可能）が必要です。使えない環境では `source_unavailable` で拒否します。

## 再利用できる読み取り部品

- `agentch.wav_span.read_wav_span_from_descriptor(fd, start_ms, end_ms)` は、呼び出し元が開いて保持している記述子に、`read_wav_span` と同じ規則を適用します。記述子は閉じません。
- `agentch.voice_embedding.embed_wav_span(pcm, start_ms, end_ms, span, backend)` は、読み取り済みの範囲から、`extract_span_embedding` と同じ規則で特徴量を計算します。

## テスト

`tests/test_voice_reference_probe.py` は、テスト用ワーカーが書き込んだ合成WAVのチャンクと、代用のバックエンドだけを使います。次の場合を確認します。最初のチャンクと、オフセットのある後続のチャンクでの成功（サンプルは元の時間軸と一致する必要があります）、世代別ディレクトリの形式、別の録音を指すパスや音声のルートの外に出るパス、シンボリックリンクのファイルとディレクトリ、複数のハードリンクがあるファイル、ファイルがない場合、サイズとヘッダーの不一致、許可の登録後に設定を無効にした場合、バックエンドの実行中の取り消し・期限切れ・行の変更・ファイルの置き換えです。これらのテストに合格しても、実際の音声での特徴量の品質については何も分かりません。
