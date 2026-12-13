# 声の参照パイロットのイメージ（Issue #66、任意の Docker ターゲット）

[English](voice-reference-pilot-image.md)

Dockerfile には任意のターゲット `voice-reference-pilot` があります。このターゲットは、ローカルの運用者向け CLI
[`agentch voice-reference-pilot`](voice-reference-pilot.ja.md) と、それに必要な 2 つの任意の追加依存をまとめたイメージを作ります。合成データやカナリアのアーカイブを置いたホストに Docker はあるものの、追加依存を導入した Python 環境がない場合に使います。このページで扱うのは、イメージの作成とオフラインでの実行だけです。パイロットの各手順、拒否の条件、終了コードは[パイロットの手順書](voice-reference-pilot.ja.md)で説明しています。

## 変わること、変わらないこと

- 既定のビルドは変わりません。`docker build .` と基本の `docker-compose.yml` は、これまでどおり `runtime` ステージをビルドします。このステージには sherpa-onnx も cryptography も入っていません。話者分離用の追加の Compose ファイルも、これまでどおりワーカー用に `diarization` ターゲットだけをビルドします。新しいターゲットを参照する Compose ファイル、サービス、他のステージはありません。そのため、API、ワーカー、保持期間管理の各サービスのイメージ、設定、ポートは変わりません。
- このターゲットは、`docker build --target voice-reference-pilot` と明示したときだけビルドされます。既存の `diarization` ステージを土台にするので、バージョンを固定してビルド済みパッケージ（wheel）だけから導入した `sherpa-onnx==1.13.7` をそのまま使います。そのうえで、`pyproject.toml` の追加依存 `voice-references`（`cryptography>=46.0.0`）を加えます。ビルドでは、パッケージのメタデータで両方のバージョンを確かめ、パイロットのモジュールを読み込み、`pip check` を実行します。パイロットの手順は実行せず、sherpa-onnx のネイティブモジュールも読み込みません。モデルや鍵も取得しません。
- イメージは uid 10001（`agentch`）で動きます。引数を付けずに起動すると CLI のヘルプを表示して終了し、HTTP API は起動しません。ベースイメージから `EXPOSE 8080` と `VOLUME /data` を引き継ぎますが、これはメタデータにすぎません。このイメージのポートは公開しないでください（`-p` も `-P` も使いません）。Docker が名前のないボリュームを作らないよう、`/data` には必ず自分でマウントを指定します。
- イメージには、モデル、鍵、設定、アーカイブのどれも含まれません。それぞれを別のバインドマウントとして渡します。

## マウント

表の 1 行ごとに、ホスト側のディレクトリを 1 つずつ用意します。どのディレクトリも他のディレクトリの中に置かず、シンボリックリンクにもしないでください。ホスト側のディレクトリは uid 10001 の所有でモード `0700` にします。ただしモデルのディレクトリは読み取り専用なので `0755` でかまいません。このページのパスは `/srv/example-*` 以下の例です。実際のパスに置き換えてください。

| コンテナ内のパス | 保存するもの | アクセス | バックアップと復元 |
| --- | --- | --- | --- |
| `/data` | 合成データまたはカナリアのアーカイブ（`agentch.sqlite3`）を置きます。 | 読み書きできるようにします。SQLite がロックと WAL のファイルを使うためです。 | アーカイブ自体のバックアップに従います。 |
| `/voice/store` | `voice-reference-store.sqlite3` を置きます。 | 読み書きできるようにします。 | アーカイブと一緒にバックアップしてかまいません。 |
| `/voice/witness` | `voice-reference-revocation-witness.sqlite3` を置きます。 | 読み書きできるようにします。 | 別の復元単位として扱います。バックアップから復元せず、新しい版の上に古い版を戻しません。 |
| `/voice/key` | 32 バイトの鍵ファイルを置きます。 | `init --create-key` のときだけ書き込みを許し、その後は読み取り専用にします。 | 保存先と同じバックアップに含めません。 |
| `/voice/model` | 埋め込みモデルの `.onnx` ファイルを置きます。 | 読み取り専用にします。 | 自分で用意した複製を SHA-256 で確かめます。 |
| `/voice/config/pilot.json` | パイロット設定（ファイル 1 つ）を置きます。 | 読み取り専用にします。 | 運用者のメモと一緒に管理します。 |

`/data` には、合成データまたはカナリアのアーカイブだけを指定します。例えば[書き込み時コミットメントのカナリア](wav-block-commitments.ja.md)のアーカイブです。本番のデータボリュームは決してマウントしないでください。パイロットはアーカイブを作成も移行もせず、`init` が読むのはスキーマのバージョンだけです。アーカイブを読み書きできるようにマウントするのは、SQLite がロックと WAL のファイルを必要とするからです。`enroll` は保存先に書き込む間、アーカイブのロックを取ります。

## ビルドと準備

```sh
docker build --target voice-reference-pilot --tag agentch-voice-reference-pilot:local .
ARCHIVE_DIR=/srv/example-agentch-canary/data
STORE_DIR=/srv/example-voice-store/store
WITNESS_DIR=/srv/example-voice-witness/witness
KEY_DIR=/srv/example-voice-key/key
MODEL_DIR=/srv/example-voice-model/model
CONFIG_FILE=/srv/example-voice-config/pilot.json
sudo install -d -o 10001 -g 10001 -m 0700 "$STORE_DIR" "$WITNESS_DIR" "$KEY_DIR"
sudo install -d -o 10001 -g 10001 -m 0755 "$MODEL_DIR"
```

アーカイブのディレクトリは事前に存在し、uid 10001 の所有である必要があります。カナリアのワーカーが作成したディレクトリはこの条件を満たします。埋め込みモデルはモード `0444` で `$MODEL_DIR` に複製し、SHA-256 を記録します。Agentch はモデルをダウンロードしません。

設定には、次のようにコンテナ内のパスを書きます。`archive_data_dir` は、イメージの `AGENTCH_DATA_DIR` である `/data` にします。`store_id` は、次の節の `new-id store` で取得します。

```json
{
  "format": "agentch.voice-reference-pilot.v1",
  "enabled": true,
  "archive_data_dir": "/data",
  "store_id": "vrs_<new-id が出力した 16 進 32 桁>",
  "store_dir": "/voice/store",
  "witness_dir": "/voice/witness",
  "key_file": "/voice/key/pilot.key",
  "key_id": "pilot-key-1",
  "embedding_model": {"path": "/voice/model/speaker.onnx", "sha256": "<16 進 64 桁>"}
}
```

設定は uid 10001 の所有、モード `0600` のファイル 1 つとして置きます。例えば
`sudo install -o 10001 -g 10001 -m 0600 pilot.json "$CONFIG_FILE"` を実行します。

## 実行

各手順は、毎回新しいオフラインのコンテナで、同じ制限を付けて実行します。次のシェル関数に、その制限をまとめています。`VRP_ENABLED=1` を付けない限りパイロットは無効のままです。`VRP_KEY_WRITABLE=1` を付けない限り、鍵のディレクトリは読み取り専用でマウントされます。

```sh
vrp() {
  key_ro=",readonly"
  [ "${VRP_KEY_WRITABLE:-0}" = 1 ] && key_ro=""
  docker run --rm --pull never --network none --user 10001:10001 --read-only \
    --cap-drop ALL --security-opt no-new-privileges:true --pids-limit 64 --memory 512m \
    --tmpfs /tmp:rw,noexec,nosuid,nodev,size=16m \
    --env AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED="${VRP_ENABLED:-0}" \
    --mount "type=bind,source=$ARCHIVE_DIR,target=/data" \
    --mount "type=bind,source=$STORE_DIR,target=/voice/store" \
    --mount "type=bind,source=$WITNESS_DIR,target=/voice/witness" \
    --mount "type=bind,source=$KEY_DIR,target=/voice/key$key_ro" \
    --mount "type=bind,source=$MODEL_DIR,target=/voice/model,readonly" \
    --mount "type=bind,source=$CONFIG_FILE,target=/voice/config/pilot.json,readonly" \
    agentch-voice-reference-pilot:local agentch voice-reference-pilot "$@"
}
vrp new-id store
VRP_ENABLED=1 VRP_KEY_WRITABLE=1 vrp init --config /voice/config/pilot.json --create-key
vrp replay --config /voice/config/pilot.json
```

残りの手順（`authorize-retention`、`enroll`、`candidate`、`chunk-hint-candidate`、`revoke-consent`）の引数は、[パイロットの手順書](voice-reference-pilot.ja.md)と同じです。手順書でパイロットの有効化が必要な手順には、先頭に `VRP_ENABLED=1 vrp` を付けます。`revoke-consent` と `replay` は無効のままでも実行できます。各手順は、ID と固定のコードだけを含む JSON オブジェクトを 1 つ出力します。鍵、ベクトル、パス、名前は出力しません。鍵は `$KEY_DIR` から動かさず、リポジトリ、Issue、CI の設定、ログに複製しないでください。

コンテナはポートを公開せず、管理用のルートも追加しません。ループバック以外のネットワークインターフェースもありません。バックグラウンドでは何も動かず、各コンテナは手順を 1 つ実行すると終了します。名前の割り当てやメディアの処理を自動で行うことはありません。

## CI のスモークテスト

[`voice-reference-pilot-image-smoke.yml`](../.github/workflows/voice-reference-pilot-image-smoke.yml) は Linux x86_64 で動きます。Dockerfile、`pyproject.toml`、パイロットのコードを変更したプルリクエストと、手動の実行が対象です。このターゲットだけをビルドし、ネットワーク `none`、uid 10001、読み取り専用のルートファイルシステム、権限（capability）なし、ポートの公開なしの条件で次を確かめます。

1. 既定のコマンドで CLI のヘルプを表示します。
2. sherpa-onnx とパイロットのモジュールを読み込み、メモリ上だけのランダムな鍵で AES-GCM のメッセージを 1 つ暗号化して復号します。
3. ランナーの一時ディレクトリに、現在のスキーマの空のアーカイブを新しく作成します。
4. `AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED` が無効のとき、`init` が拒否し、何も書き込まないことを確かめます。
5. `init --create-key`、2 回目の `init`（鍵を読み取り専用でマウントし、拒否されることを確かめます）、`replay` を実行します。いずれも、アーカイブ、保存先、ウィットネス、鍵、モデル、設定を別々にマウントします。
6. 鍵のサイズとモード、保存先とウィットネスがそれぞれ自分のディレクトリにあること、アーカイブのファイルが 1 バイトも変わっていないこと、どのログにも鍵が含まれないことを確かめます。
7. このイメージを土台に、CI 専用のテスト用レイヤーをビルドします（[`ci/voice-chunk-hint-e2e/Dockerfile`](../ci/voice-chunk-hint-e2e/Dockerfile)）。このレイヤーには pytest と `tests/` の複製だけを加え、ビルドには一時ディレクトリのビルドコンテキストを使います。その中で [`tests/test_voice_chunk_hint_pilot.py`](../tests/test_voice_chunk_hint_pilot.py) を実行します。ホストのディレクトリは一切マウントせず、書き込める場所は 512 MiB の `/tmp`（tmpfs）だけです。メモリの上限は 1 GiB です。

手順 4 と 5 のコンテナは、`docker inspect` で次の点を確かめます。ネットワークが `none` であること、ポートの割り当てがないこと、uid 10001 で動くこと、ルートファイルシステムが読み取り専用であること、権限を外していること、`no-new-privileges` が付いていること、マウントが上の 6 つだけであること、パイロットの有効化の変数以外に環境変数を加えていないことです。手順 7 のコンテナも同じ制限を確かめ、加えてホストやボリュームのマウントがなく、tmpfs が `/tmp` と読み取り専用の `/data` だけであることを確かめます。収集したテストがすべて成功しなければ、この手順は失敗します。スキップが 1 件でもあれば失敗として扱います。テスト用レイヤーにはローカルのタグだけを付け、レジストリには送りません。最後にパイロットのイメージと一緒に削除します。既定の `runtime` ステージと Compose ファイルは、ビルドせずにファイルの内容だけを確かめます。

手順 7 では、チャンク内の話者ヒントの照会について、既存の合成データの受け入れテストを Linux x86_64 で実行します。テストの内容は次のとおりです。

- 1 人につき 2 本の元の録音を用意し、それぞれに許可済みの意図と登録済みの参照を持たせます。
- 照会には、登録に使っていない 3 本目の録音を使います。この録音の 2 つのチャンクでは、話者の順番が入れ替わっています。
- チャンクや順番（ordinal）の指定が違う照会と、話者の交代をまたぐ区間の照会が拒否されることを確かめます。
- 結果が確認用の提案に留まることを確かめます。結果は `requires_human_confirmation: true` と `calibrated: false` を返し、アーカイブの行は 1 つも変わりません。
- 発話区間と書き起こし全体の消去を確かめます。
- 同意を撤回すると、撤回した人が候補に出なくなることを確かめます。

入力はすべて合成データです。声の代わりに 2 つの正弦波を使います。OpenAI のアダプターは `httpx.MockTransport` 上で動き、偽の鍵と `.invalid` のホストを使います。埋め込みモデルの代わりに、テスト専用の処理が各正弦波を決まった方向のベクトルに変換し、ハッシュから決まる小さなずれを加えます。このテストで分かるのは、パッケージしたコードが Linux 上でネットワークなしに動くことです。声の認識精度は測っていません。精度の測り方は[認識精度の測定チェックリスト](voice-recognition-measurement-checklist.ja.md)を参照してください。

## 制約

- スモークテストでは、埋め込みモデルのダウンロードも読み込みも行いません。モデルのマウントには生成したダミーのバイト列を置いており、`init` はこれを開きません。モデルを読み込む `enroll` と候補の手順は、手順 7 でテスト専用の代替処理を使う場合に限り、コンテナで動かします。実際のモデルは、コンテナでは一度も動かしていません。
- 実際の録音、実際のアーカイブ、長時間の運用は使っていません。スモークテストは x86_64 だけを対象にしています。他のアーキテクチャで使えるかどうかは、sherpa-onnx と cryptography のビルド済みパッケージがあるかどうかに左右されます。
- `cryptography` には下限しか指定していないため、ビルドし直すと、互換性のある新しい版が入ることがあります。ビルドの出力には、導入されたバージョンが表示されます。
- パイロット自体の既知の制約はそのまま残ります。[パイロットの手順書](voice-reference-pilot.ja.md#既知の制約)を参照してください。
