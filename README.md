# ToraSpeech

軽量ローカル音声合成 **[chibi-tts](https://github.com/simulacra-inc/chibi-tts)** とローカル音声認識 **[chibi-asr](https://github.com/simulacra-inc/chibi-asr)** を内蔵した、VRChat 向けのデスクトップ読み上げ＆疑似ボイスチェンジャーアプリです。

**GPU 不要（CPU のみで高速動作）**・**外部サーバー起動不要（アプリ単体完結）**で、入力テキストやマイク音声を合成音声へ変換し、仮想マイク（VB-Cable 等）とヘッドセットへ同時再生しながら VRChat の Chatbox へ OSC 送信できます。

---

## 主な機能

- **CPU のみで動作する高速ローカル TTS（`chibi-tts` + `chibi-yomi` 内蔵）**
  - 標準同梱の **[chibi-tts-torano](https://huggingface.co/tlano/chibi-tts-torano)**（話者: `torano`・既定）および公式 **[chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts)**（話者: `yamato` / `mio`）により、起動直後から3話者を切替可能
  - `models/tts/` フォルダに自作・配布の `chibi-tts` モデルを追加するだけで、UI からモデル／話者を切替可能（exe 版でも追加可能）
  - 話速（`0.5x`〜`2.0x`）・2段階パイプライン先読みキュー・LRU 音声キャッシュ・再生停止／キュークリア対応
- **音声入力（疑似ボイスチェンジャー / `chibi-asr` 内蔵）**
  - 3モード切替：**自動送信（VAD）** / **PTT（グローバルキーまたはボタン長押し）** / **下書き（入力欄へ流し込み）**
  - 発話中リアルタイムプレビュー・VRChat `/chatbox/typing` 連動・音声出力中のマイクゲート（エコー防止）・読み上げ元（表示テキスト / カタカナ読み）切替・長話自動分割対応
- **複数音声出力デバイスへの同時再生**
  - 例：VB-Cable（VRChat のマイク入力へ）と自分のヘッドセット（モニター用）へ同時出力
  - UI の「デバイス設定...」からチェック選択・テスト再生・自動保存が可能
- **VRChat OSC 連携**
  - Chatbox 送信（`/chatbox/input`）・入力中通知（`/chatbox/typing`）
- **定型文ボタン**（`config/preset_messages.csv` から最大 8 件）

---

## かんたんな使い方（BOOTH 配布の exe 版）

https://tlano.booth.pm/items/9498137

1. 配布 ZIP を任意のフォルダへ展開します（日本語や深いパスを避けると安心です）。
2. **`ToraSpeech.exe`** をダブルクリックして起動します。
   - ※ コード署名がないため、初回起動時に Windows SmartScreen の警告が出る場合があります。「詳細情報」→「実行」で起動してください。
3. **「音声出力」** 内の **「デバイス設定...」** から音声の出力先（例：VB-Cable Input と自分のイヤホン等）にチェックを入れ、**「保存して適用」** をクリックします。
4. VRChat 側で OSC を有効にします（`Action Menu` → `Options` → `OSC` → `Enabled`）。
5. テキストを入力して **`Ctrl + Enter`** で送信します。疑似ボイチェンを使う場合は **「音声入力: OFF」** ボタンをクリックして ON にします。

---

## VRChat との音声接続（VB-Cable の設定）

ToraSpeech の音声を VRChat のマイクへ届けるには、仮想オーディオデバイス（**[VB-CABLE](https://vb-audio.com/Cable/)** など）を導入して以下のように接続します。

### テキスト読み上げ時の経路
```text
[ToraSpeech（音声出力）] ──▶ CABLE Input ══(VB-Cable)══▶ CABLE Output ──▶ [VRChat のマイク]
         └──────────────▶ 自分のイヤホン / ヘッドセット（モニター用・任意）
```

### 疑似ボイチェン（音声入力）を使う場合の経路
```text
[PC マイク] ──▶ [ToraSpeech（音声入力 → 音声出力）] ──▶ CABLE Input ══▶ CABLE Output ──▶ [VRChat のマイク]
                                └──────────────────▶ 自分のイヤホン / ヘッドセット（モニター用・任意）
```

### 設定のポイント
- **ToraSpeech の出力先（「音声出力」→「デバイス設定...」）**: **`CABLE Input`** にチェックを入れます（自分の耳でも確認したい場合は、普段使っているイヤホン／ヘッドセットにも同時にチェックを入れます）。
- **VRChat 側のマイク設定（`Audio` → `Microphone`）**: **`CABLE Output`** を選択します。
- **ToraSpeech のマイク入力（「音声入力」→「音声入力設定...」）**: 普段使っている **自分の PC マイク** を選択します（`CABLE Output` を選ぶと合成音声を拾ってループするためご注意ください）。

---

## ソースコードから実行する場合（GitHub 版）

### 前提環境
- Windows 10 / 11 (64-bit)
- Python 3.11 または 3.12（または [uv](https://docs.astral.sh/uv/)）

### セットアップと起動
1. リポジトリを取得後、`setup.bat` を実行します（仮想環境作成・依存パッケージ導入・`chibi-tts-torano` / `chibi-tts` / `chibi-yomi` / `chibi-asr` のモデル取得を自動で行います）。
   ```powershell
   .\setup.bat
   ```
2. `launch_toraspeech.bat` で起動します。
   ```powershell
   .\launch_toraspeech.bat
   ```

---

## カスタムボイスモデルの追加方法（exe 版 / ソース版 共通）

`chibi-tts` 形式のチェックポイント（`model.safetensors` と `config.json` が入ったフォルダ）を持っていれば、以下の手順で追加できます。

1. `ToraSpeech.exe`（または `app_main.py`）と同じ階層にある **`models\tts\`** フォルダを開きます。
2. 追加したいモデルのフォルダをそのままコピーします。
   ```text
   models/
   ├─ tts/
   │  ├─ chibi-tts-torano/     ← 標準同梱モデル (torano / 既定)
   │  ├─ chibi-tts/            ← 標準同梱・公式モデル (yamato / mio)
   │  └─ my-custom-voice/      ← 追加したいモデルフォルダ
   │     ├─ config.json
   │     └─ model.safetensors
   ├─ chibi-yomi/
   └─ chibi-asr/
   ```
3. アプリの **「モデル更新」** ボタン（またはアプリ再起動）を押すと、**「モデル」**・**「話者」** ドロップダウンから切り替えられるようになります。

---

## ショートカットキー

- `Ctrl + Enter`: 送信（入力欄をクリア）
- `Ctrl + Shift + Enter`: 途中送信（入力欄を残して送信）
- `Ctrl + Shift + Backspace`: 入力欄クリア
- `Ctrl + Shift + X`: 再生停止 / キュークリア

---

## 設定ファイル

初回起動時に `config/app_settings.example.json` から `config/app_settings.json` が自動生成されます。

- `tts.model` / `tts.voice` / `tts.speed` / `tts.pitch_shift` / `tts.pitch_range`: 使用モデル・話者・ピッチ設定
- `asr.*`: マイク入力デバイス・VAD しきい値・PTT キー・先読み設定（UI の「音声入力設定...」からも編集可能）
- `audio.*`: 出力デバイス一覧・前後無音・正規化・出力ゲイン
- `osc.*`: VRChat OSC 送信先・Chatbox アドレス設定
- `config/preset_messages.csv`: 定型文ボタンの内容

---

## 注意事項

- 未接続の仮想オーディオデバイス（Oculus 等）にチェックが入っていると再生開始が遅くなる場合があります。使わないデバイスのチェックは外してご利用ください。
- 自家用ツールをベースに公開しているため、すべての PC 環境・オーディオ機器での動作を保証するものではありません。
- グローバル PTT キー検知に Windows 標準 API（`GetAsyncKeyState`）を使用しているため、セキュリティソフトによっては exe 版が誤検知される場合があります。ソースコードはすべて公開しています。

---

## ライセンス・クレジット

- 本ソフトウェアおよび同梱ボイスモデル **[chibi-tts-torano](https://huggingface.co/tlano/chibi-tts-torano)** は **Apache License 2.0** のもとで公開されています（詳細は [LICENSE](LICENSE) および [NOTICE](NOTICE) を参照）。
- 音声合成・読み解析・音声認識エンジンには [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts) / [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) / [chibi-asr](https://github.com/simulacra-inc/chibi-asr)（Apache-2.0）を利用しています。
- 同梱話者 `torano`・`yamato`・`mio` はいずれも実在の人物の録音ではなく、`Irodori-TTS v4.1-Small`（MIT）でテキストキャプションから生成された合成音声を教師データとして学習されています。
