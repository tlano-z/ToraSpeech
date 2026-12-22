---
license: apache-2.0
language:
  - ja
tags:
  - text-to-speech
  - tts
  - chibi-tts
  - japanese
base_model: simulacra-inc/chibi-tts
---

# chibi-tts-torano

[simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts) をベースにファインチューニングし、単独話者 **`torano`** として切り出した軽量日本語 TTS モデルです（24 kHz / 約 17.3 MB / CPU 推論対応）。

## 収録話者

| 話者名 (`voice`) | 説明 |
| :--- | :--- |
| `torano` | [Irodori-TTS v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small)（MIT）でテキストキャプションから生成した合成音声を参照音声として追加学習した単独話者モデル |

実在の人物の録音音声は使用しておらず、合成音声を教師データとして学習されています。

## 使い方

### 1. ToraSpeech で使う
ダウンロードしたフォルダを `ToraSpeech` の `models/tts/chibi-tts-torano/` に配置して「モデル更新」を押すと選択できます。

### 2. Python (`chibi-tts`) から直接使う

```python
from chibi_tts.infer import load, speak
from chibi_tts.text import reader

model = load("chibi-tts-torano", device="cpu")
yomi = reader("chibi-yomi", "chibi-yomi/words.tsv", device="cpu")
wave, utterances = speak(model, yomi, "こんにちは！今日はいい天気ですね。", "torano")
```

## ライセンス

`simulacra-inc/chibi-tts` に準拠し、**Apache License 2.0** で公開しています。
上流の学習データ・使用モデルの帰属表示は `config.json` の `data` フィールドにも記載しています。
