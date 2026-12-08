# karukan-jinen-lora

`togatogah/jinen-v2-small.gguf`（Qwen3 109M ベースのかな漢字変換モデル）に対して、手元の Markdown 文書と一般日本語コーパスから Jinen 形式（`\uee02<lctx>\uee00<kana>\uee01<surface>`）の学習データを作成し、**Google Colab 上で LoRA 学習・元モデル結合・F16 / Q8_0 GGUF 出力**まで行うためのツール一式です。

## ファイル構成

- `01_prepare_jinen_lora_dataset.py`: ローカルで `.md` 文書（OCR 誤字フィルタ・話者ラベル除去）と Hugging Face の一般日本語コーパス（`wikimedia/wikipedia` `20231101.ja`）を混ぜて `train.jsonl` / `val.jsonl` を生成します。
- `karukan_lora_colab.ipynb`: Google Colab 用のノートブックです。パラメータ調整フォーム、GPU での LoRA 学習、**GPU 版／CPU 版それぞれの結合・GGUF 変換（F16 / Q8_0）セル**を含みます。
- `02_train_jinen_lora_colab.py`: Colab 以外でも CLI から同等の学習・GGUF 出力を実行できるスクリプトです。

---

## 1. 学習データの作成（ローカル）

`uv` で Python 3.12 環境を用意して実行する例です：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python sudachipy sudachidict_core datasets

.venv/bin/python 01_prepare_jinen_lora_dataset.py \
  --md-dir ./my_docs \
  --out-dir ./out \
  --law-samples 8000 \
  --general-samples 14000
```

特定の `.md` ファイルを個別に指定する場合は `--md-file` を複数回指定できます。

---

## 2. LoRA 学習と GGUF 結合（Google Colab）

1. Google Colab で GPU ランタイムを選択し、`karukan_lora_colab.ipynb` をアップロードして開きます。
2. セル 1 を実行後、セル 2 でローカルで生成した `out/train.jsonl` と `out/val.jsonl` をアップロードします。
3. セル 3 のフォームで `EPOCHS` / `LEARNING_RATE` / `LORA_R` / `LORA_ALPHA` / `TARGET_PRESET` 等を好みに合わせて調整します。
4. セル 4 で LoRA 学習を実行します（プロンプト部 `\uee01` までは損失マスク `-100`）。
5. セル **5A（GPU 版）** または **5B（CPU 版）** で LoRA を元モデルへ結合し、`F16` / `Q8_0` GGUF を生成します（`jinen-v2-small` 固有の `head_dim = 64` と 32,003 語彙メタデータも自動整合します）。
6. セル 6 で `jinen-v2-small-custom-Q8_0.gguf`（必要に応じて `F16` や単体 LoRA も）をダウンロードします。

---

## 3. Karukan での利用例 (`~/.config/karukan-im/config.toml`)

```toml
[conversion]
model = "jinen-v2-small-custom-q8"
prompt_format = "jinen"

[models]
jinen-v2-small-custom-q8 = { path = "/path/to/jinen-v2-small-custom-Q8_0.gguf", prompt_format = "jinen" }
```
