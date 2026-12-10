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
3. セル 3 のフォームでハイパーパラメータを調整します（下表参照）。
4. セル 4 で LoRA 学習を実行します（プロンプト部 `\uee01` までは損失マスク `-100`）。
5. セル **5A（GPU 版）** または **5B（CPU 版）** で LoRA を元モデルへ結合し、`F16` / `Q8_0` GGUF を生成します（`jinen-v2-small` 固有の `head_dim = 64` と 32,003 語彙メタデータも自動整合します）。
6. セル 6 で `jinen-v2-small-custom-Q8_0.gguf`（必要に応じて `F16` や単体 LoRA も）をダウンロードします。
7. （任意）セル 7 で GGUF の `tokenizer.ggml.*` メタデータから `tokenizer.json` を再構成・ダウンロードできます（`tokenizer.json` 救済や Hugging Face 配布時に使用）。

### Colab パラメータ一覧（セル 3）

| パラメータ | 既定値 | 説明・調整の目安 |
| --- | --- | --- |
| `MODEL_SOURCE` | `huggingface` | 学習元モデルの取得先を `huggingface` / `google_drive` / `local_upload` から選択します。 |
| `BASE_REPO` | `togatogah/jinen-v2-small.gguf` | `MODEL_SOURCE = "huggingface"` 時のベースモデル Hugging Face リポジトリ。 |
| `GGUF_FILE` | `jinen-v2-small-f16.gguf` | `MODEL_SOURCE = "huggingface"` 時の F16 GGUF ファイル名（大文字・小文字に注意）。 |
| `DRIVE_GGUF_PATH` | `/content/drive/MyDrive/karukan_models/jinen-v2-small-f16.gguf` | `MODEL_SOURCE = "google_drive"` 時の Drive 上の GGUF パス。 |
| `DRIVE_TOKENIZER_PATH` | `""` | `MODEL_SOURCE = "google_drive"` 時の `tokenizer.json` パス。空欄時は GGUF と同じフォルダを探し、無ければ GGUF メタデータから自動再構成します。 |
| `EPOCHS` | `1.0` | 学習エポック数。過学習で一般文が崩れる場合は `0.5〜1.0`、効きが弱い場合は `1.5〜2.0` を試します。 |
| `LEARNING_RATE` | `5e-5` | 学習率。一般文を保ちつつ弱点だけ直すには `3e-5〜5e-5` が安定。強く寄せたい場合は `1e-4` 前後。 |
| `LORA_R` | `16` | LoRA のランク。小さいほど一般変換を壊しにくく（`8`）、大きいほど表現力が増します（`16〜32`）。 |
| `LORA_ALPHA` | `32` | LoRA のスケーリング係数。通常は `LORA_R` の `1〜2` 倍に設定します。 |
| `LORA_DROPOUT` | `0.05` | ドロップアウト率。少量データで過学習しやすい場合は `0.05〜0.1` にします。 |
| `BATCH_SIZE` | `16` | 1 GPU ステップあたりのバッチサイズ。VRAM 不足時は `8` に下げ、`GRAD_ACCUM` を増やします。 |
| `GRAD_ACCUM` | `2` | 勾配累積ステップ数。実質バッチサイズは `BATCH_SIZE × GRAD_ACCUM`（既定 `32`）。 |
| `MAX_LEN` | `192` | 1 サンプルの最大トークン長（左コンテキスト 64 文字＋読み＋出力で通常は `192` で十分）。 |
| `TARGET_PRESET` | `all_linear` | `all_linear`（`q/k/v/o` + `gate/up/down`）は複合格助詞・表記選択までしっかり矯正、`attention_only`（`q/k/v/o` のみ）は一般文を維持したまま文脈参照だけ穏やかに調整します。 |

---

## 3. Karukan での利用例 (`~/.config/karukan-im/config.toml`)

```toml
[conversion]
model = "jinen-v2-small-custom-q8"
prompt_format = "jinen"

[models]
jinen-v2-small-custom-q8 = { path = "/path/to/jinen-v2-small-custom-Q8_0.gguf", prompt_format = "jinen" }
```
