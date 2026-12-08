"""Train a LoRA adapter on jinen-v2-small (or Qwen3) in Google Colab and export
the adapter as GGUF for Karukan (`[models] lora = ...`).

Loss is masked (`-100`) on all prompt tokens up to `\uee01` so gradients only
update the kana-to-kanji conversion output + EOS.

Usage:
    python 02_train_jinen_lora_colab.py \
        --train-jsonl /content/lora_data/train.jsonl \
        --val-jsonl /content/lora_data/val.jsonl \
        --out-dir /content/lora_out
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch
from datasets import Dataset
from huggingface_hub import hf_hub_download
from peft import LoraConfig, TaskType, get_peft_model
from tokenizers import Tokenizer as HFTokenizer
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
)


def load_jinen_tokenizer(repo_id: str) -> PreTrainedTokenizerFast:
    tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
    raw_tok = HFTokenizer.from_file(tok_path)
    return PreTrainedTokenizerFast(
        tokenizer_object=raw_tok,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
    )


def build_tokenized_dataset(
    jsonl_path: Path, tok: PreTrainedTokenizerFast, max_len: int = 192
) -> Dataset:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line]
    eos_id = tok.eos_token_id

    def encode(row: dict) -> dict:
        prompt_ids = tok.encode(row["prompt"], add_special_tokens=False)
        target_ids = tok.encode(row["target"], add_special_tokens=False) + [eos_id]
        input_ids = (prompt_ids + target_ids)[:max_len]
        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = ([-100] * prompt_len) + input_ids[prompt_len:]
        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }

    ds = Dataset.from_list(rows)
    return ds.map(encode, remove_columns=["prompt", "target"])


class CausalPadCollator:
    def __init__(self, pad_id: int) -> None:
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attention_mask = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attention_mask.append(f["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-repo", default="togatogah/jinen-v2-small.gguf")
    ap.add_argument("--gguf-file", default="jinen-v2-small-f16.gguf")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--export-merged", action="store_true", help="Merge LoRA and export F16 + Q8_0 GGUF")
    ap.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/llama.cpp"))
    args = ap.parse_args()

    tok = load_jinen_tokenizer(args.base_repo)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    cfg = AutoConfig.from_pretrained(args.base_repo, gguf_file=args.gguf_file)
    if getattr(cfg, "hidden_size", 0) == 768 and getattr(cfg, "num_attention_heads", 0) == 12:
        cfg.head_dim = 64

    base_hf_dir = args.out_dir / "base_hf"
    if not (base_hf_dir / "config.json").exists():
        tmp_model = AutoModelForCausalLM.from_pretrained(
            args.base_repo,
            gguf_file=args.gguf_file,
            config=cfg,
            dtype=dtype,
        )
        tmp_model.is_quantized = False
        if hasattr(tmp_model, "hf_quantizer"):
            tmp_model.hf_quantizer = None
        if hasattr(tmp_model.config, "quantization_config"):
            delattr(tmp_model.config, "quantization_config")
        tmp_model.save_pretrained(base_hf_dir, safe_serialization=True)
        tok.save_pretrained(base_hf_dir)
        del tmp_model

    model = AutoModelForCausalLM.from_pretrained(base_hf_dir, dtype=dtype)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = build_tokenized_dataset(args.train_jsonl, tok)
    val_ds = build_tokenized_dataset(args.val_jsonl, tok)

    adapter_dir = args.out_dir / "peft_adapter"
    train_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=CausalPadCollator(tok.pad_token_id),
    )
    trainer.train()

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    print(f"[saved] PEFT adapter -> {adapter_dir}")

    # Convert PEFT adapter to GGUF LoRA if llama.cpp is available
    conv_script = args.llama_cpp_dir / "convert_lora_to_gguf.py"
    if conv_script.exists():
        out_gguf = args.out_dir / "jinen-v2-small-custom-lora.gguf"
        subprocess.run(
            [
                "python",
                str(conv_script),
                "--base",
                str(base_hf_dir),
                "--outfile",
                str(out_gguf),
                str(adapter_dir),
            ],
            check=True,
        )
        print(f"[exported] GGUF LoRA -> {out_gguf}")
    else:
        print(f"[note] {conv_script} not found; run convert_lora_to_gguf.py manually.")

    if args.export_merged:
        merged_dir = args.out_dir / "merged_hf"
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(merged_dir, safe_serialization=True)
        tok.save_pretrained(merged_dir)
        print(f"[merged] HF model -> {merged_dir}")

        hf_conv = args.llama_cpp_dir / "convert_hf_to_gguf.py"
        base_conv = args.llama_cpp_dir / "conversion" / "base.py"
        if base_conv.exists():
            txt = base_conv.read_text(encoding="utf-8")
            jinen_hash = "1de1df027fcd2cfdd6fc3b5f13f252f2d0bb51e2d4a8689d19b4350c2d9003b1"
            if jinen_hash not in txt:
                txt = txt.replace(
                    'raise NotImplementedError("BPE pre-tokenizer was not recognized - update get_vocab_base_pre()")',
                    f'if chkhsh == "{jinen_hash}":\n            return "default"\n        raise NotImplementedError("BPE pre-tokenizer was not recognized - update get_vocab_base_pre()")',
                )
                base_conv.write_text(txt, encoding="utf-8")
        f16_gguf = args.out_dir / "jinen-v2-small-custom-F16.gguf"
        q8_gguf = args.out_dir / "jinen-v2-small-custom-Q8_0.gguf"
        if hf_conv.exists():
            subprocess.run(
                [
                    "python",
                    str(hf_conv),
                    str(merged_dir),
                    "--outfile",
                    str(f16_gguf),
                    "--outtype",
                    "f16",
                ],
                check=True,
            )
            print(f"[exported] F16 GGUF -> {f16_gguf}")
            orig_gguf = hf_hub_download(repo_id=args.base_repo, filename=args.gguf_file)
            import shutil
            from gguf import GGUFReader, GGUFWriter
            r_orig = GGUFReader(orig_gguf)
            r_cust = GGUFReader(str(f16_gguf))
            tmp_gguf = f16_gguf.with_suffix(".gguf.fixed")
            w = GGUFWriter(str(tmp_gguf), r_cust.fields["general.architecture"].contents())
            for k, f in r_cust.fields.items():
                if not k.startswith("GGUF.") and k != "general.architecture" and not k.startswith("tokenizer."):
                    w.add_key_value(k, f.contents(), f.types[0], sub_type=f.types[1] if len(f.types) > 1 else None)
            for k, f in r_orig.fields.items():
                if k.startswith("tokenizer."):
                    w.add_key_value(k, f.contents(), f.types[0], sub_type=f.types[1] if len(f.types) > 1 else None)
            for t in r_cust.tensors:
                w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            shutil.move(str(tmp_gguf), str(f16_gguf))
            print(f"[fixed] F16 GGUF tokenizer metadata -> {f16_gguf}")

            quant_bin = args.llama_cpp_dir / "build" / "bin" / "llama-quantize"
            if not quant_bin.exists():
                subprocess.run(
                    [
                        "cmake",
                        "-S",
                        str(args.llama_cpp_dir),
                        "-B",
                        str(args.llama_cpp_dir / "build"),
                        "-DGGML_NATIVE=OFF",
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        "cmake",
                        "--build",
                        str(args.llama_cpp_dir / "build"),
                        "--target",
                        "llama-quantize",
                        "-j4",
                    ],
                    check=True,
                )
            subprocess.run(
                [str(quant_bin), str(f16_gguf), str(q8_gguf), "Q8_0"],
                check=True,
            )
            print(f"[exported] Q8_0 GGUF -> {q8_gguf}")


if __name__ == "__main__":
    main()
