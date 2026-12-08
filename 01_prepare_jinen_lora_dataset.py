"""Prepare Jinen-format LoRA training/validation JSONL from local Markdown files
(cleaning OCR typos & speaker tags) plus a streaming general Japanese corpus.

Intended to run on Google Colab (after uploading your `.md` files to Drive or
`/content/md_inputs/`).

Usage:
    python 01_prepare_jinen_lora_dataset.py \
        --md-dir /content/md_inputs \
        --out-dir /content/lora_data \
        --general-samples 12000 \
        --law-samples 8000
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

from datasets import load_dataset
from sudachipy import dictionary, tokenizer

CTX_TOK = "\uee02"
IN_TOK = "\uee00"
OUT_TOK = "\uee01"

COMPOUND_PARTICLES = (
    "について",
    "において",
    "における",
    "によって",
    "による",
    "にとって",
    "に対して",
    "に対する",
    "に関して",
    "に関する",
    "を通じて",
    "を通して",
    "をめぐって",
    "をもって",
    "にわたって",
    "にしたがって",
    "にもとづいて",
    "として",
    "としての",
)

SUFFIX_MARKERS = ("ごと", "たち", "など", "こと", "とき", "ため", "的", "性", "化")

# Known OCR garbage patterns observed in scanned legal Markdowns
OCR_GARBAGE_RE = re.compile(
    r"(?:vヽ|1巾|Ill!|名登|感清|文オ|要子|723粂|有斐閣響|恋法対論|[0-9][一-龥ぁ-んァ-ヶ]|[\x00-\x08\x0b\x0c\x0e-\x1f])"
)
SPEAKER_PREFIX_RE = re.compile(r"^\*\*[^*]{1,12}:\*\*\s*")
FOOTNOTE_RE = re.compile(r"^\s*-?\s*\(注\d+\)")
TOC_DOTS_RE = re.compile(r"……|…{2,}")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？])")
JP_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")


def clean_markdown_lines(path: Path) -> list[str]:
    lines: list[str] = []
    in_code = False
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not s:
            continue
        if s.startswith("#") or s.startswith("---") or s.startswith("|"):
            continue
        if FOOTNOTE_RE.match(s) or TOC_DOTS_RE.search(s):
            continue
        s = SPEAKER_PREFIX_RE.sub("", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
        s = re.sub(r"`([^`]+)`", r"\1", s)
        s = re.sub(r"^\d+\.\s+", "", s)
        s = re.sub(r"\(注\d+\)", "", s)
        s = s.strip()
        if len(s) < 10 or OCR_GARBAGE_RE.search(s):
            continue
        for sent in SENTENCE_SPLIT_RE.split(s):
            sent = sent.strip()
            if 10 <= len(sent) <= 200 and not OCR_GARBAGE_RE.search(sent):
                if len(JP_CHAR_RE.findall(sent)) >= max(6, len(sent) // 2):
                    lines.append(sent)
    return lines


def is_clean_morphemes(morphemes) -> bool:
    """Reject sentences containing OOV/broken single-kanji or OCR-like splits."""
    for m in morphemes:
        surf = m.surface()
        if m.is_oov() and any("\u4e00" <= c <= "\u9fff" for c in surf):
            return False
        if not m.reading_form() and JP_CHAR_RE.search(surf):
            return False
    return True


def hira_to_kata(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            out.append(chr(code + 0x60))
        else:
            out.append(ch)
    return "".join(out)


def morpheme_reading_kata(m) -> str:
    surf = m.surface()
    if all(not ("\u4e00" <= c <= "\u9fff" or "\u3040" <= c <= "\u309f") for c in surf):
        return unicodedata.normalize("NFKC", surf)
    rf = m.reading_form()
    if not rf:
        return unicodedata.normalize("NFKC", hira_to_kata(surf))
    return unicodedata.normalize("NFKC", rf)


def build_slices_from_sentence(
    sent: str,
    tok,
    mode,
    rng: random.Random,
    max_slices_per_sent: int = 3,
) -> list[dict]:
    morphemes = list(tok.tokenize(sent, mode))
    if len(morphemes) < 3 or not is_clean_morphemes(morphemes):
        return []

    tokens = [(m.surface(), morpheme_reading_kata(m)) for m in morphemes]
    slices: list[dict] = []

    # Candidate start indices (at morpheme boundaries)
    candidate_starts = list(range(len(tokens)))
    rng.shuffle(candidate_starts)

    # Boost slices containing compound case particles or suffixes
    def has_priority_marker(text: str) -> bool:
        return any(p in text for p in COMPOUND_PARTICLES) or any(
            s in text for s in SUFFIX_MARKERS
        )

    for start in candidate_starts:
        if len(slices) >= max_slices_per_sent:
            break
        target_len = rng.randint(5, 26)
        surf_parts: list[str] = []
        kata_parts: list[str] = []
        cur_chars = 0
        end = start
        while end < len(tokens) and cur_chars < target_len:
            sf, kt = tokens[end]
            surf_parts.append(sf)
            kata_parts.append(kt)
            cur_chars += len(sf)
            end += 1

        surface = unicodedata.normalize("NFKC", "".join(surf_parts)).strip()
        kana = unicodedata.normalize("NFKC", "".join(kata_parts)).strip()
        if not (4 <= len(surface) <= 30 and 4 <= len(kana) <= 45):
            continue
        if not JP_CHAR_RE.search(surface):
            continue

        # 15% empty lctx for sentence-initial robustness, 85% left context up to 64 chars
        if start == 0 or rng.random() < 0.15:
            lctx = ""
        else:
            raw_lctx = "".join(sf for sf, _ in tokens[:start])
            lctx = unicodedata.normalize("NFKC", raw_lctx[-64:])

        prompt = f"{CTX_TOK}{lctx}{IN_TOK}{kana}{OUT_TOK}"
        slices.append(
            {
                "prompt": prompt,
                "target": surface,
                "priority": has_priority_marker(surface),
            }
        )
    return slices


def stream_general_sentences(limit: int, seed: int) -> list[str]:
    """Stream clean Japanese sentences from Wikipedia (20231101.ja)."""
    rng = random.Random(seed)
    ds = load_dataset(
        "wikimedia/wikipedia",
        "20231101.ja",
        split="train",
        streaming=True,
    )
    out: list[str] = []
    for row in ds:
        text = row.get("text", "")
        for para in text.splitlines():
            para = para.strip()
            if len(para) < 15:
                continue
            for sent in SENTENCE_SPLIT_RE.split(para):
                sent = sent.strip()
                if 12 <= len(sent) <= 180 and len(JP_CHAR_RE.findall(sent)) >= len(sent) // 2:
                    if rng.random() < 0.35:
                        out.append(sent)
                        if len(out) >= limit:
                            return out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md-dir", type=Path, default=None, help="Directory of .md files")
    ap.add_argument(
        "--md-file",
        type=Path,
        action="append",
        default=[],
        help="Explicit .md file path (repeatable)",
    )
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "out")
    ap.add_argument("--law-samples", type=int, default=8000)
    ap.add_argument("--general-samples", type=int, default=14000)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tok = dictionary.Dictionary().create()
    mode = tokenizer.Tokenizer.SplitMode.C

    md_paths: list[Path] = list(args.md_file)
    if args.md_dir is not None:
        md_paths.extend(sorted(args.md_dir.glob("*.md")))
    if not md_paths:
        raise SystemExit("Specify at least one --md-file or --md-dir containing .md files")

    law_sentences: list[str] = []
    for md_path in md_paths:
        cleaned = clean_markdown_lines(md_path)
        print(f"[md] {md_path.name}: {len(cleaned)} clean sentences")
        law_sentences.extend(cleaned)

    rng.shuffle(law_sentences)
    law_slices: list[dict] = []
    priority_slices: list[dict] = []
    for sent in law_sentences:
        for sl in build_slices_from_sentence(sent, tok, mode, rng):
            if sl["priority"]:
                priority_slices.append(sl)
            else:
                law_slices.append(sl)
        if len(law_slices) + len(priority_slices) >= args.law_samples * 2:
            break

    # Keep priority compound-particle/suffix slices up to 50% of law budget
    rng.shuffle(priority_slices)
    rng.shuffle(law_slices)
    prio_take = min(len(priority_slices), args.law_samples // 2)
    law_take = min(len(law_slices), args.law_samples - prio_take)
    selected_law = priority_slices[:prio_take] + law_slices[:law_take]
    print(f"[law] priority={prio_take}, regular={law_take}, total={len(selected_law)}")

    gen_sentences = stream_general_sentences(args.general_samples, args.seed)
    print(f"[general] streamed {len(gen_sentences)} sentences")
    selected_general: list[dict] = []
    for sent in gen_sentences:
        selected_general.extend(build_slices_from_sentence(sent, tok, mode, rng, max_slices_per_sent=2))
        if len(selected_general) >= args.general_samples:
            break
    selected_general = selected_general[: args.general_samples]
    print(f"[general] slices={len(selected_general)}")

    all_rows = [
        {"prompt": r["prompt"], "target": r["target"]}
        for r in (selected_law + selected_general)
    ]
    rng.shuffle(all_rows)

    val_n = max(100, int(len(all_rows) * args.val_ratio))
    val_rows = all_rows[:val_n]
    train_rows = all_rows[val_n:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        out_path = args.out_dir / name
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[write] {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
