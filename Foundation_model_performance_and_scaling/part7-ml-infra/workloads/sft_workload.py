"""Dependency-free SFT pair selection and response-only label construction.

    No model/tokenizer is imported. Token IDs must be produced on cloud using the
    explicitly chosen tokenizer, with prompt and response encoded separately and
    add_special_tokens=False. No implicit chat template or BOS is inserted.
"""
import hashlib
import json
from pathlib import Path

PART5_SFT_SHA256 = "55bf19e43fba511b5e90fc256c5e415f68049de25caf1204cae25475a93f241f"


def select_pairs(source, *, expected_sha256=PART5_SFT_SHA256, train_count=128,
                 eval_count=16, seed=12345):
    """Read hash-pinned JSONL and return disjoint deterministic pairs plus provenance.

    Inputs: existing Part 5 prompt/response file, expected digest and selection
    counts/seed. Keeps exact text and the first response for each exact prompt;
    assigns unique prompt groups by SHA256(seed,prompt), then splits. Raises on
    malformed/empty records, hash mismatch or insufficient unique prompts. No
    reward filtering, model loading, tokenization or writes occur here.
    """
    for value in (train_count, eval_count):
        if type(value) is not int or value < 1:
            raise ValueError("Split counts must be positive integers")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    raw = Path(source).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("SFT source hash differs from the recorded reference")
    groups = {}
    rows = raw.decode("utf-8").splitlines()
    for index, line in enumerate(rows):
        try:
            row = json.loads(line)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid SFT JSON at source index {index}") from exc
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip()
                                            for key in ("prompt", "response")):
            raise ValueError(f"Nonempty prompt/response required at source index {index}")
        groups.setdefault(row["prompt"], dict(source_index=index, prompt=row["prompt"], response=row["response"]))
    ordered = sorted(groups.values(), key=lambda row: hashlib.sha256(
        json.dumps([seed, row["prompt"]], ensure_ascii=False).encode()).hexdigest())
    if len(ordered) < train_count + eval_count:
        raise ValueError("Not enough unique prompts for disjoint train/evaluation splits")
    train, evaluation = ordered[:train_count], ordered[train_count:train_count+eval_count]
    receipt = dict(source_name=Path(source).name, source_sha256=digest, source_rows=len(rows),
        unique_prompts=len(groups), duplicate_prompt_rows=len(rows)-len(groups),
        selection="SHA256([seed, exact prompt]); first response per prompt; no regrading",
        seed=seed, train_indices=[row["source_index"] for row in train],
        evaluation_indices=[row["source_index"] for row in evaluation],
        evaluation_scope="held-out SFT loss; not MATH answer accuracy")
    return train, evaluation, receipt


def response_example(prompt_ids, response_ids, *, eos_token_id, max_length):
    """Return lists for causal-LM inputs/mask/labels from separately encoded segments.

    Prompt labels are -100; response and one terminal EOS are supervised. Avoids
    adding a second EOS when already present. Rejects empty/invalid segments and
    overlength examples rather than silently truncating away response targets.
    The future cloud collator must pad labels with -100 and masks with zero.
    """
    if type(eos_token_id) is not int or eos_token_id < 0:
        raise ValueError("A valid tokenizer EOS ID is required")
    if type(max_length) is not int or max_length < 2:
        raise ValueError("Maximum length must be an integer >=2")
    prompt, response = list(prompt_ids), list(response_ids)
    if not prompt or not response or any(type(x) is not int or x < 0 for x in prompt+response):
        raise ValueError("Prompt/response require nonempty nonnegative integer token IDs")
    if response[-1] != eos_token_id:
        response.append(eos_token_id)
    ids = prompt + response
    if len(ids) > max_length:
        raise ValueError("Overlength SFT example; record exclusion before training")
    return dict(input_ids=ids, attention_mask=[1]*len(ids), labels=[-100]*len(prompt)+response)


def tokenize_pairs(rows, tokenizer, *, max_length):
    """Encode exact segments with a supplied tokenizer; return examples and exclusions.

    Tokenizer construction/model access belongs on cloud. This adapter itself
    imports no libraries. Records overlength source indices without truncation;
    malformed token IDs or missing EOS fail. Returned digest covers actual IDs,
    labels and source order, so recovery can detect changed tokenizer behavior.
    """
    if type(max_length) is not int or max_length < 2:
        raise ValueError("Maximum length must be an integer >=2")
    kept, excluded = [], []
    for row in rows:
        prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)
        response = tokenizer.encode(row["response"], add_special_tokens=False)
        # Validate IDs and EOS even for rows that will be excluded for length.
        example = response_example(prompt, response, eos_token_id=tokenizer.eos_token_id,
                                   max_length=max(max_length, len(prompt)+len(response)+1))
        if len(example["input_ids"]) > max_length:
            excluded.append(dict(source_index=row["source_index"], tokens=len(example["input_ids"])))
            continue
        kept.append(dict(source_index=row["source_index"], **example))
    raw = json.dumps(kept, sort_keys=True, separators=(",", ":")).encode()
    return kept, dict(kept=len(kept), excluded=excluded,
                     tokens_sha256=hashlib.sha256(raw).hexdigest())


class RawSFTDataset:
    """Thin text dataset for verl's native no-padding SFT collator/engine.

    The default multi-turn dataset adds chat-template semantics. This adapter
    preserves exact Part 5 segments and delegates all model/loss/update/checkpoint
    work to verl. Tokenization is cloud-only in production; fake encoders support
    CPU contract tests. Torch is imported only when the trainer requests an item.
    """

    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        """Read hash-verified JSONL, encode/mask exact pairs and record exclusions.

        Accepts native verl dataset-constructor keywords (parquet_files names the
        generic input argument; these inputs are JSONL). Rejects multimodal data,
        changed bytes, unsupported padding/truncation and too few usable examples.
        Trims a recorded tail to complete global batches, preventing native
        DistributedSampler/DataLoader drop_last from silently losing held-out rows.
        Writes source/token/exclusion metadata only when report_dir is configured.
        """
        if processor is not None or config.get("pad_mode") != "no_padding" or config.get("truncation") != "error":
            raise ValueError("Raw SFT requires text-only, no_padding, truncation=error")
        paths = [parquet_files] if isinstance(parquet_files, (str, Path)) else list(parquet_files)
        if len(paths) != 1 or type(max_samples) is not int or max_samples == 0 or max_samples < -1:
            raise ValueError("Use one prepared split and -1 or a positive sample limit")
        path = Path(paths[0])
        if path.is_symlink() or not path.is_file():
            raise ValueError("Prepared JSONL file required")
        path = path.resolve()
        options = config.get("part7", {})
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if options.get("file_hashes", {}).get(str(path)) != digest:
            raise ValueError("Native SFT split differs from prepared file hash")
        rows = [json.loads(line) for line in raw.splitlines()]
        if not rows or any(not isinstance(row, dict) or type(row.get("source_index")) is not int or
            row["source_index"] < 0 or any(not isinstance(row.get(key),str) or not row[key].strip()
            for key in ("prompt","response")) for row in rows):
            raise ValueError("Invalid prepared SFT pair")
        if max_samples > 0:
            rows = rows[:max_samples]
        self.examples, report = tokenize_pairs(rows, tokenizer, max_length=config.get("max_length", 2048))
        batch_size = config.get("train_batch_size", 4)
        minimum = options.get("min_examples_per_file", {}).get(path.name, batch_size)
        if type(batch_size) is not int or batch_size < 1 or type(minimum) is not int or minimum < 1:
            raise ValueError("Positive global batch and minimum usable counts required")
        usable = len(self.examples)//batch_size*batch_size
        report["batch_tail_source_indices"] = [row["source_index"] for row in self.examples[usable:]]
        self.examples = self.examples[:usable]
        self.loss_masks = [[int(value != -100) for value in row["labels"]] for row in self.examples]
        self.report = dict(report, kept_for_native_training=usable, source_sha256=digest,
            source_indices=[row["source_index"] for row in self.examples],
            native_tokens_sha256=hashlib.sha256(json.dumps(self.examples,sort_keys=True).encode()).hexdigest(),
            eos_token_id=tokenizer.eos_token_id, tokenizer_class=type(tokenizer).__name__,
            semantics="separate raw prompt/response encoding; no chat/BOS; response+EOS mask")
        report_dir = options.get("report_dir")
        if report_dir:
            import os
            rank = os.environ.get("RANK", "0")
            if not rank.isdecimal():
                raise ValueError("Invalid distributed rank identity")
            directory = Path(report_dir)
            directory.mkdir(parents=True, exist_ok=True)
            (directory/f"{path.stem}_rank_{rank}.json").write_text(json.dumps(self.report,indent=2)+"\n")
        if usable < minimum:
            raise ValueError(f"Too few usable SFT pairs: {usable}, required {minimum}; see exclusion report")

    def __len__(self):
        """Return complete-batch usable pair count for the native distributed sampler."""
        return len(self.examples)

    def __getitem__(self, index):
        """Return unpadded IDs/positions/target mask tensors expected by native verl.

        Input is a sampler index. Imports Torch on the executing trainer process;
        no model/tokenizer is constructed and the mask is not pre-shifted (native
        verl shifts it once when matching next-token log probabilities).
        """
        import torch
        row = self.examples[index]
        return dict(input_ids=torch.tensor(row["input_ids"],dtype=torch.long),
            position_ids=torch.arange(len(row["input_ids"]),dtype=torch.long),
            loss_mask=torch.tensor(self.loss_masks[index],dtype=torch.long))
