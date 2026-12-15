"""Cold, question-only generation. No access to a reader, ledger, training set or oracle."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import GenerationConfig

from brain.backbone import FrozenBackbone
from brain.console import configure_output
from .language_panel import text_loss
from .native_matrix import fingerprints, installed, load_matrix, prompt_ids


@torch.inference_mode()
def generate(encoder, questions):
    tokenizer = encoder.tokenizer
    eos = encoder.model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    config = GenerationConfig(max_new_tokens=24, do_sample=False, num_beams=1,
                              repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id,
                              eos_token_id=eos, bos_token_id=tokenizer.bos_token_id)
    rows = []
    for start in range(0, len(questions), 8):
        prompts = [torch.tensor(prompt_ids(tokenizer, q)) for q in questions[start:start+8]]
        tokens = pad_sequence(prompts, batch_first=True, padding_side="left",
                              padding_value=tokenizer.pad_token_id).to(encoder.device)
        mask = pad_sequence([torch.ones_like(p) for p in prompts], batch_first=True,
                            padding_side="left").to(encoder.device)
        output = encoder.model.generate(input_ids=tokens, attention_mask=mask, generation_config=config,
                                        use_model_defaults=False)
        for ids in output[:, tokens.shape[1]:].tolist():
            end = next((i for i, token in enumerate(ids) if token in stops), None)
            rows.append({"tokens": ids, "text": tokenizer.decode(ids[:end]), "ended": end is not None})
    return rows


def compare_many(encoder, questions, weights, *, extra=0):
    if not questions or not all(isinstance(q, str) and q.strip() for q in questions):
        raise ValueError("Inference expects only nonempty question strings")
    if not 0 <= extra < len(questions):
        raise ValueError("Invalid number of supplementary prompts")

    def read():
        # Keep the memory prompts in exactly their original batches.
        count = len(questions) - extra
        rows = generate(encoder, questions[:count])
        nll = encoder.language_loss()
        panel = text_loss(encoder) if extra else None
        if extra:
            rows.extend(generate(encoder, questions[count:]))
        return rows, nll, panel

    before = fingerprints(encoder.model)
    baseline, original_nll, panel = read()
    results = []
    for weight in weights:
        with installed(encoder.model, weight):
            candidate, updated_nll, updated_panel = read()
        restored, rollback_nll, restored_panel = read()
        if ((restored, rollback_nll, restored_panel) != (baseline, original_nll, panel)
                or fingerprints(encoder.model) != before):
            raise AssertionError("Restored model differs from the original")
        for row in candidate:
            del row["tokens"]
        result = {"pid": os.getpid(), "original": baseline, "candidate": candidate,
                  "original_nll": original_nll, "candidate_nll": updated_nll, "restored_nll": rollback_nll,
                  "nll_drift": abs(updated_nll - original_nll), "restored_sequences": len(restored)}
        if extra:
            result.update(original_panel_nll=panel, candidate_panel_nll=updated_panel,
                          panel_drift=abs(updated_panel - panel))
        results.append(result)
    for row in baseline:
        del row["tokens"]
    return results


def compare(encoder, questions, weight):
    return compare_many(encoder, questions, [weight])[0]


def main():
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), required=True)
    parser.add_argument("--matrix", type=Path, action="append", required=True)
    parser.add_argument("--edition", type=json.loads, action="append", required=True)
    parser.add_argument("--extra", type=int, default=0)
    parser.add_argument("--identity", required=True)
    args = parser.parse_args()
    if any(set(path.parent.iterdir()) != {path} for path in args.matrix):
        raise ValueError("The evaluation directory must contain only this round's matrix")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    encoder = FrozenBackbone(args.model_dir, args.device)
    weights = (load_matrix(path, edition, args.identity, encoder.signature)
               for path, edition in zip(args.matrix, args.edition, strict=True))
    results = compare_many(encoder, json.load(sys.stdin), weights, extra=args.extra)
    result = results[0] if len(results) == 1 else results
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
