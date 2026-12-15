"""Collect one real, fixed response per permitted question. No learner or user state."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from .learning_material import COHORTS, digest, public_questions, save


def collect(model_dir, device, output, *, cohort="initial"):
    from brain.language import PublicLanguage
    provider = PublicLanguage(model_dir, device)
    questions = public_questions(cohort)
    responses = {}
    if output.exists():
        raise ValueError("Choose a new output file.")
    for key, question in questions.items():
        start = perf_counter()
        answer = provider(question)
        if not answer:
            raise ValueError(f"Empty response at {key}")
        responses[key] = {"question": digest(question.encode()), "answer": answer,
                          "elapsed_ms": round((perf_counter() - start) * 1000, 3)}
        if len(responses) % 10 == 0:
            print(f"Generated {len(responses)}/{len(questions)}", flush=True)
    report = {"cohort": cohort, "signature": provider.signature, "prompt": digest(PublicLanguage.instruction.encode()),
              "responses": responses}
    save(output, report)
    print(json.dumps({"signature": provider.signature, "answers": len(responses), "sha256": digest(output.read_bytes())}))


def load(path, cohort="initial"):
    report = json.loads(Path(path).read_bytes())
    questions = public_questions(cohort)
    if (report.get("cohort", "initial") != cohort or not report["signature"] or set(report["responses"]) != set(questions)
            or not all(item["question"] == digest(questions[k].encode())
                       and isinstance(item["answer"], str) and item["answer"].strip()
                       for k, item in report["responses"].items())):
        raise ValueError("Source questions or responses do not match the sealed cases.")
    return report


def source_digest(report):
    """Freeze actual answers independently from machine-dependent generation latency."""
    values = {key: (row["question"], row["answer"]) for key, row in report["responses"].items()}
    return digest(json.dumps([report["signature"], report["prompt"], values],
                             sort_keys=True, ensure_ascii=False).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--cohort", choices=[k for k in COHORTS if k != "supplement"], default="initial")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    collect(args.model_dir, args.device, args.out, cohort=args.cohort)
