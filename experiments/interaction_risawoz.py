"""Independent noncommercial RiSAWOZ replication. Reuse the frozen CrossWOZ scoring code."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import torch

from .interaction_behavior import get_encoder
from .interaction_crosswoz import encoded, evaluate, extract


REVISION = "1e2d3be2b25a0540519db1664a172d85ddd62b29"
HASHES = {"source-data.zip": "8f2396b96a5254df06ff7d856f78ff1f5438e1ce7d037e7a7f40152bb6e0c1cd",
          "dataset_split_ids_dict.json": "42bd584281ce71f43cc511a8fc74d886dd1dde818afcf279dd8a1021c6a14437"}
TRAIN = "all_train10000.json"
DEV = "all_dev600.json"
TEST = "all_test600_new.json"


def verify_ids(train, held):
    if (not train or not held or len(set(train)) != len(train) or len(set(held)) != len(held)
            or set(train).intersection(held)):
        raise ValueError("Missing or overlapping dialogue identifiers.")


def adapt(data, ids):
    archive = {}
    for dialog in data:
        messages = []
        for turn in dialog["dialogue"]:
            messages.extend(({"role": "usr", "content": turn["user_utterance"], "dialog_act": turn["user_actions"]},
                             {"role": "sys", "dialog_act": turn["system_actions"]}))
        archive[dialog["dialogue_id"]] = {"messages": messages}
    if len(data) != len(archive) or len(ids) != len(archive) or set(ids) != archive.keys():
        raise ValueError("Unexpected RiSAWOZ split.")
    return extract(archive)


def load(directory, split):
    for name, digest in HASHES.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected file. Check the pinned RiSAWOZ revision.")
    index = json.loads((directory / "dataset_split_ids_dict.json").read_bytes())
    verify_ids(index[TRAIN], index[DEV] + index[TEST])
    evaluate_file = {"dev": DEV, "test": TEST}[split]
    with zipfile.ZipFile(directory / "source-data.zip") as archive:
        return tuple(adapt(json.loads(archive.read("source-data/" + name)), index[name])
                     for name in (TRAIN, evaluate_file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, held = load(args.directory, args.split)
    encoder = get_encoder(args.model_dir, args.device)
    report = evaluate(train, held, encoded(encoder, train, held))
    report.update(encoder=encoder.signature, revision=REVISION, hashes=HASHES, split=args.split,
                  train=train["counts"], held=held["counts"])
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
