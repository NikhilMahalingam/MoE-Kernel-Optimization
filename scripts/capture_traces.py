import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, SwitchTransformersForConditionalGeneration

from benchmarks.workloads import export_routes

MODEL = "google/switch-base-8"
REVISION = "92fe2d22b024d9937146fe097ba3d3a7ba146e1b"


def capture_layer(layer, name, folder, rows):
    #Save the expert weights once per layer
    for key in ["wi", "wo"]:
        weights = [getattr(expert, key).weight.detach().cpu().numpy() for expert in layer.experts.values()]
        np.save(folder / f"{name}_{key}.npy", np.stack(weights))

    def save_router(module, inputs, output):
        nonlocal ids, weights
        mask, probs, _ = output
        ids = mask.argmax(-1).masked_fill(~mask.bool().any(-1), -1)
        weights = probs

    def save_output(module, inputs, output):
        X = inputs[0].flatten(0, 1).cpu().numpy()
        Y = output[0].flatten(0, 1).cpu().numpy()
        routing = ids.flatten().cpu().numpy().astype(np.int32)
        scores = weights.flatten().cpu().numpy()
        counts = np.bincount(routing[routing >= 0], minlength=len(layer.experts))

        filename = f"{len(rows):06d}_{name}.npz"
        np.savez(folder / filename, X=X, ids=routing, weights=scores, Y=Y)
        rows.append([filename, name, *current, len(X), int((routing < 0).sum()), *counts])

    ids = weights = None
    current = []
    handles = [layer.router.register_forward_hook(save_router), layer.register_forward_hook(save_output)]
    return current, handles


@torch.inference_mode()
def capture(args):
    source = args.model_dir or MODEL
    if args.output.exists():
        raise FileExistsError(f"Choose a new --output directory: {args.output}")
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    model = SwitchTransformersForConditionalGeneration.from_pretrained(source, revision=REVISION)
    model.eval().to(args.device)
    torch.set_float32_matmul_precision("highest")

    #Use full windows so padding never changes the expert counts
    text = args.text.read_text(encoding="utf-8")
    tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    if len(tokens) < args.samples * max(args.lengths):
        raise ValueError("Provide more text or reduce --samples or --lengths")

    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    rows, handles, contexts = [], [], {}
    for side in ["encoder", "decoder"]:
        for index in args.layers:
            layer = getattr(model, side).block[index].layer[-1].mlp
            if not hasattr(layer, "router"):
                raise ValueError(f"Block {index} is dense. Use odd indices from 1 to 11.")
            name = f"{side}_{index}"
            contexts[name], hooks = capture_layer(layer, name, folder, rows)
            handles.extend(hooks)

    for length in args.lengths:
        windows = torch.tensor(tokens[:args.samples * length]).view(args.samples, length)
        for batch in args.batches:
            for start in range(0, args.samples, batch):
                X = windows[start:start + batch].to(args.device)
                for current in contexts.values():
                    current[:] = [start, len(X), length, -1]

                encoded = model.encoder(input_ids=X, use_cache=False)
                token = torch.full_like(X[:, :1], model.config.decoder_start_token_id)
                cache = None
                for step in range(args.steps):
                    for current in contexts.values():
                        current[-1] = step
                    result = model(encoder_outputs=encoded, decoder_input_ids=token, past_key_values=cache, use_cache=True)
                    cache = result.past_key_values
                    token = result.logits[:, -1:].argmax(-1)

    for handle in handles:
        handle.remove()

    metadata = dict(model=MODEL if not args.model_dir else "local", revision=REVISION if not args.model_dir else "local",
                    torch=torch.__version__, transformers=transformers.__version__, device=args.device,
                    text_sha256=hashlib.sha256(text.encode()).hexdigest(), capacity=model.config.expert_capacity,
                    samples=args.samples, batches=args.batches, lengths=args.lengths, steps=args.steps, layers=args.layers)
    if args.model_dir and (args.model_dir / "pytorch_model.bin").exists():
        with (args.model_dir / "pytorch_model.bin").open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
            metadata["weights_sha256"] = digest.hexdigest()
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2))
    with (folder / "manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "layer", "window", "batch", "length", "step", "tokens", "dropped"] +
                        [f"E{i}" for i in range(model.config.num_experts)])
        writer.writerows(rows)
    export_routes(folder)
    print(f"Saved {len(rows)} traces to {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/switch"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--lengths", type=int, nargs="+", default=[32, 128])
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 11])
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    if min(args.samples, args.steps, *args.batches, *args.lengths) < 1:
        parser.error("Samples, steps, batches and lengths must be positive")
    capture(args)
