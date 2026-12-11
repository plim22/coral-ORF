"""Matched-arm training with span-normalized updates and resumable selection."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from . import _track
from .config import CorpusPaths, MODEL
from .data import Corpus, to_device
from .losses import span_losses
from .model import Encoder


def update(model, optimizer, microbatches, dispersion, amplitude_weight):
    """Apply one optimizer step using the total span count over all microbatches."""
    optimizer.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    nspan = 0
    loss_sum = 0.0
    for batch in microbatches:
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            heads = model(batch)
        loss, terms = span_losses(heads, batch, dispersion, amplitude_weight)
        (loss / 256).backward()
        loss_sum += loss.detach().item()
        nspan += len(terms)
    if not nspan or not math.isfinite(loss_sum):
        raise ValueError("No supervised spans or nonfinite effective-batch loss")
    for weight in model.parameters():
        if weight.grad is not None:
            weight.grad.mul_(256 / nspan)
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), MODEL["gradient_clip"], error_if_nonfinite=True
    )
    optimizer.step()
    return loss_sum / nspan


@torch.inference_mode()
def selection_loss(model, corpus, rows, arm, dispersion, amplitude):
    """Give equal weight to 5′UTR and shifted-overlap mean decoder losses."""
    scores = {"utr5": [], "shifted": []}
    model.eval()
    for row in rows.itertuples():
        if row.region not in scores:
            continue
        mask = np.zeros(corpus.length[row.tx], dtype=np.uint8)
        mask[row.a : row.b] = 1
        tile = corpus.tile(
            row.gsm, row.tx, row.left, row.seed, row.d, arm, mask=mask, corrupt=False
        )
        tile["span"] = (tile["mask"] & tile["owned"] & tile["mapped"]).astype(np.int64)
        if not tile["span"].any():
            raise ValueError("Selection route has no supervised bases")
        batch = to_device([tile], next(model.parameters()).device)
        loss, parts = span_losses(
            model(batch), batch, dispersion, amplitude, region_weighted=False
        )
        scores[row.region].append(loss.item() / len(parts))
    if not all(scores.values()):
        raise ValueError("Selection requires both utr5 and shifted routes")
    score = float(np.mean([np.mean(values) for values in scores.values()]))
    if not math.isfinite(score):
        raise ValueError("Nonfinite selection score")
    model.train()
    return score


def atomic_save(path, state):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def training_inputs(paths, libraries, schedule, selection):
    """Fingerprint the prepared corpus, schedule and executable objective for replay."""
    package = Path(__file__).parent
    inputs = {
        "schedule": schedule,
        "selection": selection,
        "projection": Path(_track.__file__),
    }
    for name in (
        "model.py",
        "losses.py",
        "data.py",
        "config.py",
        "regions.py",
        "train.py",
        "configs/model.json",
        "configs/sampling.json",
    ):
        inputs[name] = package / name
    for name in ("transcripts.tsv", "sequence.u8", "host.u8", "mappable.u8"):
        inputs["reference/" + name] = paths.reference / name
    for library in sorted(libraries):
        for name in (
            "classes.npy",
            "pointers.npy",
            "kernels.npy",
            "host_mass.npy",
            "measurement.json",
        ):
            inputs[f"tracks/{library}/{name}"] = paths.tracks / library / name
    return {name: file_digest(path) for name, path in inputs.items()}


def read_table(path):
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t")


def fit(args):
    paths = CorpusPaths(args.reference, args.tracks)
    draws = read_table(args.schedule)
    selection = read_table(args.selection)
    if "split" in selection:
        selection = selection[selection.split == "select"]
    if "split" in draws and not draws.split.eq("train").all():
        raise ValueError("Training schedule contains rows outside the training split")
    if len(draws) < args.steps * args.batch:
        raise ValueError(
            "The schedule must supply a full effective batch for every update"
        )
    corpus = Corpus(paths)
    signature = dict(
        files=training_inputs(
            paths, set(draws.gsm) | set(selection.gsm), args.schedule, args.selection
        ),
        run={k: v for k, v in vars(args).items() if not isinstance(v, Path)},
        torch=str(torch.__version__),
    )
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cuda.matmul.allow_tf32 = False
    model = Encoder().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=MODEL["lr"],
        weight_decay=MODEL["weight_decay"],
        fused=device.type == "cuda",
    )
    checkpoint = args.output / "resume.pt"
    start, best, best_step = 0, math.inf, 0
    best_weights = None
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["inputs"] != signature:
            raise ValueError("Resume inputs differ from checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
        start, best, best_step, best_weights = (
            saved[k] for k in ("step", "best", "best_step", "best_weights")
        )
    for step in range(start + 1, args.steps + 1):
        offset = (step - 1) * args.batch

        def batches():
            for idx in range(offset, offset + args.batch, args.microbatch):
                rows = draws.iloc[idx : idx + args.microbatch]
                yield to_device(
                    [
                        corpus.tile(r.gsm, r.tx, r.left, r.seed, r.d, args.arm)
                        for r in rows.itertuples()
                    ],
                    device,
                )

        warmup = min(MODEL["warmup"], args.steps)
        progress = max(0, step - warmup) / max(1, args.steps - warmup)
        lr = MODEL["min_lr"] + 0.5 * (MODEL["lr"] - MODEL["min_lr"]) * (
            1 + math.cos(math.pi * progress)
        )
        optimizer.param_groups[0]["lr"] = lr * min(1, step / warmup)
        loss = update(
            model, optimizer, batches(), args.dispersion, args.amplitude_weight
        )
        if step % args.validate_every == 0 or step == args.steps:
            score = selection_loss(
                model,
                corpus,
                selection,
                args.arm,
                args.dispersion,
                args.amplitude_weight,
            )
            if score < best:
                best, best_step = score, step
                best_weights = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            print(
                json.dumps(dict(step=step, train_loss=loss, selection_loss=score)),
                flush=True,
            )
        if step % args.save_every == 0 or step == args.steps:
            atomic_save(
                checkpoint,
                dict(
                    step=step,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    best=best,
                    best_step=best_step,
                    best_weights=best_weights,
                    inputs=signature,
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=(
                        torch.cuda.get_rng_state() if device.type == "cuda" else None
                    ),
                ),
            )
    atomic_save(
        args.output / "selected.pt",
        dict(weights=best_weights, step=best_step, score=best),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "tracks", "schedule", "selection", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--arm", choices=("intact", "sequence", "shuffle"), default="intact")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for name, default in (
        ("steps", MODEL["steps"]),
        ("seed", MODEL["seed"]),
        ("batch", MODEL["batch"]),
        ("microbatch", MODEL["microbatch"]),
        ("validate-every", MODEL["validate_every"]),
        ("save-every", MODEL["save_every"]),
    ):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--dispersion", type=float, required=True)
    p.add_argument("--amplitude-weight", type=float, required=True)
    args = p.parse_args(argv)
    if (
        min(
            args.steps,
            args.batch,
            args.microbatch,
            args.save_every,
            args.validate_every,
        )
        < 1
        or args.batch % args.microbatch
    ):
        p.error(
            "Use positive step counts and a microbatch size dividing the effective batch"
        )
    if not (
        math.isfinite(args.dispersion)
        and args.dispersion > 0
        and math.isfinite(args.amplitude_weight)
        and args.amplitude_weight > 0
    ):
        p.error("Use finite positive loss parameters")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args)
