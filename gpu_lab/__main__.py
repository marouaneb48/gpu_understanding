"""Try: python -m gpu_lab info | train | sweep | profile."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from .experiments import run_sweep, save_results
from .model import ModelConfig, TinyTransformer
from .profiling import profile_training
from .runtime import choose_device, hardware_info
from .training import make_batch, make_scaler, train_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("info", "train", "sweep", "profile"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=80, help="Toy training updates")
    parser.add_argument("--repeats", type=int, default=7, help="Timed samples per sweep trial")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1:
        parser.error("--steps and --repeats must be positive")
    if args.command == "info":
        print(json.dumps(hardware_info(), indent=2))
        return
    torch.set_num_threads(4)  # Keep tiny CPU operations from oversubscribing cores.
    device = choose_device(args.device)
    print(f"Device: {device}")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "sweep":
        rows = run_sweep(device, repeats=args.repeats)
        path = save_results(rows, args.output / "sweep.json", device, repeats=args.repeats)
        for row in rows:
            if row["status"] == "ok":
                print(f"{row['label']:18} {row['wall_ms']:8.2f} ms  {row['tokens_per_second']:10.0f} tokens/s")
            else:
                print(row["label"], row["status"])
        from .plots import plot_sweep
        plot_sweep(rows).savefig(args.output / "sweep.png", dpi=140)
        print(f"Saved {path} and sweep.png")
    elif args.command == "profile":
        table, has_cuda = profile_training(device, args.output / "training_trace.json")
        print(table)
        print(f"Device event timings available: {has_cuda}. Trace: {args.output / 'training_trace.json'}")
    else:
        torch.manual_seed(42)
        config = ModelConfig(vocab_size=32, width=64, heads=4, attention="sdpa")
        model = TinyTransformer(config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, foreach=False)
        scaler = make_scaler(device, "fp32")
        losses = []
        for step in range(args.steps):
            x, y = make_batch(8, 32, config.vocab_size, device, pattern=True, seed=step)
            loss = train_step(model, optimizer, x, y, scaler=scaler)
            losses.append(loss.item())  # Intentional sync for this learning demonstration.
            if step % 20 == 0 or step == args.steps - 1:
                print(f"update {step + 1:3}: loss {losses[-1]:.4f}")
        torch.save({"config": asdict(config), "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "updates": args.steps,
                    "losses": losses}, args.output / "toy_model.pt")
        print(f"Saved {args.output / 'toy_model.pt'}; this learns a counting rule, not natural language.")


if __name__ == "__main__":
    main()
