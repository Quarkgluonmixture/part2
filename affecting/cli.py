from __future__ import annotations

import argparse

from .config import load_config
from .evaluator import run_evaluate
from .predict import run_predict
from .trainer import run_train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Protective behavior classification pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train model with LOSO")
    train_parser.add_argument("--config", required=True, help="Path to YAML config")
    train_parser.add_argument("--fold", default="all", help="Subject ID or 'all'")

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate predictions/checkpoints")
    eval_parser.add_argument("--config", required=True, help="Path to YAML config")
    eval_parser.add_argument("--checkpoint", default="auto", help="Run directory, checkpoint file, or 'auto'")

    pred_parser = subparsers.add_parser("predict", help="Run inference on a folder of .mat files")
    pred_parser.add_argument("--config", required=True, help="Path to YAML config")
    pred_parser.add_argument("--input_dir", required=True, help="Directory with .mat files")
    pred_parser.add_argument("--output", required=True, help="Output CSV path")
    pred_parser.add_argument("--checkpoint", default=None, help="Run directory/checkpoint file (default from config)")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.command == "train":
        run_dir = run_train(cfg, fold=args.fold)
        print(f"Training complete. Artifacts saved to: {run_dir}")
        return

    if args.command == "evaluate":
        out_path = run_evaluate(cfg, checkpoint=args.checkpoint)
        print(f"Evaluation complete. Outputs saved to: {out_path}")
        return

    if args.command == "predict":
        out_csv = run_predict(
            cfg,
            input_dir=args.input_dir,
            output_csv=args.output,
            checkpoint=args.checkpoint,
        )
        print(f"Prediction complete. CSV saved to: {out_csv}")
        return

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
