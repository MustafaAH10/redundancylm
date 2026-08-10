"""Publish trained RedundancyLM sampler checkpoints as private HF LoRA adapters."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Sequence

from dotenv import load_dotenv


ROLE_DEFAULT_NAMES = {
    "redundancy": "redundancylm-redundancy-writer",
    "decoder": "redundancylm-decoder",
}


def checkpoint_for_role(state: dict[str, object], role: str) -> str:
    key = f"{role}_sampler_checkpoint"
    value = state.get(key)
    if not isinstance(value, str) or not value.startswith("tinker://"):
        raise ValueError(
            f"{key} is missing. Finish a run with the current training code "
            "to create exportable sampler weights."
        )
    return value


def repo_for_role(args: argparse.Namespace, role: str) -> str:
    explicit = getattr(args, f"{role}_repo")
    if explicit:
        return explicit
    if not args.namespace:
        raise ValueError(
            f"provide --namespace or --{role}-repo for the {role} adapter"
        )
    return f"{args.namespace}/{ROLE_DEFAULT_NAMES[role]}"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="artifacts/run_state.json")
    parser.add_argument(
        "--role", choices=["redundancy", "decoder", "both"], default="both"
    )
    parser.add_argument(
        "--namespace",
        help="Hugging Face username or organization used for default repo names",
    )
    parser.add_argument("--redundancy-repo")
    parser.add_argument("--decoder-repo")
    parser.add_argument(
        "--public",
        action="store_true",
        help="publish publicly; repositories are private by default",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    load_dotenv()
    if not args.dry_run and not os.getenv("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is required for Hugging Face publishing")
    if not args.dry_run and not os.getenv("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is required to download the checkpoint")
    tinker_cli = shutil.which("tinker")
    if tinker_cli is None:
        raise RuntimeError("the tinker CLI is unavailable; run `uv sync`")

    state_path = Path(args.state)
    if not state_path.exists():
        raise FileNotFoundError(
            f"{state_path} does not exist; train or smoke-test RedundancyLM first"
        )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    roles = ["redundancy", "decoder"] if args.role == "both" else [args.role]
    commands: list[list[str]] = []
    for role in roles:
        checkpoint = checkpoint_for_role(state, role)
        repo = repo_for_role(args, role)
        command = [
            tinker_cli,
            "checkpoint",
            "push-hf",
            checkpoint,
            "--repo",
            repo,
            "--commit-message",
            f"Upload RedundancyLM {role} LoRA from step {state['global_step']}",
        ]
        if args.public:
            command.append("--public")
        commands.append(command)

    if args.dry_run:
        for command in commands:
            print(" ".join(command))
        return
    for role, command in zip(roles, commands, strict=True):
        visibility = "public" if args.public else "private"
        print(f"Publishing {role} adapter ({visibility})...")
        subprocess.run(command, check=True)
    print("Hugging Face upload complete.")


if __name__ == "__main__":
    main()
