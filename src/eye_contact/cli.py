"""Command line interface: correct, serve, backends, demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import AppConfig, DEFAULT_CONFIG_MAPPING
from .contracts import (
    ContractError,
    EyeContactError,
    TargetPoint,
)
from .pipeline import Pipeline
from .registry import BackendRegistry


def _load_config(path: str | None) -> AppConfig:
    if path is not None:
        return AppConfig.from_file(path)
    candidate = Path(__file__).resolve().parents[2] / "configs" / "default.toml"
    if candidate.is_file():
        return AppConfig.from_file(candidate)
    # Never auto-load configuration (and executable backend factories) from
    # an untrusted current working directory. Installed users must pass
    # --config explicitly; without it the safe built-in defaults apply.
    return AppConfig.from_mapping(DEFAULT_CONFIG_MAPPING)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eye-contact",
        description="Lightweight eye-contact correction framework with pluggable backends.",
    )
    parser.add_argument("--version", action="version", version=f"eye-contact {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    correct = subparsers.add_parser("correct", help="correct one image file")
    correct.add_argument("--input", "-i", required=True, help="input image path")
    correct.add_argument("--output", "-o", required=True, help="output PNG path")
    correct.add_argument("--strength", type=float, default=None, help="strength in [0, 1]")
    correct.add_argument("--target-x", type=float, default=None, help="normalized target x in [0, 1]")
    correct.add_argument("--target-y", type=float, default=None, help="normalized target y in [0, 1]")
    correct.add_argument("--config", default=None, help="TOML config path")
    correct.add_argument("--backend", default=None, help="backend name from config")

    serve = subparsers.add_parser("serve", help="run the local HTTP service")
    serve.add_argument("--config", default=None, help="TOML config path")
    serve.add_argument("--backend", default=None, help="backend name from config")
    serve.add_argument("--host", default=None, help="bind host (default from config)")
    serve.add_argument("--port", type=int, default=None, help="bind port (default from config)")

    backends = subparsers.add_parser("backends", help="list configured backends")
    backends.add_argument("--config", default=None, help="TOML config path")

    demo = subparsers.add_parser("demo", help="write a synthetic portrait for local demos")
    demo.add_argument("--output", "-o", required=True, help="output PNG path")
    demo.add_argument("--gaze-offset", type=int, default=-10, help="horizontal iris offset in pixels")
    demo.add_argument("--width", type=int, default=320)
    demo.add_argument("--height", type=int, default=400)

    return parser


def _cmd_correct(args: argparse.Namespace) -> int:
    if (args.target_x is None) != (args.target_y is None):
        raise ContractError("--target-x and --target-y must be provided together")
    config = _load_config(args.config)
    if args.backend is not None:
        config = config.with_backend(args.backend)
    target = None
    if args.target_x is not None and args.target_y is not None:
        target = TargetPoint(args.target_x, args.target_y)
    backend = BackendRegistry(config).create()
    try:
        pipeline = Pipeline(backend, default_strength=config.default_strength)
        input_path = Path(args.input)
        data = input_path.read_bytes()
        output_bytes, result = pipeline.run_bytes(
            data, strength=args.strength, target=target
        )
    finally:
        backend.close()
    output_path = Path(args.output)
    if output_path.parent != Path(""):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(output_bytes)
    summary = {
        "status": result.status,
        "reason": result.reason,
        "backend": config.backend,
        "width": result.frame.width,
        "height": result.frame.height,
        "confidence": result.confidence,
        "output": str(output_path),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .service import run_server

    config = _load_config(args.config)
    if args.backend is not None:
        config = config.with_backend(args.backend)
    run_server(config, host=args.host, port=args.port)
    return 0


def _cmd_backends(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    payload = [
        {
            "name": name,
            "factory": config.backends[name].factory,
            "default": name == config.backend,
            "extra_sys_path": list(config.backends[name].extra_sys_path),
        }
        for name in sorted(config.backends)
    ]
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from .demo import make_synthetic_portrait
    from .io import encode_png

    frame = make_synthetic_portrait(
        width=args.width, height=args.height, gaze_offset=args.gaze_offset
    )
    output_path = Path(args.output)
    if output_path.parent != Path(""):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(encode_png(frame))
    print(
        json.dumps(
            {
                "output": str(output_path),
                "width": frame.width,
                "height": frame.height,
                "gaze_offset": args.gaze_offset,
            },
            ensure_ascii=False,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "correct":
            return _cmd_correct(args)
        if args.command == "serve":
            return _cmd_serve(args)
        if args.command == "backends":
            return _cmd_backends(args)
        if args.command == "demo":
            return _cmd_demo(args)
        parser.error(f"unknown command: {args.command}")
    except EyeContactError as exc:
        print(f"eye-contact: error: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"eye-contact: error: {exc}", file=sys.stderr)
        return 2
    return 2
