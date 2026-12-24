"""CLI entry point for ``python -m tools.gaze_train``.

No subcommand only prints help. ``--help``, ``prepare`` and importing the
package never import torch. ``train`` (including ``--resume``) requires the
exact CLI flag ``--confirm-train``; configuration/environment cannot sign it.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable

from . import GazeTrainError, load_config

TrainHandler = Callable[[argparse.Namespace, dict[str, Any]], int]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.gaze_train",
        description=(
            "gated-repair-v2 离线数据/训练/评测工具；只允许 Intel xpu:N，"
            "不联网、不回退 CPU，默认不训练任何模型。"
        ),
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", metavar="command")

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--config",
            default=None,
            help="显式 TOML 配置文件路径（替换内置 defaults.toml）",
        )

    probe = subparsers.add_parser(
        "probe", allow_abbrev=False, help="校验本机 Intel XPU 并做同步已知计算"
    )
    add_common(probe)
    probe.add_argument("--device", default=None, help="设备规格，仅接受 xpu:N（默认 xpu:0）")

    prepare = subparsers.add_parser(
        "prepare", allow_abbrev=False, help="生成自绘合成配对或校验导入已授权真人对"
    )
    add_common(prepare)
    source_group = prepare.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--synthetic", action="store_true", help="生成自绘合成样本")
    source_group.add_argument("--input", default=None, help="本地已授权真人对清单 JSONL")
    prepare.add_argument("--rights", default=None, help="本地权限表 JSON（与 --input 配套）")
    prepare.add_argument("--out", required=True, help="新的输出目录（不覆盖已有目录）")
    prepare.add_argument("--subjects", type=int, default=None, help="合成身份数（默认取配置）")
    prepare.add_argument("--seed", type=int, default=None, help="划分/合成种子（默认取配置）")

    dry_run = subparsers.add_parser(
        "dry-run", allow_abbrev=False, help="XPU 上无更新的小批前向预检"
    )
    add_common(dry_run)
    dry_run.add_argument("--pairs", required=True, help="pairs.jsonl 路径")
    dry_run.add_argument("--device", default=None, help="设备规格，仅接受 xpu:N")

    train = subparsers.add_parser(
        "train", allow_abbrev=False, help="显式确认后在 local/gaze/runs/<run_id>/ 训练"
    )
    add_common(train)
    train.add_argument("--pairs", required=True, help="pairs.jsonl 路径")
    train.add_argument("--run-id", required=True, help="本次运行标识（禁止路径分隔符）")
    train.add_argument(
        "--confirm-train",
        action="store_true",
        help="必须显式传入才会进入反向传播与参数更新（不可由配置或环境变量代签）",
    )
    train.add_argument("--resume", default=None, help="同一运行目录下的本地检查点")
    train.add_argument("--device", default=None, help="设备规格，仅接受 xpu:N")

    evaluate = subparsers.add_parser(
        "evaluate", allow_abbrev=False, help="在冻结 val/test 集对比原图/几何/模型"
    )
    add_common(evaluate)
    evaluate.add_argument("--pairs", required=True, help="pairs.jsonl 路径")
    evaluate.add_argument("--checkpoint", required=True, help="受信任运行目录下的 .pt 检查点")
    evaluate.add_argument(
        "--split",
        default="test",
        choices=("val", "test"),
        help="评测分组（默认冻结的 test）",
    )
    evaluate.add_argument("--device", default=None, help="设备规格，仅接受 xpu:N")
    return parser


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2))


def _device_spec(args: argparse.Namespace, config: dict[str, Any]) -> str:
    return str(args.device) if args.device is not None else str(config["device"])


def _cmd_probe(args: argparse.Namespace, config: dict[str, Any]) -> int:
    from . import device

    spec = _device_spec(args, config)
    device.parse_device_spec(spec)
    torch_module = device.load_torch()
    report = device.probe_device(torch_module, spec)
    _print_json(report)
    return 0


def _cmd_prepare(args: argparse.Namespace, config: dict[str, Any]) -> int:
    from . import pairs

    seed = args.seed if args.seed is not None else int(config["seed"])
    if args.synthetic:
        if args.rights is not None:
            raise GazeTrainError("--rights 只能与 --input 一起使用")
        subjects = (
            args.subjects if args.subjects is not None else int(config["data"]["subjects"])
        )
        summary = pairs.prepare_synthetic(
            args.out, subjects=subjects, seed=seed, config=config
        )
    else:
        if args.rights is None:
            raise GazeTrainError("--input 需要同时提供 --rights 本地权限表")
        if args.subjects is not None:
            raise GazeTrainError("--subjects 仅用于 --synthetic")
        summary = pairs.prepare_local(
            args.input, args.rights, args.out, seed=seed
        )
    _print_json(summary)
    return 0


def _cmd_dry_run(args: argparse.Namespace, config: dict[str, Any]) -> int:
    from . import device, engine

    spec = _device_spec(args, config)
    device.parse_device_spec(spec)
    torch_module = device.load_torch()
    report = engine.run_dry_run(
        args.pairs,
        config,
        spec,
        torch_module=torch_module,
    )
    _print_json(report)
    return 0


def _cmd_train(args: argparse.Namespace, config: dict[str, Any]) -> int:
    if not args.confirm_train:
        raise GazeTrainError("train 必须显式传入精确的 --confirm-train 标志")
    from . import device, engine

    spec = _device_spec(args, config)
    device.parse_device_spec(spec)
    torch_module = device.load_torch()
    summary = engine.run_train(
        args.pairs,
        args.run_id,
        config,
        spec,
        resume=args.resume,
        confirm_train=True,
        torch_module=torch_module,
    )
    _print_json(summary)
    return 0


def _cmd_evaluate(args: argparse.Namespace, config: dict[str, Any]) -> int:
    from . import device, evaluate

    spec = _device_spec(args, config)
    device.parse_device_spec(spec)
    torch_module = device.load_torch()
    report = evaluate.run_evaluate(
        args.pairs,
        args.checkpoint,
        args.split,
        config,
        spec,
        torch_module=torch_module,
    )
    _print_json(report)
    return 0


HANDLERS: dict[str, TrainHandler] = {
    "probe": _cmd_probe,
    "prepare": _cmd_prepare,
    "dry-run": _cmd_dry_run,
    "train": _cmd_train,
    "evaluate": _cmd_evaluate,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    arguments = sys.argv[1:] if argv is None else list(argv)
    if not arguments:
        parser.print_help()
        return 0
    try:
        args = parser.parse_args(arguments)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 1
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "train" and not bool(getattr(args, "confirm_train", False)):
        print(
            "error: train 必须显式传入精确的 --confirm-train 标志；"
            "配置或环境变量不能代签，未初始化设备或运行目录。",
            file=sys.stderr,
        )
        return 1
    try:
        config = load_config(args.config)
        handler = HANDLERS[args.command]
        return handler(args, config)
    except GazeTrainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
