"""Intel GPU (PyTorch XPU) guard shared by probe, dry-run, train and evaluate.

Only ``xpu:N`` specifications are accepted. There is no CPU/CUDA fallback:
any missing wheel, CPU build, unavailable device, wrong index, non-Intel
device or tensor/device mismatch aborts with an actionable error.
"""

from __future__ import annotations

import platform
import re
from dataclasses import dataclass
from typing import Any

from . import GazeTrainError

DEVICE_SPEC_RE = re.compile(r"xpu:(0|[1-9][0-9]*)")
INTEL_NAME_RE = re.compile(r"(?i)(?<![A-Za-z0-9])(intel|arc)(?![A-Za-z0-9])")


class DeviceError(GazeTrainError, RuntimeError):
    """Raised when the requested XPU training device cannot be used."""


@dataclass(frozen=True)
class DeviceSelection:
    spec: str
    index: int
    device: Any
    name: str
    torch_version: str
    xpu_build: str
    device_count: int


def troubleshooting() -> str:
    return (
        "排查顺序：1) 确认正在使用独立训练环境的解释器与 XPU wheel"
        "（tools/gaze_train/requirements-xpu.txt）；"
        "2) 检查 Intel GPU 驱动要求；"
        "3) 核对设备索引 xpu:N 与失败算子；"
        "4) 显存不足时先手动把批量 8→4→2，仍失败保留诊断。"
        "禁止改用 CPU/CUDA 或重试 CPU。"
    )


def parse_device_spec(spec: Any) -> int:
    """Validate an exact ``xpu:N`` string and return its integer index."""
    if not isinstance(spec, str) or not DEVICE_SPEC_RE.fullmatch(spec):
        raise DeviceError(
            f"非法设备 {spec!r}：只接受 xpu:N（例如 xpu:0），默认 xpu:0；"
            "不接受 cpu、cuda、缩写或负数，且不会回退到其他设备。"
        )
    return int(spec.split(":", 1)[1])


def load_torch() -> Any:
    """Import torch lazily and wrap missing/broken installations."""
    try:
        import torch  # noqa: PLC0415 - intentionally lazy so prepare/help stay torch-free
    except Exception as exc:  # noqa: BLE001 - surface any import failure as diagnostic
        raise DeviceError(
            f"无法导入 torch（{type(exc).__name__}: {exc}）。"
            "请按 docs/training.md 在独立 Python 3.11 环境安装 "
            "tools/gaze_train/requirements-xpu.txt 固定的 torch==2.11.0+xpu；"
            "本工具不会联网自动安装，也不会回退到 CPU。"
        ) from exc
    return torch


def _call_xpu(torch_module: Any, method: str, *args: Any) -> Any:
    xpu = getattr(torch_module, "xpu", None)
    if xpu is None or not hasattr(xpu, method):
        raise DeviceError(
            f"torch 构建缺少 torch.xpu.{method}（torch={getattr(torch_module, '__version__', '?')}），"
            "这不是可用的 XPU 构建。请安装 requirements-xpu.txt 中的 torch==2.11.0+xpu。"
        )
    try:
        return getattr(xpu, method)(*args)
    except DeviceError:
        raise
    except Exception as exc:  # noqa: BLE001 - translate backend failure with diagnostics
        raise DeviceError(
            f"调用 torch.xpu.{method} 失败（{type(exc).__name__}: {exc}）。" + troubleshooting()
        ) from exc


def check_xpu(torch_module: Any, spec: str) -> DeviceSelection:
    """Validate that ``spec`` names an available, selectable Intel XPU device."""
    index = parse_device_spec(spec)
    version = getattr(torch_module, "version", None)
    xpu_build = getattr(version, "xpu", None)
    torch_version = str(getattr(torch_module, "__version__", "unknown"))
    if not xpu_build:
        raise DeviceError(
            f"当前 torch 不是 XPU 构建（torch={torch_version}, torch.version.xpu={xpu_build!r}）。"
            "请使用独立环境安装 tools/gaze_train/requirements-xpu.txt 固定的 "
            "torch==2.11.0+xpu；本工具禁止 CPU/CUDA 回退。"
        )
    if getattr(torch_module, "xpu", None) is None:
        raise DeviceError(
            f"torch={torch_version} 缺少 torch.xpu 模块，无法使用 Intel GPU。" + troubleshooting()
        )
    available = _call_xpu(torch_module, "is_available")
    if not available:
        raise DeviceError(
            f"torch.xpu.is_available() 为 False（设备请求 {spec}）。"
            "请检查 Intel GPU 驱动、独立 XPU 环境与设备索引；" + troubleshooting()
        )
    count = _call_xpu(torch_module, "device_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise DeviceError(
            f"torch.xpu.device_count()={count!r}，没有可用的 Intel XPU 设备。" + troubleshooting()
        )
    if index >= count:
        raise DeviceError(
            f"设备索引越界：请求 {spec}，但 torch.xpu.device_count()={count}，"
            f"有效范围 xpu:0..xpu:{count - 1}。"
        )
    name = _call_xpu(torch_module, "get_device_name", index)
    if not isinstance(name, str) or not name.strip():
        props = None
        if hasattr(getattr(torch_module, "xpu", None), "get_device_properties"):
            try:
                props = torch_module.xpu.get_device_properties(index)
            except Exception:  # noqa: BLE001 - name check below reports the failure
                props = None
        name = str(getattr(props, "name", "") or "")
    if not isinstance(name, str) or not name.strip():
        raise DeviceError(f"无法读取 {spec} 的设备名称，拒绝在未知设备上训练。")
    if not INTEL_NAME_RE.search(name):
        raise DeviceError(
            f"选中的设备 {spec} 名称为 {name!r}，不是可确认的 Intel GPU；拒绝继续。"
        )
    try:
        device = torch_module.device(spec)
    except Exception as exc:  # noqa: BLE001 - wrap torch.device validation
        raise DeviceError(f"torch 无法解析设备 {spec}: {exc}") from exc
    if getattr(device, "type", None) != "xpu" or getattr(device, "index", None) != index:
        raise DeviceError(
            f"设备解析不一致：请求 {spec}，torch.device 得到 {device!r}；拒绝继续。"
        )
    return DeviceSelection(
        spec=spec,
        index=index,
        device=device,
        name=name.strip(),
        torch_version=torch_version,
        xpu_build=str(xpu_build),
        device_count=count,
    )


def _expected_device_parts(device: Any) -> tuple[str | None, int | None, str]:
    if isinstance(device, str):
        return "xpu", parse_device_spec(device), device
    return (
        getattr(device, "type", None),
        getattr(device, "index", None),
        repr(device),
    )


def assert_tensor_on_device(
    torch_module: Any, tensor: Any, device: Any, what: str
) -> None:
    """Raise DeviceError unless ``tensor`` lives on the selected XPU device."""
    expected_type, expected_index, expected_repr = _expected_device_parts(device)
    if expected_type != "xpu" or expected_index is None:
        raise DeviceError(
            f"期望设备必须是具体的 xpu:N，得到 {expected_repr!r}；拒绝继续。"
        )
    actual = getattr(tensor, "device", None)
    actual_type = getattr(actual, "type", None)
    actual_index = getattr(actual, "index", None)
    if actual_type != "xpu" or actual_index != expected_index:
        raise DeviceError(
            f"{what} 位于 {actual!r}，与所选训练设备 xpu:{expected_index} 不一致；"
            "禁止把网络、损失、标签或更新放到 CPU/其他设备。"
        )


def assert_model_on_device(
    torch_module: Any,
    model: Any,
    device: Any,
    what: str = "模型",
    *,
    require_parameters: bool = True,
) -> int:
    """Check every parameter/buffer of ``model`` and return the tensor count."""
    count = 0
    for name, parameter in model.named_parameters():
        assert_tensor_on_device(torch_module, parameter, device, f"{what}参数 {name}")
        count += 1
    for name, buffer in model.named_buffers():
        assert_tensor_on_device(torch_module, buffer, device, f"{what}缓冲 {name}")
        count += 1
    if require_parameters and count == 0:
        raise DeviceError(f"{what}没有任何参数或缓冲，无法确认设备。")
    return count


def assert_optimizer_on_device(
    torch_module: Any,
    optimizer: Any,
    device: Any,
    *,
    require_state: bool = False,
) -> int:
    """Check optimizer state/momentum tensors live on the selected XPU.

    AdamW without ``capturable``/``fused`` keeps its 0-dimensional ``step``
    bookkeeping tensor on CPU. That single scalar counter is allowed (and its
    finiteness is checked), while momentum tensors must stay on the XPU.
    """
    count = 0
    xpu_count = 0
    for group_index, group in enumerate(optimizer.state.values()):
        for key, value in group.items():
            is_tensor = getattr(torch_module, "is_tensor", None)
            if callable(is_tensor):
                if not is_tensor(value):
                    continue
            elif not hasattr(value, "device"):
                continue
            actual = getattr(value, "device", None)
            actual_type = getattr(actual, "type", None)
            if key == "step" and _is_scalar_tensor(torch_module, value) and actual_type == "cpu":
                _assert_tensor_finite(torch_module, value, f"优化器状态[{group_index}].{key}")
                count += 1
                continue
            assert_tensor_on_device(
                torch_module,
                value,
                device,
                f"优化器状态[{group_index}].{key}",
            )
            xpu_count += 1
            count += 1
    if require_state and xpu_count == 0:
        raise DeviceError("优化器在更新后没有任何位于 XPU 的状态张量，无法确认其位于 XPU。")
    return count


def _is_scalar_tensor(torch_module: Any, value: Any) -> bool:
    ndim = getattr(value, "ndim", None)
    if isinstance(ndim, int):
        return ndim == 0
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            return len(shape) == 0
        except TypeError:
            return False
    return False


def _assert_tensor_finite(torch_module: Any, value: Any, what: str) -> None:
    isfinite = getattr(torch_module, "isfinite", None)
    if not callable(isfinite):
        return
    try:
        finite = isfinite(value)
        all_method = getattr(finite, "all", None)
        if callable(all_method):
            finite = all_method()
        is_finite = bool(finite.item())
    except Exception as exc:  # noqa: BLE001 - surface diagnostic device failure
        raise DeviceError(
            f"无法检查 {what} 的有限性（{type(exc).__name__}: {exc}）。"
            + troubleshooting()
        ) from exc
    if not is_finite:
        raise DeviceError(f"{what} 出现非有限值，拒绝继续。")


def check_operator_fallback_warnings(
    context: str, caught: list[Any]
) -> None:
    """Abort training/inference if an operator warned about CPU fallback."""
    for warning in caught:
        text = str(warning.message).lower()
        if (
            ("fallback" in text and ("cpu" in text or "xpu" in text))
            or "not implemented for 'xpu'" in text
            or "not implemented for xpu" in text
        ):
            raise DeviceError(
                f"{context} 触发算子回退或未实现告警（{warning.message}）；禁止回退 CPU。"
                + troubleshooting()
            )


def probe_device(torch_module: Any, spec: str) -> dict[str, Any]:
    """Validate the XPU device, run a synchronised known computation and report."""
    selection = check_xpu(torch_module, spec)
    try:
        device = selection.device
        float32 = torch_module.float32
        left = torch_module.tensor(
            [[1.0, 2.0], [3.0, 4.0]], dtype=float32, device=device
        )
        right = torch_module.tensor(
            [[5.0, 6.0], [7.0, 8.0]], dtype=float32, device=device
        )
        product = left @ right
        total = product.sum()
        assert_tensor_on_device(torch_module, left, device, "probe left")
        assert_tensor_on_device(torch_module, right, device, "probe right")
        assert_tensor_on_device(torch_module, product, device, "probe product")
        assert_tensor_on_device(torch_module, total, device, "probe total")
        _call_xpu(torch_module, "synchronize", device)
        actual = float(total.detach().cpu().item())
    except DeviceError:
        raise
    except Exception as exc:  # noqa: BLE001 - translate device failure with guidance
        raise DeviceError(xpu_failure_message("probe 的 XPU 计算", exc)) from exc
    expected = 134.0
    if not (abs(actual - expected) <= 1e-4):
        raise DeviceError(
            f"XPU 同步计算校验失败：期望 {expected}，实际 {actual}；拒绝使用该设备。"
        )
    return {
        "python": platform.python_version(),
        "torch_version": selection.torch_version,
        "xpu_build": selection.xpu_build,
        "device": selection.spec,
        "device_index": selection.index,
        "device_name": selection.name,
        "device_count": selection.device_count,
        "sync_compute": {
            "expected": expected,
            "actual": actual,
            "synchronized": True,
            "passed": True,
        },
    }


def xpu_failure_message(context: str, exc: BaseException) -> str:
    """Format a device failure without ever suggesting a CPU retry."""
    detail = f"{type(exc).__name__}: {exc}"
    lowered = str(exc).lower()
    if "out of memory" in lowered or "oom" in lowered:
        detail += "（疑似显存不足：请手动把批量从 8 降到 4 或 2 后重试）"
    return f"{context} 在 XPU 上失败（{detail}）。" + troubleshooting()
