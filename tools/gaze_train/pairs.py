"""Dataset pairing, authorization checks, deterministic splitting and manifest IO.

Only NumPy/Pillow and the base ``eye_contact`` package are used here; this
module never imports torch and never accesses the network.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import (
    ALLOWED_USE,
    PAIR_SCHEMA,
    PREPROCESS_VERSION,
    MODEL_VERSION,
    REPO_ROOT,
    RIGHTS_SCHEMA,
    KINDS,
    GazeTrainError,
)

_SRC = REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from eye_contact.contracts import InvalidImageError, Frame  # noqa: E402
from eye_contact.detector import canonical_eye_centers, detect  # noqa: E402
from eye_contact.io import decode_image  # noqa: E402

PAIRS_FILE = "pairs.jsonl"
SUMMARY_FILE = "summary.json"
RIGHTS_FILE = "rights.json"
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
URL_OR_DRIVE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")

MANIFEST_KEYS = {
    "schema",
    "pair_id",
    "subject_id",
    "session_id",
    "source",
    "target",
    "kind",
    "edit",
    "origin",
    "rights_id",
    "allowed_use",
    "rights_status",
    "split",
    "source_size",
    "target_size",
    "source_sha256",
    "target_sha256",
    "eye_boxes",
    "target_iris_xy",
}
INPUT_KEYS = {
    "pair_id",
    "subject_id",
    "session_id",
    "source",
    "target",
    "kind",
    "edit",
    "origin",
    "rights_id",
    "eye_boxes",
    "target_iris_xy",
}
INPUT_REQUIRED = {
    "pair_id",
    "subject_id",
    "session_id",
    "source",
    "target",
    "kind",
    "edit",
    "origin",
    "rights_id",
}
SPLITS = ("train", "val", "test")


def pixel_digest(rgb: np.ndarray) -> str:
    """Digest decoded RGB pixels (shape + bytes), independent of file encoding."""
    array = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width = array.shape[:2]
    header = f"{width}x{height}:".encode("ascii")
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def image_size(rgb: np.ndarray) -> list[int]:
    height, width = rgb.shape[:2]
    return [int(width), int(height)]


def load_rgb(path: Path, label: str) -> np.ndarray:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise GazeTrainError(f"无法读取{label}图像 {path.name}: {exc}") from exc
    try:
        return decode_image(data).rgb
    except InvalidImageError as exc:
        raise GazeTrainError(f"{label}图像无法解码（{path.name}）: {exc}") from exc


def resolve_relative_file(raw: Any, base_dir: Path, field: str) -> Path:
    """Resolve a manifest path strictly inside ``base_dir``; reject escapes/URLs."""
    if not isinstance(raw, str) or not raw.strip():
        raise GazeTrainError(f"{field} 必须是非空相对路径字符串")
    if "\x00" in raw or "://" in raw or URL_OR_DRIVE_RE.match(raw):
        raise GazeTrainError(f"{field} 不允许 URL 或盘符绝对路径: {raw!r}")
    cleaned = raw.replace("\\", "/")
    if cleaned.startswith("/") or cleaned.startswith("//"):
        raise GazeTrainError(f"{field} 必须是相对路径: {raw!r}")
    parts = [part for part in cleaned.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise GazeTrainError(f"{field} 含非法路径片段（禁止 ..）: {raw!r}")
    base = base_dir.resolve()
    candidate = base.joinpath(*parts)
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise GazeTrainError(f"{field} 文件不存在: {raw!r}") from exc
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise GazeTrainError(f"{field} 路径逃逸出清单目录: {raw!r}") from exc
    if not resolved.is_file():
        raise GazeTrainError(f"{field} 不是普通文件: {raw!r}")
    return resolved


def assign_splits(subject_ids: list[str], seed: int) -> dict[str, str]:
    """Deterministically shuffle sorted subjects and split 8:1:1 by identity."""
    subjects = sorted(set(subject_ids))
    total = len(subjects)
    if total < 3:
        raise GazeTrainError(f"至少需要 3 个身份才能划出非空的 train/val/test，实际 {total}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(total)
    shuffled = [subjects[int(index)] for index in order]
    n_eval = max(1, int(round(total * 0.1)))
    n_val = max(1, int(round(total * 0.1)))
    n_train = total - n_eval - n_val
    if n_train < 1:
        raise GazeTrainError(f"身份数 {total} 不足以产生非空三组划分")
    mapping: dict[str, str] = {}
    for position, subject in enumerate(shuffled):
        if position < n_train:
            split = "train"
        elif position < n_train + n_val:
            split = "val"
        else:
            split = "test"
        mapping[subject] = split
    return mapping


def _expect_keys(record: dict[str, Any], required: set[str], allowed: set[str], where: str) -> None:
    missing = sorted(required - set(record))
    if missing:
        raise GazeTrainError(f"{where} 缺少字段: {', '.join(missing)}")
    extra = sorted(set(record) - allowed)
    if extra:
        raise GazeTrainError(f"{where} 含未知字段: {', '.join(extra)}")


def _require_text(value: Any, field: str, where: str, *, safe_id: bool = False) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise GazeTrainError(f"{where}.{field} 必须是非空字符串（<=128）")
    if any(ord(ch) < 32 for ch in value):
        raise GazeTrainError(f"{where}.{field} 含控制字符")
    if safe_id and not SAFE_ID_RE.match(value):
        raise GazeTrainError(f"{where}.{field} 含不安全字符: {value!r}")
    return value


def load_rights(path: Path) -> dict[str, dict[str, Any]]:
    """Load a local anonymous rights table (only explicit grants are usable)."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise GazeTrainError(f"无法读取权限表 {path.name}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise GazeTrainError(f"权限表不是合法 JSON（{path.name}）: {exc}") from exc
    if not isinstance(raw, dict):
        raise GazeTrainError("权限表根节点必须是对象")
    _expect_keys(raw, {"schema", "rights"}, {"schema", "rights"}, "rights")
    if raw["schema"] != RIGHTS_SCHEMA:
        raise GazeTrainError(f"权限表 schema 必须是 {RIGHTS_SCHEMA!r}")
    rights_raw = raw["rights"]
    if not isinstance(rights_raw, dict) or not rights_raw:
        raise GazeTrainError("权限表 rights 必须是非空对象")
    rights: dict[str, dict[str, Any]] = {}
    for rights_id, entry in rights_raw.items():
        where = f"rights[{rights_id}]"
        if not isinstance(rights_id, str) or not SAFE_ID_RE.match(rights_id):
            raise GazeTrainError(f"权限表 rights_id 不安全: {rights_id!r}")
        if not isinstance(entry, dict):
            raise GazeTrainError(f"{where} 必须是对象")
        _expect_keys(entry, {"subject_id", "status", "allowed_use"}, {"subject_id", "status", "allowed_use"}, where)
        subject = _require_text(entry["subject_id"], "subject_id", where)
        if entry["status"] not in ("granted", "withdrawn"):
            raise GazeTrainError(f"{where}.status 必须是 granted 或 withdrawn")
        uses = entry["allowed_use"]
        if (
            not isinstance(uses, list)
            or not uses
            or any(not isinstance(u, str) or u not in ALLOWED_USE for u in uses)
            or len(set(uses)) != len(uses)
        ):
            raise GazeTrainError(
                f"{where}.allowed_use 必须是非空且取值为 {', '.join(ALLOWED_USE)} 的列表"
            )
        rights[rights_id] = {
            "subject_id": subject,
            "status": entry["status"],
            "allowed_use": sorted(uses),
        }
    return rights


def validate_annotations(
    record: dict[str, Any], width: int, height: int, where: str
) -> tuple[Any, Any]:
    """Validate optional eye boxes and target iris coordinates against image size."""
    boxes = record.get("eye_boxes")
    if boxes is not None:
        if not isinstance(boxes, list) or len(boxes) != 2:
            raise GazeTrainError(f"{where}.eye_boxes 必须是 2 个眼框")
        cleaned_boxes = []
        for box in boxes:
            if not isinstance(box, list) or len(box) != 4:
                raise GazeTrainError(f"{where}.eye_boxes 每个眼框必须是 [x0,y0,x1,y1]")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) for v in box):
                raise GazeTrainError(f"{where}.eye_boxes 坐标必须有限")
            x0, y0, x1, y1 = (float(v) for v in box)
            if not (0.0 <= x0 < x1 <= width and 0.0 <= y0 < y1 <= height):
                raise GazeTrainError(f"{where}.eye_boxes 超出图像范围或顺序错误")
            cleaned_boxes.append([round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)])
        boxes = cleaned_boxes
    iris = record.get("target_iris_xy")
    if iris is not None:
        if not isinstance(iris, list) or len(iris) != 2:
            raise GazeTrainError(f"{where}.target_iris_xy 必须是 2 个点或 null")
        cleaned_iris = []
        for point in iris:
            if point is None:
                cleaned_iris.append(None)
                continue
            if not isinstance(point, list) or len(point) != 2:
                raise GazeTrainError(f"{where}.target_iris_xy 点必须是 [x,y] 或 null")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) for v in point):
                raise GazeTrainError(f"{where}.target_iris_xy 坐标必须有限")
            x, y = float(point[0]), float(point[1])
            if not (0.0 <= x <= width - 1 and 0.0 <= y <= height - 1):
                raise GazeTrainError(f"{where}.target_iris_xy 超出图像范围")
            cleaned_iris.append([round(x, 3), round(y, 3)])
        iris = cleaned_iris
    return boxes, iris


def _seed_int(*parts: Any) -> int:
    digest = hashlib.sha256(":".join(str(part) for part in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _round3(value: float) -> float:
    return round(float(value), 3)


def _is_skin_color(rgb: tuple[int, int, int]) -> bool:
    r, g, b = (float(v) for v in rgb)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y > 55.0 and 82.0 <= cb <= 130.0 and 138.0 <= cr <= 176.0


def build_synthetic_template(subject_id: str, seed: int) -> dict[str, Any]:
    """Build one deterministic portrait template for an anonymous subject."""
    rng = np.random.default_rng(_seed_int(seed, "template", subject_id))
    width, height = 256, 320
    sx = width / 320.0
    sy = height / 400.0
    background = tuple(
        int(np.clip(base + int(rng.integers(-10, 11)), 0, 255))
        for base in (190, 205, 225)
    )
    brightness = float(rng.uniform(0.88, 1.04))
    skin = tuple(
        int(np.clip(round(base * brightness + int(rng.integers(-4, 5))), 0, 255))
        for base in (224, 172, 140)
    )
    if not _is_skin_color(skin):
        skin = (224, 172, 140)
    mouth = tuple(
        int(np.clip(round(base * brightness + int(rng.integers(-5, 6))), 0, 255))
        for base in (168, 108, 102)
    )
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    face_bbox = (
        int(round(65 * sx)),
        int(round(65 * sy)),
        int(round(255 * sx)),
        int(round(315 * sy)),
    )
    draw.ellipse(face_bbox, fill=skin)
    face_left, face_top = face_bbox[0], face_bbox[1]
    face_width = face_bbox[2] + 1 - face_left
    face_height = face_bbox[3] + 1 - face_top
    center_x = face_left + 0.5 * face_width
    mouth_y = face_top + 0.74 * face_height
    draw.ellipse(
        (
            int(round(center_x - 0.13 * face_width)),
            int(round(mouth_y - 0.025 * face_height)),
            int(round(center_x + 0.13 * face_width)),
            int(round(mouth_y + 0.025 * face_height)),
        ),
        fill=mouth,
    )
    base_rgb = np.asarray(image, dtype=np.uint8).copy()
    face_detection = detect(base_rgb)
    if face_detection.face is None:
        raise GazeTrainError(f"合成模板 {subject_id} 未能通过内置检测器的脸部定位")
    canonical = canonical_eye_centers(face_detection.face)
    # 身份间变化眼距：约一半身份保持与检测器标准眼位对齐（便于产生 G=S 的直视负例），
    # 其余在合理范围内伸缩左右眼距离，增加合成身份多样性。
    if float(rng.random()) < 0.45:
        separation = 1.0
    else:
        separation = float(rng.uniform(0.88, 1.12))
    midpoint_x = (canonical[0][0] + canonical[1][0]) / 2.0
    eye_center_y = canonical[0][1]
    half_separation = (canonical[1][0] - canonical[0][0]) / 2.0 * separation
    centers = (
        (midpoint_x - half_separation, eye_center_y),
        (midpoint_x + half_separation, eye_center_y),
    )
    eye_rx = max(8.0, 24.0 * sx * float(rng.uniform(0.88, 1.12)))
    eye_ry = max(4.5, 12.0 * sy * float(rng.uniform(0.88, 1.15)))
    iris_r = max(3.5, 9.0 * min(sx, sy) * float(rng.uniform(0.82, 1.02)))
    iris_r = min(iris_r, eye_ry * 0.78, eye_rx * 0.45)
    pupil_r = max(1.5, iris_r * float(rng.uniform(0.38, 0.48)))
    iris_color = (
        int(rng.integers(24, 52)),
        int(rng.integers(22, 46)),
        int(rng.integers(20, 40)),
    )
    pupil_color = tuple(max(8, int(round(channel * 0.42))) for channel in iris_color)
    sclera_offset = int(rng.integers(-4, 5))
    sclera_color = (
        int(np.clip(247 + sclera_offset, 0, 255)),
        int(np.clip(247 + sclera_offset, 0, 255)),
        int(np.clip(242 + sclera_offset, 0, 255)),
    )
    noise_sigma = float(rng.uniform(0.0, 1.4))
    noise_rng = np.random.default_rng(_seed_int(seed, "noise", subject_id))
    noise = noise_rng.normal(0.0, noise_sigma, (height, width, 3)).astype(np.float32)
    side_sign = int(rng.choice([-1, 1]))
    return {
        "width": width,
        "height": height,
        "base_rgb": base_rgb,
        "centers": centers,
        "eye_rx": eye_rx,
        "eye_ry": eye_ry,
        "iris_r": iris_r,
        "pupil_r": pupil_r,
        "iris_color": iris_color,
        "pupil_color": pupil_color,
        "sclera_color": sclera_color,
        "noise": noise,
        "side_sign": side_sign,
    }


def _gaze_offset(template: dict[str, Any], kind: str) -> tuple[float, float]:
    eye_rx = float(template["eye_rx"])
    eye_ry = float(template["eye_ry"])
    iris_r = float(template["iris_r"])
    inner_x = max(0.0, eye_rx - iris_r - 1.0)
    inner_y = max(0.0, eye_ry - iris_r - 0.5)
    if kind == "front":
        return (0.0, 0.0)
    if kind == "small_left":
        return (-0.45 * inner_x, 0.0)
    if kind == "small_right":
        return (0.45 * inner_x, 0.0)
    if kind == "small_vertical":
        return (0.0, min(0.26 * eye_ry, max(0.3, inner_y)))
    if kind == "large_side":
        return (float(template["side_sign"]) * 0.85 * inner_x, 0.0)
    raise GazeTrainError(f"未知的合成视线类型: {kind!r}")


def render_synthetic_gaze(
    template: dict[str, Any], kind: str
) -> tuple[np.ndarray, list[list[float]], list[list[float] | None]]:
    """Render one gaze variant from the shared template (pixels differ only in eyes)."""
    width = int(template["width"])
    height = int(template["height"])
    image = Image.fromarray(template["base_rgb"].copy())
    draw = ImageDraw.Draw(image)
    centers = template["centers"]
    eye_rx = float(template["eye_rx"])
    eye_ry = float(template["eye_ry"])
    iris_r = float(template["iris_r"])
    pupil_r = float(template["pupil_r"])
    iris_color = template["iris_color"]
    pupil_color = template["pupil_color"]
    sclera_color = template["sclera_color"]
    boxes = [
        [
            _round3(center[0] - eye_rx),
            _round3(center[1] - eye_ry),
            _round3(center[0] + eye_rx),
            _round3(center[1] + eye_ry),
        ]
        for center in centers
    ]
    if kind == "closed":
        line_width = max(2, int(round(2.0 * height / 400.0)))
        for center in centers:
            draw.line(
                [
                    (center[0] - eye_rx * 0.82, center[1]),
                    (center[0] + eye_rx * 0.82, center[1]),
                ],
                fill=iris_color,
                width=line_width,
            )
        rendered = template["base_rgb"].astype(np.float32)
    else:
        offset_x, offset_y = _gaze_offset(template, kind)
        for center in centers:
            eye_center_x, eye_center_y = float(center[0]), float(center[1])
            draw.ellipse(
                (
                    int(round(eye_center_x - eye_rx)),
                    int(round(eye_center_y - eye_ry)),
                    int(round(eye_center_x + eye_rx)),
                    int(round(eye_center_y + eye_ry)),
                ),
                fill=sclera_color,
            )
            iris_x = eye_center_x + offset_x
            iris_y = eye_center_y + offset_y
            draw.ellipse(
                (
                    int(round(iris_x - iris_r)),
                    int(round(iris_y - iris_r)),
                    int(round(iris_x + iris_r)),
                    int(round(iris_y + iris_r)),
                ),
                fill=iris_color,
            )
            draw.ellipse(
                (
                    int(round(iris_x - pupil_r)),
                    int(round(iris_y - pupil_r)),
                    int(round(iris_x + pupil_r)),
                    int(round(iris_y + pupil_r)),
                ),
                fill=pupil_color,
            )
        rendered = np.asarray(image, dtype=np.float32)
    noisy = np.clip(np.rint(rendered + template["noise"]), 0, 255).astype(np.uint8)
    if kind == "closed":
        iris_xy: list[list[float] | None] = [None, None]
    else:
        offset_x, offset_y = _gaze_offset(template, kind)
        iris_xy = [
            [_round3(center[0] + offset_x), _round3(center[1] + offset_y)]
            for center in centers
        ]
    return noisy, boxes, iris_xy


def render_synthetic_pair(
    template: dict[str, Any], kind: str
) -> tuple[np.ndarray, np.ndarray, list[list[float]], list[list[float] | None]]:
    """Return ``(source_rgb, target_rgb, eye_boxes, target_iris_xy)`` for one kind."""
    if kind not in KINDS:
        raise GazeTrainError(f"未知的合成样本类型: {kind!r}")
    if KINDS[kind] == 1:
        source, boxes, _ = render_synthetic_gaze(template, kind)
        target, _, target_iris = render_synthetic_gaze(template, "front")
        if np.array_equal(source, target):
            raise GazeTrainError(f"合成正例 {kind} 的目标与原图完全相同")
        return source, target, boxes, target_iris
    source, boxes, iris_xy = render_synthetic_gaze(template, kind)
    return source, source.copy(), boxes, iris_xy


def _prepare_out_dir(out_dir: str | Path) -> Path:
    path = Path(out_dir).expanduser()
    if path.exists():
        raise GazeTrainError(f"输出目录已存在，拒绝覆盖: {out_dir}")
    resolved = path.resolve()
    repo = REPO_ROOT.resolve()
    try:
        resolved.relative_to(repo)
    except ValueError:
        pass
    else:
        local_root = (repo / "local").resolve()
        try:
            resolved.relative_to(local_root)
        except ValueError as exc:
            raise GazeTrainError(
                "输出目录位于仓库跟踪范围内；请写到已被忽略的 local/gaze/ 下，"
                "或仓库外的临时目录"
            ) from exc
    try:
        resolved.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise GazeTrainError(f"无法创建输出目录 {out_dir}: {exc}") from exc
    return resolved


def check_manifest_integrity(records: list[dict[str, Any]]) -> None:
    """Reject duplicate pair ids, mixed subject splits and cross-split pixel reuse."""
    seen_pairs: set[str] = set()
    subject_split: dict[str, str] = {}
    digest_split: dict[str, str] = {}
    for record in records:
        pair_id = record["pair_id"]
        if pair_id in seen_pairs:
            raise GazeTrainError(f"重复的 pair_id: {pair_id}")
        seen_pairs.add(pair_id)
        subject = record["subject_id"]
        split = record["split"]
        previous = subject_split.get(subject)
        if previous is not None and previous != split:
            raise GazeTrainError(
                f"身份 {subject} 同时出现在 {previous} 与 {split}，禁止跨集合泄漏"
            )
        subject_split[subject] = split
        for field in ("source_sha256", "target_sha256"):
            digest = record[field]
            owner = digest_split.get(digest)
            if owner is not None and owner != split:
                raise GazeTrainError(
                    f"跨集合相同像素摘要泄漏：{pair_id} 的 {field} 同时出现在 "
                    f"{owner} 与 {split}"
                )
            digest_split[digest] = split


def _build_summary(
    mode: str,
    seed: int,
    records: list[dict[str, Any]],
    split_subject_counts: dict[str, int],
    rights_sha256: str | None = None,
) -> dict[str, Any]:
    split_pairs = {split: 0 for split in SPLITS}
    kind_counts = {kind: 0 for kind in KINDS}
    edit_counts = {"0": 0, "1": 0}
    origin_counts: dict[str, int] = {}
    for record in records:
        split_pairs[record["split"]] += 1
        kind_counts[record["kind"]] += 1
        edit_counts[str(record["edit"])] += 1
        origin = record["origin"]
        origin_counts[origin] = origin_counts.get(origin, 0) + 1
    summary = {
        "schema": "gaze-dataset-summary-v1",
        "pair_schema": PAIR_SCHEMA,
        "mode": mode,
        "seed": seed,
        "model_version": MODEL_VERSION,
        "preprocess_version": PREPROCESS_VERSION,
        "subjects": sum(split_subject_counts.values()),
        "pairs": len(records),
        "split_subjects": split_subject_counts,
        "split_pairs": split_pairs,
        "kind_counts": kind_counts,
        "edit_counts": edit_counts,
        "origin_counts": origin_counts,
    }
    if rights_sha256 is not None:
        summary["rights_sha256"] = rights_sha256
    return summary


def _write_dataset(
    out_dir: Path, records: list[dict[str, Any]], summary: dict[str, Any]
) -> dict[str, Any]:
    ordered = sorted(records, key=lambda item: item["pair_id"])
    lines = [
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for record in ordered
    ]
    (out_dir / PAIRS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / SUMMARY_FILE).write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def prepare_synthetic(
    out_dir: str | Path,
    *,
    subjects: int | None = None,
    seed: int = 17,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate deterministic synthetic pairs (default: 10 subjects × 6 pairs)."""
    if subjects is None:
        subjects = int(config["data"]["subjects"]) if config is not None else 10
    if isinstance(subjects, bool) or not isinstance(subjects, int) or subjects < 3:
        raise GazeTrainError("--subjects 必须是 >= 3 的整数（种子划分需非空三组）")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise GazeTrainError("--seed 必须是非负整数")
    subject_ids = [f"sub-{index:03d}" for index in range(subjects)]
    split_map = assign_splits(subject_ids, seed)
    resolved_out = _prepare_out_dir(out_dir)
    records: list[dict[str, Any]] = []
    try:
        for subject_id in sorted(subject_ids):
            template = build_synthetic_template(subject_id, seed)
            split = split_map[subject_id]
            session_id = f"{subject_id}-s0"
            for kind in sorted(KINDS):
                pair_id = f"syn-{subject_id}-{kind}"
                source, target, boxes, target_iris = render_synthetic_pair(template, kind)
                image_dir = resolved_out / "images" / subject_id
                image_dir.mkdir(parents=True, exist_ok=True)
                source_name = f"{pair_id}_source.png"
                target_name = f"{pair_id}_target.png"
                Image.fromarray(source).save(image_dir / source_name, format="PNG")
                Image.fromarray(target).save(image_dir / target_name, format="PNG")
                records.append(
                    {
                        "schema": PAIR_SCHEMA,
                        "pair_id": pair_id,
                        "subject_id": subject_id,
                        "session_id": session_id,
                        "source": f"images/{subject_id}/{source_name}",
                        "target": f"images/{subject_id}/{target_name}",
                        "kind": kind,
                        "edit": KINDS[kind],
                        "origin": "synthetic",
                        "rights_id": "synthetic-selfdrawn",
                        "allowed_use": ["train", "eval"],
                        "rights_status": "granted",
                        "split": split,
                        "source_size": image_size(source),
                        "target_size": image_size(target),
                        "source_sha256": pixel_digest(source),
                        "target_sha256": pixel_digest(target),
                        "eye_boxes": boxes,
                        "target_iris_xy": target_iris,
                    }
                )
        check_manifest_integrity(records)
        split_subject_counts = {
            split: sum(1 for value in split_map.values() if value == split)
            for split in SPLITS
        }
        summary = _build_summary("synthetic", seed, records, split_subject_counts)
        return _write_dataset(resolved_out, records, summary)
    except Exception:
        import shutil

        shutil.rmtree(resolved_out, ignore_errors=True)
        raise


def _read_input_records(input_path: Path) -> list[dict[str, Any]]:
    try:
        text = input_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GazeTrainError(f"无法读取输入清单 {input_path.name}: {exc}") from exc
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise GazeTrainError("输入配对清单为空")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise GazeTrainError(f"输入清单第 {line_number} 行不是合法 JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise GazeTrainError(f"输入清单第 {line_number} 行必须是对象")
        _expect_keys(raw, INPUT_REQUIRED, INPUT_KEYS, f"input[{line_number}]")
        records.append(raw)
    return records


def prepare_local(
    input_path: str | Path,
    rights_path: str | Path,
    out_dir: str | Path,
    *,
    seed: int = 17,
) -> dict[str, Any]:
    """Import already-authorized, pre-aligned human pairs with a local rights table."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise GazeTrainError("--seed 必须是非负整数")
    input_file = Path(input_path)
    if not input_file.is_file():
        raise GazeTrainError(f"输入配对清单不存在: {input_path}")
    rights_file = Path(rights_path)
    if not rights_file.is_file():
        raise GazeTrainError(f"权限表不存在: {rights_path}")
    rights = load_rights(rights_file)
    raw_records = _read_input_records(input_file)
    base_dir = input_file.resolve().parent
    pending: list[dict[str, Any]] = []
    seen_pairs: set[str] = set()
    for index, raw in enumerate(raw_records):
        where = f"input[{index + 1}]"
        pair_id = _require_text(raw["pair_id"], "pair_id", where, safe_id=True)
        if pair_id in seen_pairs:
            raise GazeTrainError(f"重复的 pair_id: {pair_id}")
        seen_pairs.add(pair_id)
        subject_id = _require_text(raw["subject_id"], "subject_id", where)
        session_id = _require_text(raw["session_id"], "session_id", where)
        rights_id = _require_text(raw["rights_id"], "rights_id", where)
        kind = raw["kind"]
        if not isinstance(kind, str) or kind not in KINDS:
            raise GazeTrainError(f"{where} 未知类别 kind={kind!r}")
        edit = raw["edit"]
        if isinstance(edit, bool) or not isinstance(edit, int) or edit not in (0, 1):
            raise GazeTrainError(f"{where}.edit 必须是 0 或 1")
        if edit != KINDS[kind]:
            raise GazeTrainError(
                f"{where} 标签不一致：kind={kind} 要求 edit={KINDS[kind]}，实际 {edit}"
            )
        if raw["origin"] != "human":
            raise GazeTrainError(
                f"{where}.origin 必须是 'human'（本地导入仅接收已授权真人样本）"
            )
        rights_entry = rights.get(rights_id)
        if rights_entry is None:
            raise GazeTrainError(f"{where} 的 rights_id={rights_id!r} 不在本地权限表中")
        if rights_entry["status"] != "granted":
            raise GazeTrainError(f"{where} 的权限状态为 withdrawn，禁止使用该样本")
        if rights_entry["subject_id"] != subject_id:
            raise GazeTrainError(
                f"{where} 的 subject_id 与权限表登记的身份不一致（rights_id={rights_id}）"
            )
        source_path = resolve_relative_file(raw["source"], base_dir, f"{where}.source")
        target_path = resolve_relative_file(raw["target"], base_dir, f"{where}.target")
        source_rgb = load_rgb(source_path, "原图")
        target_rgb = load_rgb(target_path, "目标")
        if source_rgb.shape != target_rgb.shape:
            raise GazeTrainError(f"{where} 原图与目标尺寸不一致")
        height, width = source_rgb.shape[:2]
        boxes, target_iris = validate_annotations(raw, width, height, where)
        source_sha = pixel_digest(source_rgb)
        target_sha = pixel_digest(target_rgb)
        equal_pixels = np.array_equal(source_rgb, target_rgb)
        if edit == 0 and not equal_pixels:
            raise GazeTrainError(f"{where} edit=0 要求目标与原图像素完全相等")
        if edit == 1 and equal_pixels:
            raise GazeTrainError(f"{where} edit=1 但目标与原图像素相同，缺少修正目标")
        pending.append(
            {
                "pair_id": pair_id,
                "subject_id": subject_id,
                "session_id": session_id,
                "kind": kind,
                "edit": edit,
                "rights_id": rights_id,
                "allowed_use": list(rights_entry["allowed_use"]),
                "source_path": source_path,
                "target_path": target_path,
                "source_size": image_size(source_rgb),
                "target_size": image_size(target_rgb),
                "source_sha256": source_sha,
                "target_sha256": target_sha,
                "eye_boxes": boxes,
                "target_iris_xy": target_iris,
            }
        )
    split_map = assign_splits([item["subject_id"] for item in pending], seed)
    records: list[dict[str, Any]] = []
    for item in pending:
        split = split_map[item["subject_id"]]
        uses = item["allowed_use"]
        if split in ("train", "val") and "train" not in uses:
            raise GazeTrainError(
                f"记录 {item['pair_id']} 进入 {split} 集但 rights_id={item['rights_id']} "
                "缺少 train 许可（仅评估样本不得进入训练集）"
            )
        if split == "test" and "eval" not in uses:
            raise GazeTrainError(
                f"记录 {item['pair_id']} 进入 test 集但 rights_id={item['rights_id']} "
                "缺少 eval 许可"
            )
        records.append(
            {
                "schema": PAIR_SCHEMA,
                "pair_id": item["pair_id"],
                "subject_id": item["subject_id"],
                "session_id": item["session_id"],
                "source": f"images/{item['pair_id']}_source.png",
                "target": f"images/{item['pair_id']}_target.png",
                "kind": item["kind"],
                "edit": item["edit"],
                "origin": "human",
                "rights_id": item["rights_id"],
                "allowed_use": item["allowed_use"],
                "rights_status": "granted",
                "split": split,
                "source_size": item["source_size"],
                "target_size": item["target_size"],
                "source_sha256": item["source_sha256"],
                "target_sha256": item["target_sha256"],
                "eye_boxes": item["eye_boxes"],
                "target_iris_xy": item["target_iris_xy"],
            }
        )
    check_manifest_integrity(records)
    resolved_out = _prepare_out_dir(out_dir)
    try:
        image_dir = resolved_out / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        rights_text = (
            json.dumps(
                {"schema": RIGHTS_SCHEMA, "rights": rights},
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            + "\n"
        )
        (resolved_out / RIGHTS_FILE).write_text(rights_text, encoding="utf-8")
        rights_sha256 = hashlib.sha256(rights_text.encode("utf-8")).hexdigest()
        for item, record in zip(pending, records):
            source_rgb = load_rgb(item["source_path"], "原图")
            target_rgb = load_rgb(item["target_path"], "目标")
            if pixel_digest(source_rgb) != record["source_sha256"] or pixel_digest(target_rgb) != record["target_sha256"]:
                raise GazeTrainError(f"导入过程中文件发生变化: {record['pair_id']}")
            Image.fromarray(source_rgb).save(resolved_out / record["source"], format="PNG")
            Image.fromarray(target_rgb).save(resolved_out / record["target"], format="PNG")
        split_subject_counts = {
            split: sum(1 for value in split_map.values() if value == split)
            for split in SPLITS
        }
        summary = _build_summary(
            "local",
            seed,
            records,
            split_subject_counts,
            rights_sha256=rights_sha256,
        )
        return _write_dataset(resolved_out, records, summary)
    except Exception:
        import shutil

        shutil.rmtree(resolved_out, ignore_errors=True)
        raise


def _validate_relative_syntax(raw: Any, field: str, where: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise GazeTrainError(f"{where}.{field} 必须是非空相对路径字符串")
    if "\x00" in raw or "://" in raw or URL_OR_DRIVE_RE.match(raw):
        raise GazeTrainError(f"{where}.{field} 不允许 URL 或盘符绝对路径")
    cleaned = raw.replace("\\", "/")
    if cleaned.startswith("/"):
        raise GazeTrainError(f"{where}.{field} 必须是相对路径")
    parts = [part for part in cleaned.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise GazeTrainError(f"{where}.{field} 含非法路径片段（禁止 ..）")
    return raw


def _validate_manifest_record(record: dict[str, Any], where: str) -> None:
    _expect_keys(record, MANIFEST_KEYS, MANIFEST_KEYS, where)
    if record["schema"] != PAIR_SCHEMA:
        raise GazeTrainError(f"{where}.schema 必须是 {PAIR_SCHEMA!r}")
    _require_text(record["pair_id"], "pair_id", where, safe_id=True)
    _require_text(record["subject_id"], "subject_id", where)
    _require_text(record["session_id"], "session_id", where)
    _require_text(record["rights_id"], "rights_id", where)
    kind = record["kind"]
    if not isinstance(kind, str) or kind not in KINDS:
        raise GazeTrainError(f"{where}.kind 未知: {kind!r}")
    edit = record["edit"]
    if isinstance(edit, bool) or not isinstance(edit, int) or edit != KINDS[kind]:
        raise GazeTrainError(f"{where}.edit 与 kind 标签不一致")
    origin = record["origin"]
    if origin not in ("synthetic", "human"):
        raise GazeTrainError(f"{where}.origin 必须是 synthetic 或 human")
    if origin == "synthetic" and record["rights_id"] != "synthetic-selfdrawn":
        raise GazeTrainError(f"{where} 合成记录必须标记 synthetic-selfdrawn")
    if origin == "human" and record["rights_id"] == "synthetic-selfdrawn":
        raise GazeTrainError(f"{where} 真人记录缺少真实权限标识")
    if record["rights_status"] != "granted":
        raise GazeTrainError(f"{where} 权限状态不是 granted，禁止使用")
    uses = record["allowed_use"]
    if (
        not isinstance(uses, list)
        or not uses
        or any(not isinstance(u, str) or u not in ALLOWED_USE for u in uses)
        or len(set(uses)) != len(uses)
    ):
        raise GazeTrainError(f"{where}.allowed_use 取值非法")
    split = record["split"]
    if split not in SPLITS:
        raise GazeTrainError(f"{where}.split 必须是 train/val/test")
    if split in ("train", "val") and "train" not in uses:
        raise GazeTrainError(f"{where} 位于 {split} 集但缺少 train 许可")
    if split == "test" and "eval" not in uses:
        raise GazeTrainError(f"{where} 位于 test 集但缺少 eval 许可")
    for field in ("source_size", "target_size"):
        value = record[field]
        if (
            not isinstance(value, list)
            or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in value)
        ):
            raise GazeTrainError(f"{where}.{field} 必须是 [width, height] 正整数")
    if record["source_size"] != record["target_size"]:
        raise GazeTrainError(f"{where} 原图与目标尺寸不一致")
    digest_re = re.compile(r"^[0-9a-f]{64}$")
    for field in ("source_sha256", "target_sha256"):
        if not isinstance(record[field], str) or not digest_re.match(record[field]):
            raise GazeTrainError(f"{where}.{field} 必须是 sha256 十六进制")
    if edit == 0 and record["source_sha256"] != record["target_sha256"]:
        raise GazeTrainError(f"{where} edit=0 要求目标与原图像素摘要相等")
    if edit == 1 and record["source_sha256"] == record["target_sha256"]:
        raise GazeTrainError(f"{where} edit=1 但目标与原图像素摘要相同")
    _validate_relative_syntax(record["source"], "source", where)
    _validate_relative_syntax(record["target"], "target", where)
    width, height = record["source_size"]
    validate_annotations(record, width, height, where)


def _read_manifest_metadata(
    manifest_path: Path,
) -> tuple[list[dict[str, Any]], str]:
    try:
        data = manifest_path.read_bytes()
    except OSError as exc:
        raise GazeTrainError(f"无法读取配对清单 {manifest_path.name}: {exc}") from exc
    if not data:
        raise GazeTrainError("配对清单为空")
    digest = hashlib.sha256(data).hexdigest()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GazeTrainError(f"配对清单不是 UTF-8: {exc}") from exc
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise GazeTrainError("配对清单为空")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise GazeTrainError(f"配对清单第 {line_number} 行不是合法 JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise GazeTrainError(f"配对清单第 {line_number} 行必须是对象")
        _validate_manifest_record(record, f"pairs[{line_number}]")
        records.append(record)
    if not records:
        raise GazeTrainError("配对清单没有记录")
    check_manifest_integrity(records)
    return records, digest


def _verify_downstream_rights(
    records: list[dict[str, Any]], manifest_dir: Path
) -> Path | None:
    """Re-read the dataset-local rights table for every human record on load."""
    human_records = [record for record in records if record["origin"] == "human"]
    if not human_records:
        return None
    rights_path = manifest_dir / RIGHTS_FILE
    if not rights_path.is_file():
        raise GazeTrainError(
            f"真人样本清单缺少随附权限表 {RIGHTS_FILE}（应位于清单同目录），拒绝下游使用"
        )
    rights = load_rights(rights_path)
    for record in human_records:
        where = f"pairs[{record['pair_id']}]"
        rights_id = record["rights_id"]
        entry = rights.get(rights_id)
        if entry is None:
            raise GazeTrainError(
                f"{where} 的 rights_id={rights_id!r} 已不在本地权限表中，禁止使用"
            )
        if entry["status"] != "granted":
            raise GazeTrainError(
                f"{where} 的权限状态为 {entry['status']}（已撤回或未授予），禁止使用"
            )
        if entry["subject_id"] != record["subject_id"]:
            raise GazeTrainError(
                f"{where} 的 subject_id 与本地权限表登记身份不一致（rights_id={rights_id}）"
            )
        if sorted(record["allowed_use"]) != entry["allowed_use"]:
            raise GazeTrainError(
                f"{where} 的 allowed_use 与本地权限表不一致（rights_id={rights_id}），"
                "拒绝使用"
            )
    return rights_path


def load_manifest(
    manifest_path: str | Path,
    *,
    splits: list[str] | tuple[str, ...] | set[str] | None = None,
    verify_pixels: bool = True,
) -> dict[str, Any]:
    """Load and re-verify a manifest, touching only the requested splits' pixels."""
    path = Path(manifest_path)
    if not path.is_file():
        raise GazeTrainError(f"配对清单不存在: {manifest_path}")
    if splits is None:
        selected_splits = set(SPLITS)
    else:
        selected_splits = set(splits)
        unknown = selected_splits - set(SPLITS)
        if unknown or not selected_splits:
            raise GazeTrainError(f"非法 split 请求: {sorted(unknown)}")
    all_records, digest = _read_manifest_metadata(path)
    base_dir = path.resolve().parent
    _verify_downstream_rights(all_records, base_dir)
    selected_entries: list[dict[str, Any]] = []
    for record in all_records:
        if record["split"] not in selected_splits:
            continue
        source_path = resolve_relative_file(record["source"], base_dir, f"{record['pair_id']}.source")
        target_path = resolve_relative_file(record["target"], base_dir, f"{record['pair_id']}.target")
        if verify_pixels:
            source_rgb = load_rgb(source_path, f"{record['pair_id']} 原图")
            target_rgb = load_rgb(target_path, f"{record['pair_id']} 目标")
            if image_size(source_rgb) != record["source_size"]:
                raise GazeTrainError(f"{record['pair_id']} 原图尺寸与清单不符")
            if image_size(target_rgb) != record["target_size"]:
                raise GazeTrainError(f"{record['pair_id']} 目标尺寸与清单不符")
            if pixel_digest(source_rgb) != record["source_sha256"]:
                raise GazeTrainError(f"{record['pair_id']} 原图像素摘要与清单不符")
            if pixel_digest(target_rgb) != record["target_sha256"]:
                raise GazeTrainError(f"{record['pair_id']} 目标像素摘要与清单不符")
            if record["edit"] == 0 and not np.array_equal(source_rgb, target_rgb):
                raise GazeTrainError(f"{record['pair_id']} 负例目标与原图像素不等")
            if record["edit"] == 1 and np.array_equal(source_rgb, target_rgb):
                raise GazeTrainError(f"{record['pair_id']} 正例目标与原图像素相同")
        selected_entries.append(
            {
                "record": record,
                "source_path": source_path,
                "target_path": target_path,
            }
        )
    return {
        "path": path.resolve(),
        "manifest_digest": digest,
        "records": selected_entries,
        "splits": sorted(selected_splits),
    }
