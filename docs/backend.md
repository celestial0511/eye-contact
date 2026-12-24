# 后端契约与接入文档

本文档定义 `eye-contact` 的公开契约、配置项、服务 API、替换后端步骤与排错。
公开代码与文档不包含任何特定厂商的私有标识、参数、二进制或实现。

## 1. 数据契约

代码位置：`src/eye_contact/contracts.py`。

| 类型 | 约束 |
| --- | --- |
| `Frame` | `rgb` 为 `numpy.ndarray`，`dtype=uint8`，形状 `(H, W, 3)`，通道顺序 RGB，`H,W >= 1`。 |
| `TargetPoint` | 归一化图像坐标 `x, y ∈ [0,1]`，原点左上角，x 向右，y 向下；NaN/越界报 `ContractError`。 |
| `CorrectionRequest` | `strength ∈ [0,1]`，默认 `1.0`；`target: TargetPoint | None`。 |
| `BackendResult` | `frame` 与输入同尺寸；`status ∈ {"corrected","skipped","passthrough"}`；`reason: str|None`；`confidence ∈ [0,1]|None`；`metadata: Mapping`。 |

行为约定：

- 后端的 `process(frame, request)` 不得原地修改输入数组。
- 输出尺寸或宽高与输入不一致时，管线抛出 `BackendExecutionError`。
- `status` 为 `skipped` / `passthrough` 时，输出像素必须与输入完全一致。
- `strength == 0` 由管线直接返回 `status="passthrough", reason="zero-strength"`，
  不会调用后端。
- 后端内部未捕获异常会被包装为 `BackendExecutionError`；未加载时调用报
  `BackendUnavailableError`。

## 2. 后端生命周期

继承 `eye_contact.contracts.Backend`，实现 `_process`，按需实现 `_load` / `_close`：

```python
from eye_contact.contracts import Backend, BackendResult, CorrectionRequest, Frame

class MyBackend(Backend):
    name = "my-backend"

    def _load(self) -> None:
        ...  # 加载自备资源；self.resource_dir 为解析后的 Path 或 None

    def _process(self, frame: Frame, request: CorrectionRequest) -> BackendResult:
        out = frame.rgb.copy()
        ...  # 调用你的授权推理实现
        return BackendResult(frame=Frame(out), status="corrected", confidence=0.9)

    def _close(self) -> None:
        ...  # 释放资源
```

构造签名必须接受关键字参数 `resource_dir` 与 `options`（直接继承
`Backend.__init__` 即可）。工厂可以是类，也可以是返回 `Backend` 实例的可调用对象，
配置中的格式为 `"module.path:ObjectName"`。

生命周期顺序：配置解析 → 启动时导入工厂 → 构造 → `load()` → 逐请求 `process()` →
退出时 `close()`。`load()`/`close()` 幂等。

并发约定：仓库自带的 HTTP 服务对同一后端实例的 `process()` 调用加锁串行化，连接处理仍是多线程；
因此后端自身无需为 HTTP 服务额外加锁，但同一后端实例不会被并发调用。直接复用 `Pipeline`
或跨线程调用同一个 `Backend` 时，由调用方负责串行化。具体效果与资源需求由各后端自行定义，
外部模型、GPU 上下文或会话型后端应在接入时验证串行调用的正确性。

## 3. 配置

TOML 结构（完整默认值见 `configs/default.toml`）：

```toml
[app]
backend = "builtin"        # 启动时选中的后端名，必须存在于 [backends]
default_strength = 1.0     # [0, 1]
resource_dir = "../models" # 可选；相对路径基于本配置文件目录解析

[service]
host = "127.0.0.1"         # 默认仅回环
port = 8000                # 0 表示由系统分配临时端口
max_upload_bytes = 10485760

[backends.builtin]
factory = "eye_contact.backends.builtin:BuiltinBackend"

[backends.builtin.options]
min_confidence = 0.35
max_shift_ratio = 0.5
```

接入自定义后端时增加一段（示例见 `examples/custom_backend/config.toml`）：

```toml
[backends.marker]
factory = "examples.custom_backend.backend:MarkerBackend"
extra_sys_path = ["../.."]       # 可选；相对本配置文件目录，仅启动时加入 sys.path

[backends.marker.options]
marker_color = [255, 0, 255]
```

配置校验规则：

- `app.backend` 必须在 `[backends]` 中注册，否则启动报 `BackendNotFoundError`。
- `factory` 必须是 `module:Object` 形式。
- `extra_sys_path` 中每项必须是存在的目录；仅用于启动导入。
- 后端名、`strength`、端口、上传上限等越界均在加载配置时报错。

## 4. 替换步骤（只改配置与后端文件）

1. 实现一个 `Backend` 子类（如 `my_backend/adapter.py`），在 `_process` 中调用你
   已获授权的推理实现，输入输出严格遵守 `Frame` 契约。
2. 在配置文件中注册 `[backends.my_backend]`，设置 `factory`、可选的
   `extra_sys_path` 与 `options`。
3. 把 `[app] backend` 改为 `"my_backend"`，或启动时用 `--backend my_backend`
   覆盖（仍只能选择配置里已注册的名字）。
4. 设置 `app.resource_dir` 指向你的自备资源目录（可选；由后端自行解释）。
5. 运行验证：

```bash
eye-contact backends --config examples/custom_backend/config.toml
eye-contact correct --config examples/custom_backend/config.toml --input in.png --output out.png --strength 0.8
eye-contact serve --config examples/custom_backend/config.toml
# custom_backend 示例配置监听 8081；默认内置配置监听 8000
curl http://127.0.0.1:8081/health
curl -F image=@in.png -F strength=0.8 http://127.0.0.1:8081/correct
```

**安全边界**：HTTP 请求中的任何字段都不能指定后端名、模块路径或加载代码；请求里
出现的未知字段（例如 `backend`）会被忽略。切换后端必须修改启动配置或重启命令。

给 AI 的通用接入指令（不依赖任何厂商名称）：

```text
请阅读 docs/backend.md 与 examples/custom_backend/，在不改动核心、CLI 和服务
代码的前提下，为我位于 <路径> 的已授权推理实现编写 Backend 适配器与配置文件，
然后按文档启动 CLI 与服务并运行测试验证。
```

## 5. 服务 API

启动：`eye-contact serve --config configs/default.toml`（默认
`127.0.0.1:8000`）。

### GET /health

返回 200（未就绪时 503）：

```json
{"status": "ready", "backend": "builtin", "version": "0.1.0", "capabilities": ["correct"]}
```

### GET /

返回服务名、版本、当前后端与端点列表。

### POST /correct

请求体支持三种形式：

1. `multipart/form-data`：文件字段 `image`，可选文本字段 `strength`、`target_x`、
   `target_y`。
2. `application/json`：`{"image_base64": "...", "strength": 0.8, "target_x": 0.5, "target_y": 0.45}`。
3. 原始图像字节：`Content-Type: application/octet-stream` 或 `image/*`，参数放在
   URL query 中（`?strength=0.8`）。

请求参数中的数字必须是 JSON number 或数字字符串；JSON `true` / `false` 不会被当作
`1` / `0`，而是返回 400 `invalid_parameter`。

默认返回 JSON（200）：

```json
{
  "status": "corrected",
  "reason": null,
  "backend": "builtin",
  "width": 320,
  "height": 400,
  "confidence": 0.98,
  "mime": "image/png",
  "image_base64": "<PNG base64>",
  "metadata": {}
}
```

若 query 带 `format=png`（或请求头 `Accept: image/png` 且不含 JSON），返回原始
PNG，状态放在响应头：`X-Eye-Contact-Status`、`X-Eye-Contact-Reason`、
`X-Eye-Contact-Backend`、`X-Eye-Contact-Width`、`X-Eye-Contact-Height`，以及
可选的 `X-Eye-Contact-Confidence`。

错误格式统一为 `{"error": {"code": "...", "message": "..."}}`：

| 状态码 | code | 场景 |
| --- | --- | --- |
| 400 | `missing_image` / `invalid_image` / `invalid_parameter` / `invalid_multipart` / `invalid_json` | 输入缺失、图片损坏、参数越界或格式错误 |
| 404 | `not_found` | 未知路径 |
| 405 | `method_not_allowed` | 方法不匹配 |
| 411 | `length_required` | 缺少 `Content-Length` |
| 413 | `payload_too_large` | 超过 `service.max_upload_bytes` |
| 415 | `unsupported_media_type` | 不支持的 Content-Type |
| 500 | `backend_failed` / `internal_error` | 后端执行失败或服务内部错误 |
| 503 | `backend_unavailable` | 后端未就绪 |

所有错误响应都会发送 `Connection: close` 并在响应后关闭连接，即使请求体尚未读完
（例如 413、404、405）。客户端重试时应使用新连接，避免把残留请求体拼到下一次请求。

## 6. 跳过原因与排错

内置后端可能返回以下 `reason`：

| reason | 含义 | 处理建议 |
| --- | --- | --- |
| `zero-strength` | 强度为 0 | 提高 `--strength` |
| `no_face` | 未找到肤色人脸区域 | 使用正脸、清晰、背景与肤色区分明显的图片 |
| `no_eyes` | 未找到成对的暗色圆形虹膜 | 避免眼镜反光、刘海遮挡；可改用自备后端 |
| `closed_eye` | 检测到细长暗线（疑似闭眼） | 换用睁眼图片 |
| `low_confidence` | 对比度或形状置信度不足 | 改善光照或降低 `min_confidence`（谨慎） |
| `already_centered` | 虹膜已接近目标位置 | 无需处理 |

排错提示：

- `unknown backend 'x'`：检查 `[backends]` 是否注册，或用 `eye-contact backends --config ...` 查看。
- `extra_sys_path is not a directory`：`extra_sys_path` 相对配置文件目录解析，确认路径正确。
- `builtin resource_dir does not exist`：检查 `app.resource_dir` 指向的目录是否存在。
- `invalid image`：确认上传的是 Pillow 可解码的图像，且尺寸不超过 8192 且像素数不超过 2000 万。
- 服务端口被占用：通过 `--port` 或配置修改端口；`port = 0` 可让系统分配端口并打印实际地址。

## 7. 兼容性清单

公开包提供通用契约、内置启发式后端、示例后端、实时服务和验证工具。外部目标
需要接入方在本机提供并自行验证；仓库不发布任何第三方引擎的适配器、参数或实测
结果。

| 项目 | 状态 |
| --- | --- |
| 单帧 RGB uint8、归一化目标点、同尺寸输出、处理状态/原因 | 已定义并有测试 |
| 后端初始化/单帧推理/释放、可选资源目录与启动期配置 | 已定义并有测试 |
| 零强度原样返回、越界拒绝、损坏输入与未注册后端 | 已定义并有测试 |
| CLI 单图与本地 HTTP 服务共用管线 | 已定义并有测试 |
| 启动配置切换外部后端、请求不可加载代码 | 已定义并有测试 |
| 后端无关真实 HTTP 验证器 | 已验证内置与示例后端，可验证自备后端 |
| 服务并发保护、跳过状态像素一致性、JSON 参数类型、错误连接隔离 | 有回归测试 |
| 实时 MJPEG 服务健康检查、统计、首页与 404 | 有自动测试；真实摄像头/OBS 延迟需在部署机验收 |
| 公开测试、发布审计与多版本 CI | 已提供；详见 README 与 `CONTRIBUTING.md` |

外部后端隔离、接入步骤、AI 辅助工作流与验收方法分别见
[`external-backends.md`](external-backends.md) 和
[`ai-reverse-engineering.md`](ai-reverse-engineering.md)。
