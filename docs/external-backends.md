# 外部后端隔离、接入与复现

本文档说明如何把本机已有的推理实现接入公开的 `Backend` 契约，同时保证私有代码、路径、资源和证据不进入公开仓库。具体的 AI 辅助分析流程见 [`ai-reverse-engineering.md`](ai-reverse-engineering.md)。

## 1. 哪些内容可以仅凭仓库复现

仅克隆公开仓库即可复现：

- 安装 `eye-contact`、运行 `builtin` 的 `demo` / `correct` / `serve`；
- 运行 `tools/compat_check.py` 对内置或示例外部后端做真实回环 HTTP 验证；
- 运行全部自动测试、构建 wheel/sdist；
- 安装可选 `live` 依赖后启动本地实时 MJPEG 服务（真实摄像头画面取决于硬件）。

需要接入方在本机提供的部分：

- 一个你有权使用和研究的本地推理目标、模型或服务；
- 它自带的解释器、原生依赖、权重与授权样例；
- 针对该目标编写的适配器、配置与本地验证报告。

这些私有材料不会随公开仓库分发，因此“公开服务可复现”不等于“任何厂商引擎都包含在仓库内”。不要在公开仓库中承诺未由公开测试验证的第三方指标。

## 2. 私有文件只放 `local/`

`.gitignore` 忽略 `local/`、`*.local.*`、环境文件、模型/媒体/日志产物与报告。推荐布局（名称仅作示例）：

```text
local/
├── my_adapter.py          # 实现公开 Backend 契约的私有适配器
├── my_backend.toml        # 私有开关、目标路径与参数
├── run_with_runtime.py    # 目标解释器的启动器（把仓库 src/ 加入 sys.path）
├── private-terms.txt      # 仅本机使用的发布审计私有词表
├── samples/               # 获授权的输入与输出，不提交
└── reports/               # 本地验证报告，不提交
```

检查方式：

```bash
git status --short --ignored
git check-ignore -v local/my_adapter.py local/my_backend.toml
python tools/release_audit.py --deny-file local/private-terms.txt
```

私有词表每行一个词、`#` 开头为注释。`release_audit.py` 只报告命中位置，不回显词本身。不要把私有词表本身改成公开文件，否则审计文件会变成新的泄露源。

## 3. 为什么可能需要目标自带的解释器

若目标依赖其自带 Python 运行时或原生组件，优先用该解释器启动本仓库代码，而不是把大型私有依赖加入公开包的必装依赖。源码检出可直接使用一个只在本机存在的薄启动器：

```python
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from eye_contact.cli import main

raise SystemExit(main())
```

随后用目标解释器运行该启动器。公开包默认只要求 `numpy` 与 `Pillow`；如果适配器需要额外库，应写进你的本地环境说明，而不是悄悄加入公开依赖。

## 4. 配置注册（仅改本地 TOML）

```toml
[app]
backend = "my-backend"
default_strength = 1.0
resource_dir = "../models"

[service]
host = "127.0.0.1"
port = 8001
max_upload_bytes = 10485760

[backends.my-backend]
factory = "my_adapter:MyBackend"
extra_sys_path = ["."]

[backends.my-backend.options]
target_root = "<AUTHORIZED_LOCAL_TARGET>"
```

说明：

- `factory` 使用 `模块:对象`，在启动时导入；HTTP 请求不能提交后端名、模块或代码路径。
- `extra_sys_path` 相对配置文件目录解析，仅用于启动时导入适配器；目标代码目录由适配器自己在加载阶段验证。
- 保持 `host = "127.0.0.1"`，除非你明确要对外提供服务并已配置访问控制。
- 目标路径、开关、模型路径等细节只写本地配置或本地环境变量；不要写入公开样例。

## 5. 适配器实现要点

在 `local/my_adapter.py` 中继承 `eye_contact.contracts.Backend`：

1. **加载阶段 fail closed**：检查目标路径与资源存在；导入失败直接抛 `BackendUnavailableError` 或 `BackendExecutionError`，不要回退到另一个引擎后仍报告配置的后端名。
2. **输入输出契约**：输入 `Frame.rgb` 是只读使用的 RGB `uint8 (H,W,3)`；若目标需要 BGR，使用独立副本转换，不要原地改输入。输出必须同尺寸 RGB。
3. **状态真实**：未检测到人脸/眼睛时返回 `skipped` 且像素与输入逐字节一致；出错时抛异常，不要返回未修改图像却标记 `corrected`。`strength == 0` 由公共管线直接 `passthrough`，无需重复实现。
4. **不支持的参数**：若目标只能使用自动注视目标而不能接受显式 `request.target`，应明确拒绝或按文档限制；不要静默忽略。
5. **实例与线程**：有状态引擎在服务层由锁串行调用；适配器仍应只在构造/释放生命周期内管理资源，不跨线程并发复用同一实例。
6. **资源释放**：`_close` 幂等释放引擎、会话与 native handle；加载失败路径也要清理半初始化资源。
7. **隐私**：适配器不发起与推理无关的网络请求，不记录原始帧、人脸或路径到公开日志；诊断信息仅写 `local/`。

公开契约与 API 细节见 [`backend.md`](backend.md)。

## 6. 端到端验收

先验证公开基线：

```bash
python -m unittest discover -s tests -v
eye-contact demo --output out/sample.png --gaze-offset -10
python tools/compat_check.py --config configs/default.toml --input out/sample.png --report out/compat-report.json
```

再验证私有后端（所有输出写到忽略目录）：

```bash
<TARGET_PYTHON> -B local/run_with_runtime.py backends --config local/my_backend.toml
<TARGET_PYTHON> -B tools/compat_check.py --config local/my_backend.toml --input <AUTHORIZED_LOCAL_IMAGE> --report local/reports/compat.json
<TARGET_PYTHON> -B local/run_with_runtime.py correct --config local/my_backend.toml --input <AUTHORIZED_LOCAL_IMAGE> --output local/reports/out.png
<TARGET_PYTHON> -B local/run_with_runtime.py serve --config local/my_backend.toml
```

`tools/compat_check.py` 会启动真实临时 HTTP 服务并检查 `/health`、`/correct`、配置后端名、状态、同尺寸输出与像素变化。它不能替代人工检查：请对比处理后图像，确认变化确实位于眼区、不是全图量化噪声、不是其他后端冒充；对无脸/闭眼、显式目标、零强度、重复加载/释放和并发请求做针对性测试。实时服务使用 `eye-contact-live --config local/my_backend.toml --port 8099`，真实摄像头/OBS 验收在部署机器完成。

## 7. 发布前清理

- 运行 `python tools/release_audit.py --deny-file local/private-terms.txt`；
- 若脚本报告历史命中，说明泄露存在于旧提交：删除当前文件不足以修复，必须在本地重写 Git 历史、清理不可达对象，并确认远端旧引用已被替换（需要强制推送时由仓库所有者执行）；
- 如果历史中出现过真实密钥或令牌，先轮换它们，再清理历史；
- 最后从干净导出重新安装并跑测试、`compat_check.py`，不要依赖本机 `local/` 才通过。
