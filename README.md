# eye-contact

一个本地优先、可插拔后端的眼神接触（eye contact）纠正工具包。公开仓库自带一个无需权重文件的轻量启发式 `builtin` 后端，并提供统一的 `Backend` 契约，让使用者在不改动核心、CLI 与 HTTP 服务的前提下接入自备或已获授权的推理实现。

> 本项目的讨论背景来自第三方会议软件的眼神接触功能。仓库只包含通用接口、公开文档和自制轻量实现，与任何第三方厂商无关联、未获其背书，也不包含厂商二进制、权重、私有适配器、样本或实测报告。

## 项目状态

当前版本为 `0.1.0`，定位是**可运行、可验证、可扩展的开源基线**：

| 能力 | 状态 |
| --- | --- |
| 内置启发式单图校正、CLI、回环 HTTP 服务 | 已实现并由自动测试覆盖，克隆仓库后可独立运行 |
| 可选实时摄像头到 MJPEG/OBS 服务 | 已实现，支持无摄像头时回环诊断；真实硬件/OBS 延迟需在部署机器实测 |
| 可替换外部后端与启动期加载 | 已实现；请求数据不能选择或加载代码 |
| 后端无关真实 HTTP 验证器 | 已实现，适用于内置、示例和自备后端 |
| 离线训练/评测脚本 | 实验性工具；不随默认安装启用，未随仓库发布权重，也不接入默认服务 |
| 开源发布审计与持续集成 | 已提供发布审计脚本和可一键启用的 GitHub Actions 工作流模板 |

内置模型是启发式基线，不代表生产级画质或对任意人脸都有效；更强效果需要接入有相应权利的后端或完成独立训练与验收。详见[效果与限制](#效果与限制)。

## 快速开始

要求 Python 3.11+。默认运行时依赖只有 `numpy` 与 `Pillow`。

```bash
python -m venv .venv
# Windows PowerShell: .venv/Scripts/Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -e .
```

以下命令均假定已激活该虚拟环境；也可直接用 `.venv/Scripts/python`（Windows）或 `.venv/bin/python`（Linux/macOS）调用解释器。

### 1. 生成合成示例并做单图纠正

仓库不附带真人图片。`demo` 会生成一张偏视的合成人像用于冒烟测试：

```bash
eye-contact demo --output out/sample.png --gaze-offset -10
eye-contact correct --input out/sample.png --output out/corrected.png --strength 1.0
```

命令输出一行 JSON 摘要（`status`、`reason`、`backend`、尺寸、置信度等）。`status` 取值：

- `corrected`：检测到双眼并完成校正；
- `skipped`：未检测到人脸/眼睛、闭眼、置信度不足或已居中，返回原图像素；
- `passthrough`：强度为 0，直接返回原图像素，不调用后端。

也可显式指定归一化目标点（原点左上角，x 向右、y 向下）：

```bash
eye-contact correct -i in.png -o out.png --strength 0.8 --target-x 0.5 --target-y 0.45
```

### 2. 启动并复现本地 HTTP 服务

```bash
eye-contact serve --config configs/default.toml
# 默认只监听回环地址 127.0.0.1:8000
```

另开终端验证：

```bash
curl http://127.0.0.1:8000/health
curl -F image=@out/sample.png -F strength=0.9 http://127.0.0.1:8000/correct
curl -F image=@out/sample.png -F strength=0.9 "http://127.0.0.1:8000/correct?format=png" -o out/service_out.png
```

也可以不预先启动长期服务，用验证器在临时回环端口完成真实 HTTP 往返、检查后端名、状态、输出尺寸与像素变化：

```bash
eye-contact demo --output out/sample.png --gaze-offset -10
python tools/compat_check.py --config configs/default.toml --input out/sample.png --report out/compat-report.json
```

返回码 0 表示全部检查通过。请求格式、响应头、错误码与排错见 [`docs/backend.md`](docs/backend.md)。

### 3. 可选实时摄像头流

安装 OpenCV 可选依赖后，可以启动与单图服务共用同一 `Backend`/`Pipeline` 的 MJPEG 服务：

```bash
python -m pip install -e ".[live]"
eye-contact-live --config configs/default.toml --port 8099 --mirror 0
# 等价源码入口：python tools/live_service.py --config configs/default.toml --port 8099 --mirror 0
```

打开 `http://127.0.0.1:8099/` 可看实时画面，`/debug` 显示原始画面、校正后的眼区对比与统计。MJPEG 端点：

| 端点 | 用途 |
| --- | --- |
| `/stream` | 经当前后端处理的 MJPEG 流，适合 OBS 浏览器源 |
| `/raw.mjpg` | 未处理的摄像头 MJPEG 流 |
| `/debug/stream` | 调试用处理流 |
| `/eyes.jpg` | 最近一帧眼区前后对比图；尚无结果时返回 404 |
| `/stats` | JSON 统计：帧数、错误数、耗时、FPS、后端、当前客户端数等 |
| `/health` | 就绪与后端信息 |

默认 `--camera-backend auto` 在 Windows 使用 DirectShow，其他平台使用 OpenCV 默认后端；可显式选择 `dshow` 或 `default`。没有摄像头时服务仍保持回环可访问，`/stats` 中的 `errors` 会增加、`camera_open` 为 `false`；真实采集、虚拟摄像头和延迟应在目标机器上实测。虚拟摄像头由 OBS 自己管理，本仓库不安装驱动、不自动启动 OBS。

### 4. 切换自定义后端

```bash
eye-contact backends --config examples/custom_backend/config.toml
eye-contact correct --config examples/custom_backend/config.toml --input out/sample.png --output out/marker.png
eye-contact serve --config examples/custom_backend/config.toml
```

示例后端会在输出左上角写入品红色像素标记，用于确认请求确实经过外部后端而非静默回退。最小实现、配置格式与生命周期见 [`examples/custom_backend/README.md`](examples/custom_backend/README.md) 和 [`docs/backend.md`](docs/backend.md)。

## AI 辅助接入与逆向工作流

只看本仓库，任何人都能复现内置服务、演示、测试与实时流。若要分析一个**本机已获授权**的推理实现并把它接入本服务，可按 [`docs/ai-reverse-engineering.md`](docs/ai-reverse-engineering.md) 的分阶段工作流执行；外部后端边界、隔离目录与验收方法见 [`docs/external-backends.md`](docs/external-backends.md)。

可直接交给具备本地文件和终端访问能力的 AI 的任务说明：

```text
请先阅读 README.md、docs/backend.md、docs/external-backends.md 与 docs/ai-reverse-engineering.md。
先运行公开测试和内置服务冒烟，确认基线。然后分析我位于 <AUTHORIZED_LOCAL_TARGET>
的已授权目标，复现其眼神接触能力，并按公开 Backend 契约把适配器写到被 Git 忽略的 local/。
用 tools/compat_check.py 验证真实 HTTP /correct，并启动回环服务。不要修改原目标；不要提交
目标路径、内部标识、二进制、权重、样例、截图或实测报告。
```

这条路径强调四件事：

1. **基线可复现**：先证明公开仓库本身能安装、测试并运行服务；
2. **证据驱动**：用输入输出差分、运行时入口、日志和合成探针验证真实行为，不用猜测代替证据；
3. **私有内容隔离**：目标标识、适配器、配置、样本和报告只写 `local/`，该目录已被 Git 忽略；
4. **可证伪验收**：验证后端名、处理状态、同尺寸输出、可测量像素变化、失败关闭和资源释放。

目标程序及其资源需要使用者在本机提供。公开仓库不替使用者获取或分发第三方软件，也不宣称任何未公开的供应商参数。提示词与验收清单见前述 AI 工作流文档。

## 可选离线训练工具

仓库另提供 `python -m tools.gaze_train`，用于数据准备、本机 Intel GPU（PyTorch XPU）预检、显式训练和冻结测试集评测，方案为“几何候选 + 拒修门控 + 局部残差”（`gated-repair-v2`）。它不改变默认 CLI、HTTP 服务或 `builtin` 后端，不随默认安装启用。

```bash
python -m tools.gaze_train --help
python -m tools.gaze_train prepare --synthetic --subjects 10 --seed 17 --out local/gaze/smoke
```

- `--help`、`prepare` 与导入包不加载 `torch`、不联网；训练环境需额外安装 XPU 版 PyTorch。
- `probe`、`dry-run`、`train`、`evaluate` 只接受 `xpu:N`，缺少 XPU 或仅有 CPU/CUDA 构建时非零退出，不回退设备。
- `train`（含 `--resume`）必须显式传入精确的 `--confirm-train` 才会更新参数。
- 运行数据与检查点写入被 Git 忽略的 `local/gaze/`；公开仓库不附带权重、检查点或真人数据。

数据与权限清单、损失与网络约定、评测指标、排错和启用门槛见 [`docs/training.md`](docs/training.md)。自绘合成数据仅用于工程基线，不等价于获授权的真人质量验收。

## 配置

主配置在 [`configs/default.toml`](configs/default.toml)，外部后端示例在 [`examples/custom_backend/config.toml`](examples/custom_backend/config.toml)。相对路径基于配置文件所在目录解析。

| `[backends.builtin.options]` | 默认值 | 说明 |
| --- | --- | --- |
| `min_confidence` | `0.35` | 虹膜检测置信度下限，低于该值跳过该眼 |
| `max_shift_ratio` | `0.5` | 单次最大位移占眼睛区域半宽的比例，范围 `(0, 0.9]` |

配置文件只决定启动时加载哪个已注册后端；HTTP 请求不能切换或加载代码。

## 项目结构

```text
eye-contact/
├── configs/default.toml           # 默认配置（builtin + 回环服务）
├── src/eye_contact/
│   ├── contracts.py               # Frame / TargetPoint / Backend 等公开契约
│   ├── config.py / registry.py    # TOML 校验与启动期后端加载
│   ├── pipeline.py                # CLI 与服务共用的处理管线
│   ├── backends/builtin.py        # 内置轻量后端
│   ├── detector.py / geometry.py  # 启发式检测与几何校正
│   ├── service.py                 # 单图 HTTP 服务
│   ├── live.py                    # 可选实时摄像头 MJPEG 服务
│   ├── cli.py / __main__.py       # 命令行入口
│   ├── demo.py / io.py            # 合成示例、图像编解码
├── examples/custom_backend/       # 可运行的最小外部后端样例
├── tools/compat_check.py          # 后端无关的真实 HTTP 端到端验证器
├── tools/release_audit.py         # 工作树与 Git 全历史发布审计
├── tools/gaze_train/              # 可选离线训练/评测工具
├── docs/backend.md                # 契约、API、替换与排错
├── docs/external-backends.md      # 外部后端隔离与复现
├── docs/ai-reverse-engineering.md # AI 辅助分析、适配与验收工作流
├── docs/training.md               # 训练/评测说明
├── tests/                         # unittest / pytest 兼容测试
├── ci/github-actions.yml          # 可启用的 CI 工作流模板（多版本测试、审计、打包）
├── CONTRIBUTING.md / SECURITY.md  # 贡献与漏洞报告
├── LICENSE / THIRD_PARTY_NOTICES.md
├── local/                         # 被 Git 忽略：私有适配器、配置、数据与运行产物
└── out/                           # 被 Git 忽略：演示输出
```

## 测试、构建与发布检查

```bash
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
# 或：python -m pytest -q
python tools/release_audit.py
python -m build
```

`release_audit.py` 默认同时检查：

- 工作区中所有受 Git 管理的文件，以及未被忽略的新文件；
- 所有本地 refs 可达的 Git 历史 blob，避免旧提交继续携带泄露内容。

它检查凭据样式、私钥、绝对用户路径、个人邮箱、二进制/模型/图片/日志等发布禁用文件、超大文件，并支持 `--deny-file local/private-terms.txt` 这类**不进入版本控制**的私有词表；报告不会回显命中的词或密钥。公开 CI 模板不携带私有词表。

发布前建议在临时目录做一次干净导出并重新安装验证，确保没有依赖本机 `local/` 才能通过的步骤。仓库提供 `ci/github-actions.yml` 模板；复制到 `.github/workflows/ci.yml`（或通过 GitHub 网页编辑器添加）后，会在 Python 3.11–3.13 上运行测试、审计全部历史并构建 wheel/sdist。启用工作流需要具备 `workflow` scope 的 GitHub 凭据。

## 效果与限制

- `builtin` 是启发式基线：依赖肤色区域与暗区圆斑，侧脸、遮挡、眼镜反光、低光照、深色皮肤、复杂背景都可能失败；失败时返回原图并在 `reason` 说明。
- 校正只移动虹膜/瞳孔区域，不生成眼睑或完整眼球形变，边缘可能不自然，不保证摄影级真实感。
- 训练工具不随仓库附带训练好的权重；默认服务不使用训练模型，公开包不宣称训练效果达标。
- 外部后端的能力、画质、速度和许可由接入方负责；仓库提供契约、样例与验证器，不包含厂商实现或规避检测能力。
- 单图服务验证不等同于实时摄像头、OBS 或长时间稳定性验收；实时路径需在目标硬件上另行测量。

## 隐私与安全

- 所有处理在本地进程完成，代码不含遥测、不上传图片；实时服务只读本地摄像头并提供回环 HTTP。
- 默认服务只监听 `127.0.0.1`；修改 `host` 对外暴露前应自行增加访问控制。
- 服务限制上传字节数、图片边长（8192）与像素数（2000 万），并将同一后端的推理调用串行化。
- 公开仓库不包含真人样例、个人数据、日志、密钥、私有适配器、厂商二进制或权重；`local/`、`out/`、`*.local.*` 与环境/模型/媒体产物均被忽略。
- `release_audit.py` 和测试用于发现意外入库内容，不替代提交前人工审阅；若历史已泄露凭据，应同时轮换凭据并重写历史。

漏洞报告方式见 [`SECURITY.md`](SECURITY.md)，贡献流程见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。

## 免责声明

- 本项目按“现状”提供，不附带任何明示或暗示担保；使用效果与责任由使用者自负。
- 本项目与任何第三方会议软件厂商无关联、未获其授权或背书。接入或研究第三方软件前，请确认你拥有相应授权并遵守适用法律与协议。
- 请勿将本项目用于侵犯他人隐私、规避授权、误导他人或冒充真实注视。

## 许可证

本项目以 MIT License 发布，版权人为 **Royhu**，详见 [`LICENSE`](LICENSE)；第三方依赖与可选组件说明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
