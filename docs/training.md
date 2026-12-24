# 内置模型离线训练与评测说明（gated-repair-v2）

本文档说明 `tools/gaze_train/` 的用途、数据规范、命令、指标与排错。该工具只做
**离线数据准备、预检、显式训练和评测脚本**，不会随默认安装启用，也不改变现有
`eye-contact` CLI、HTTP 服务或 `builtin` 推理后端。

> 重要边界：
> - 默认安装仍只需要 `numpy` 与 `Pillow`；训练环境额外需要 PyTorch XPU 构建。
> - 仓库不包含任何权重、检查点、真人图片、私有适配器或本机绝对路径。
> - 工具只接受本机 Intel `xpu:N` 设备，**禁止回退 CPU/CUDA**；缺少 XPU 环境时
>   `probe`、`dry-run`、`train`、`evaluate` 都会以非零退出并给出诊断。
> - 自绘合成数据只用于验证链路与工程基线，不能替代授权真人的效果验收。
> - 公开仓库不附带训练产物或未发布的本地实验指标；只有用户显式传入 `--confirm-train`
>   才会进入反向与更新，默认服务不会加载或训练该网络。

## 设计边界与外部参考

方案采用**几何候选 + 拒修门控 + 局部 RGB 残差**（`gated-repair-v2`）：先由现有
`BuiltinBackend` 产生固定几何候选 `G`，小型双头卷积网络只预测是否编辑的 logit
`z` 与残差 `R`，候选 `C = clip(G + 0.25·tanh(R), 0, 1)`；推理硬门控拒绝时直接
复制原图。选择理由是仅在眼区做局部修补、保留已有几何位移与限幅，且卷积网络对
Intel 集显显存与 XPU 算子更友好。

以下为公开资料与授权边界（仅作设计参照，未实测竞品、未复制代码或权重）：

| 参考 | 链接 | 采纳或否决要点 |
| --- | --- | --- |
| NVIDIA Broadcast Eye Contact | https://www.nvidia.com/en-us/geforce/news/jan-2023-nvidia-broadcast-update/ | 采纳“偏离过大退出校正”的拒修思路；产品本身不能替代本机训练脚本。 |
| Windows Studio Effects | https://support.microsoft.com/en-us/windows/ai/ai-features/windows-studio-effects | 采纳轻度修正与分档思路；不追求提词器/头姿重建，系统 NPU 功能不是本工具要求的 GPU 训练。 |
| ECC-Net 论文 | https://arxiv.org/abs/1906.05378 | 采纳单目局部修补、外观保留与成对监督；自绘数据不等价于论文的写实合成。 |
| DeepWarp 复现 | https://github.com/BlueWinters/DeepWarp | 采纳“几何粗结果 + 局部修补”分工；不移植旧框架，不假定样例/权重可再分发。 |
| STED-gaze | https://github.com/zhengyuf/STED-gaze | 采纳校正与评估分离；全脸生成改动区域过大且许可/权重发布需另核，不接入。 |
| Columbia Gaze | https://www.cs.columbia.edu/~brian/projects/columbia_gaze.html | 页面限定非商业使用，仅作获准的研究对照，不作为默认训练/发布数据。 |
| MPIIGaze | https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/appearance-based-gaze-estimation-in-the-wild | 页面标注 CC BY-NC-SA 4.0 仅非商业科研；不直接导入，不用视线标签冒充修正图。 |

## 运行环境与 Intel GPU

在仓库根使用独立虚拟环境，不改系统 Python、不自动安装驱动。下面命令中的相对路径
都相对于仓库根；只允许安装依赖时联网：

```powershell
py -3.11 -m venv local/.venv
$py = 'local/.venv/Scripts/python.exe'
& $py -m pip install -e .
& $py -m pip install -r tools/gaze_train/requirements-xpu.txt
& $py -m tools.gaze_train probe --device xpu:0
& $py -m tools.gaze_train prepare --synthetic --subjects 10 --seed 17 --out local/gaze/smoke
& $py -m tools.gaze_train dry-run --device xpu:0 --pairs local/gaze/smoke/pairs.jsonl
```

若没有 `py` 启动器，请用本机对应的 Python 3.11 解释器创建同一虚拟环境。
`requirements-xpu.txt` 使用 `--index-url` 只指向官方 XPU 索引（不叠加 PyPI 或
第三方源）并固定 `torch==2.11.0+xpu`；若 pip 报缺少传递依赖，请按官方指引在同一
解释器预装对应版本，不要添加额外索引。参考：
[PyTorch XPU 指南](https://docs.pytorch.org/docs/2.11/notes/get_start_xpu.html)、
[官方 XPU 索引](https://download.pytorch.org/whl/xpu/torch/)。

- 无子命令只显示帮助；`--help`、`prepare` 与 `import tools.gaze_train` 不会导入 torch。
- 配置默认按工具自身位置读取 `tools/gaze_train/defaults.toml`，可用 `--config`
  显式替换，不读取线上 `AppConfig`；禁止参数缩写。
- `probe` 在所选设备分配 FP32 张量做已知矩阵计算、同步并校验结果，输出 JSON
  （Python、torch 构建、设备名、索引、同步计算值），没有同步计算证据不能视为通过。
- `dry-run` 复用同一 XPU 校验，只做 `eval` + `inference_mode` 前向一个小批，报告
  形状、有限损失、`updates: 0`、参数不变、拒修分支逐像素等于 `S`、编辑区外变化为 0，
  不创建优化器或运行文件。

## 数据准备

### 自绘合成（默认）

`prepare --synthetic` 使用 NumPy/Pillow 参数化绘制同一模板的成对视差（只改变视线），
不联网、不需要 torch。种子 17 的默认配置为 10 个匿名身份 × 6 对 = 60 对，按身份
确定性洗牌后 8:1:1 划分为 48/6/6 对：

> 10 个身份只适合快速冒烟：验证/测试各只有 1 个身份，硬门控指标抖动很大。做
> 可复现的工程对比时建议用 `prepare --synthetic --subjects 120` 或 `180` 生成更多
> 独立身份，并始终只用验证集选优、冻结测试集只做最终报告。

| kind | edit | 说明 |
| --- | --- | --- |
| `small_left` / `small_right` / `small_vertical` | 1 | 小幅左、右、垂直偏视；目标为同模板直视帧。 |
| `front` | 0 | 直视原样负例，目标与原图像素相等。 |
| `closed` | 0 | 闭眼/遮挡原样负例，目标与原图像素相等。 |
| `large_side` | 0 | 明显侧视原样负例，目标与原图像素相等。 |

`prepare` 输出到 `--out` 指定的**新目录**（拒绝覆盖已有路径；若位于仓库内只允许
`local/gaze/` 等忽略目录，否则请写到仓库外临时目录）：`pairs.jsonl`（UTF-8）、
`summary.json` 与 `images/` 下配套 PNG。相同环境重复生成的清单和解码像素一致。
每条清单记录包含：

`schema, pair_id, subject_id, session_id, source, target, kind, edit, origin,
rights_id, allowed_use, rights_status, split, source_size, target_size,
source_sha256, target_sha256, eye_boxes, target_iris_xy`

其中 `source_sha256`/`target_sha256` 为解码后 RGB 像素与尺寸的摘要；合成记录附带
整帧像素坐标的独立眼框 `eye_boxes`（每对 2 个 `[x0,y0,x1,y1]`）与
`target_iris_xy`（闭眼中心可为 `null`）。重复 `pair_id`、同一身份跨集合、或同一
像素摘要跨 train/val/test 出现都会被非零退出拒绝。

### 本地导入已授权真人对

`prepare --input <配对标清单.jsonl> --rights <本地权限表.json> --out <新目录>` 只接收
已配准、同尺寸、明确授权的本地文件，不写采集器、不读摄像头、不联网。

输入 JSONL 每行字段：`pair_id, subject_id, session_id, source, target, kind, edit,
origin, rights_id`，可选 `eye_boxes`、`target_iris_xy`。`origin` 必须为 `human`；
`kind` 与 `edit` 必须符合上表；路径必须是相对清单目录的相对路径，拒绝绝对路径、
URL、`..` 越界和链接逃逸；坏图、尺寸不一致、正例目标与原图相同、负例目标与原图
不相同都会非零退出。

权限表格式（仅匿名 ID；实际同意/撤回记录自行在本地保管）：

```json
{
  "schema": "gaze-rights-v1",
  "rights": {
    "rights-001": {
      "subject_id": "anon-001",
      "status": "granted",
      "allowed_use": ["train", "eval"]
    }
  }
}
```

- `status` 只接受 `granted`/`withdrawn`；撤回记录禁止进入任何数据准备。
- `allowed_use` 取值来自 `train`、`eval`、`release`；`train`/`val` 组要求包含
  `train`，`test` 组要求包含 `eval`。只准评估的样本若被分到 `train`/`val` 会报错
  中止，不允许进入训练集。
- 下游 `dry-run`/`train`/`evaluate` 会重新校验清单权限字段、标签与解码摘要，不只
  信任单个布尔值；`train`/`dry-run` 只读取 train/val，`evaluate` 才读取 test。
- `prepare --input --rights` 会把本地权限表副本 `rights.json` 与清单一起写入输出
  目录，并在 `summary.json` 记录 `rights_sha256`。下游每次加载清单都会重新读取
  该权限表，按 `rights_id` 核对 `subject_id`、`status` 与 `allowed_use`；权限表
  缺失、被改为 `withdrawn` 或字段不一致都会非零退出。发生撤回时应停止使用该
  数据集（或更新数据集内权限表使其被拒绝），并隔离衍生检查点。
- 没有人工眼框标注的记录可用于训练，但**不能用于验证选优或正式质量验收**；不允
  许用模型预测框冒充真值。下游读取时若某记录缺标注，该组评测会标记不可评估。

## 几何候选、ROI 与网络（roi-v1）

1. **冻结几何候选。** 用 `BuiltinBackend` 默认参数（`min_confidence=0.35,
   max_shift_ratio=0.5, strength=1, target=None`）从原图 `S` 生成候选 `G` 与逐眼
   metadata；离线再用确定性 `detect(S)` 按横坐标与 `iris_before` 核对、取半径重建
   半轴 `rx=max(4, 2.2r)、ry=max(2.5, 1.25r)`，不修改公共接口。定位不符、未检出、
   重叠或超出图像边界的眼不编辑，并在候选统计中记录原因；漏检的正例保留在分母中
   计为漏修，不强迫网络重画；可靠定位的直视负例即使 `G=S` 也可用于拒修分类。
2. **ROI 与掩膜。** 以固定区域中心取带 25% 上下文的矩形，同变换采样 `S/G/T` 到
   宽 96 高 48 的 `[0,1]` FP32；遮罩 `M` 在原椭圆内向边缘衰减、外部严格为 0；
   网络输入仅为 `concat(S_rgb, G_rgb, M)`（`N×7×48×96`），左右眼共享权重。
   `T` 与 `edit` 只作监督；仅替换 `T` 不会改变输入特征。回贴只赋值原尺寸掩膜内
   像素，编辑区外像素差必须为 0。默认配置即 `roi-v1`；如用 `--config` 覆盖
   `roi.width/height/context/edge_fade` 或 `baseline.*`，裁剪、掩膜、回贴、
   训练、验证与评测会统一使用该配置，且这些值会写入检查点 `network_config`
   参与兼容校验。
3. **网络与合成。** 两层 3×3 卷积+ReLU 步长 2 编码（32/48/96 通道）。门控分支
   先做 96→16 的 1×1 卷积投影，将编码特征池化到 4×8 空间网格后展平接线性层，
   输出每眼编辑 logit `z`，以保留虹膜位置等空间信息；v1 检查点与 v2 不兼容。
   最近邻上采样 + 跳连卷积解码，解码激活使用 `LeakyReLU(0.1)`，避免零初始化
   残差头配合 ReLU 时神经元死亡、残差恒为 0；图像头输出残差 `R`（零初始化，
   初始 `C=G`）。训练在 ROI 网格上计算 `C=clip(G+0.25·tanh(R),0,1)` 的损失；
   推理只把增量 `C-G` 上采样后叠加到全分辨率 `G` 上（`R=0` 时逐像素保留原
   几何候选）。推理硬拒修：无有效移动或 `sigmoid(z)<gate_threshold` 时直接
   复制 `S`，否则以 `M` 融合修复结果。默认 `gate_threshold=0.3`（验证集扫描中
   负例误改帧数不高于 0.5 阈值，同时提高边界正例召回；0.5 作为更保守备选）。
4. **损失与增强。** `L = L_roi + 0.2·L_edge + 1.0·BCEWithLogits(z, edit) +
   0.05·L_keep`；`L_roi` 为软合成对 `T` 的掩膜内 RGB L1，`L_edge` 为相邻像素一阶
   差分与目标差的 L1，`L_keep` 仅对负例衡量相对 `S` 的改动，均按有效像素与通道数
   归一；空负例项置零，空有效掩膜拒绝。只在训练集做训练期成对同步增强：水平翻转
   （与左右眼坐标镜像对应）和同一颜色仿射同时作用于 `S/G/T`，验证/测试集不增强。
   训练批次按正负眼样本各半平衡采样，避免恒等复制靠背景占优。
   `L_roi`/`L_edge` 已用 `T=S` 对称约束负例，`L_keep` 只是轻量的拒修侧稳定项；
   默认权重从早期 `keep=0.5, gate=0.2` 调整为 `keep=0.05, gate=1.0`，避免单边
   负例惩罚压过门控 BCE 与正例修复收益、导致门控塌缩成全部拒修。

## 训练、早停与恢复

`train` 包括传 `--resume` 都必须显式传入精确的 `--confirm-train` 标志；配置或
环境变量不能代签，未确认时会在初始化设备和运行目录之前拒绝：

```powershell
& $py -m tools.gaze_train train `
  --pairs local/gaze/smoke/pairs.jsonl `
  --run-id smoke-001 `
  --confirm-train
# 恢复（同运行目录下自有 last.pt/best.pt）
& $py -m tools.gaze_train train `
  --pairs local/gaze/smoke/pairs.jsonl `
  --run-id smoke-001 `
  --resume local/gaze/runs/smoke-001/last.pt `
  --confirm-train
```

只有显式训练会写入 `local/gaze/runs/<run_id>/`：`config.json`、`run.json`（环境、
清单摘要与候选统计）、逐轮 `metrics.jsonl`、以及原子替换的 `last.pt`/`best.pt`。
训练配置默认从零初始化、单卡 FP32 eager、`batch_size=8`（只眼）、`num_workers=0`、
AdamW（`lr=1e-3, weight_decay=1e-4, foreach=False, fused=False`）、最多 60 轮、
验证连续 15 轮无改善早停。每轮用 `eval` + `inference_mode` 在验证集按实际硬门控
计算正例参考眼区 MAE 与负例误改率。选优先约束负例误改率不超过 5%，再在可行轮次
中最小化正例 MAE；不可行轮次的分数为 `1 + MAE + 负例误改率`，不会压过可行轮次，
平分保留更早轮次。

训练/恢复/验证全程检查模型参数、缓冲、输入标签、输出、损失、梯度、优化器动量
均位于所选 `xpu:N` 且为有限值；空梯度、非有限值、算子回退告警、OOM 或设备错误
都会非零退出，不重试 CPU（AdamW 的 0 维 CPU `step` 标量计数单独允许并校验
有限性，动量张量仍必须在 XPU）。首次更新失败且尚未产生检查点时会清理本次新建
的运行目录，避免留下阻塞重跑的半成品目录。`--resume` 只信任当前运行目录内的
本地 `.pt`，以
`weights_only=True` 加载并严格校验 `checkpoint_schema`、模型/预处理版本、
`network_config`、数据清单摘要、种子与 `run_id`，不匹配或运行目录已存在时拒绝
覆盖；兼容时从下一完整轮继续。`evaluate` 只读指定检查点，不自动寻找或下载。

## 评测命令与指标

```powershell
& $py -m tools.gaze_train evaluate `
  --pairs local/gaze/smoke/pairs.jsonl `
  --checkpoint local/gaze/runs/smoke-001/best.pt `
  --split test
```

`evaluate` 要求检查点位于受信任的本地运行目录 `local/gaze/runs/<run_id>/`，且与
给定清单同版本预处理与数据摘要；只支持 `--split val` 或 `test`（正式结论只使用
冻结的 test 集），分组 JSON 写入 checkpoint 同目录的 `evaluate_<split>.json`。
在同一帧上对照未改原图 `S`、完整默认几何 `G` 和新模型 `Y`：

- **正例**：分母使用独立参考眼区（合成标注或人工眼框，不用候选检测掩膜），算
  `[0,1]` RGB MAE；漏检按 `Y=S` 计入误差。逐人计算后做受试者宏平均，并按来源、
  `kind` 与匿名身份分层。另报候选对/眼覆盖率、候选眼拒修率、单眼编辑比例、归一化
  中心误差中位数（盲测输出虹膜中心到参考中心距离除以眼宽）与标注覆盖率。
- **负例**：以任一通道发生改动的帧数 / 总负例数计误改率；另报硬拒修违规帧数与
  编辑掩膜外变化像素数。
- 缺少独立眼框标注、空组、缺少正例或负例时，对应分组标记 `evaluable: false` 并
  列出原因，不会把空组按 0 分处理；没有标注不报视线角度或伪造分数。仅有自绘数据
  只作为工程基线，不能作为正式效果验收依据。

### 未来启用门槛（不是本次脚本验收或实测成绩）

建议首轮门槛：独立授权真人测试至少 10 人、每人至少 10 对正例和 10 对原样负例；
正例候选覆盖 ≥80%；新模型正例眼区 MAE 相对原图和几何各降低 ≥10%；归一化中心
误差不劣于几何；负例误改率 ≤5%；硬拒修、零强度与编辑区外变化像素均为 0；基线
误差为 0 时保持 0。盲看成对图记录重影、眼色漂移与双眼不一致。达标且许可审核通过
后才另立接入任务，经独立 `Backend` 工厂、显式配置与自备 `resource_dir` 灰度，
校验权重来源/版本/摘要；回滚只需切回 `builtin`。

## 排错

- **`无法导入 torch` 或 `不是 XPU 构建`**：确认使用独立训练环境解释器并安装
  `tools/gaze_train/requirements-xpu.txt` 固定的 `torch==2.11.0+xpu`；默认系统
  Python 上的 CPU wheel 会被明确拒绝。
- **`is_available()` 为 False / 索引越界 / 设备名非 Intel**：按顺序检查解释器与
  wheel、[Intel GPU 驱动前置条件](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu.html)、
  `xpu:N` 索引与失败算子；不按显示设备序号猜测，不回退其他设备。
- **显存不足**：先手动把批量从 8 降到 4 或 2 重试；不要改用 CPU。算子回退/未实现
  告警会中止并保留诊断。
- **数据错误**：检查相对路径、权限表 `rights_id`/状态/允许用途、标签 `kind` 与
  `edit`、负例目标是否逐像素等于原图、是否有重复 ID 或跨集合复用像素。
- **恢复/评测被拒**：确认检查点位于 `local/gaze/runs/<run_id>/`、模型/预处理版本、
  配置、种子与 `pairs.jsonl` 摘要一致，且不是损坏或非本地文件。

## 隐私与发布

- 仓库只提交通用脚本、配置与文档；`local/` 已被 Git 忽略，用于本机虚拟环境、
  本地数据与运行产物，不要把个人图片、权限表、检查点或机器路径加入提交。
- 真人样本必须自愿、匿名化并单独保存同意/撤回与清理记录；撤回后剔除关联样本并
  隔离衍生检查点；训练、评测、权重发布分别确认，默认禁止再分发。
- 自绘合成、导入图片与第三方公开数据集的许可各自独立；工具检查记录不替代法律审核。
