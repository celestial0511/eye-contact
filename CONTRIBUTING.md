# 参与贡献

感谢你改进 `eye-contact`。本项目优先接受范围清晰、可复现、不会引入私有资源的修复与增强。

## 开发环境

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python -m pytest -q
```

需要验证实时服务时安装 OpenCV 可选依赖：

```bash
python -m pip install -e ".[dev,live]"
```

没有真实摄像头也可以运行实时服务的回环与无摄像头诊断测试；涉及真实摄像头、DirectShow 或 OBS 的改动，请在 Pull Request 中写明测试平台、硬件和实际观察结果。

## 提交前检查

```bash
python tools/release_audit.py
python -m build
```

`release_audit.py` 同时检查工作区文件与所有可达 Git 历史。若你在本机维护了私有词表，可额外执行：

```bash
python tools/release_audit.py --deny-file local/private-terms.txt
```

仓库提供 [`ci/github-actions.yml`](ci/github-actions.yml) 工作流模板：复制到 `.github/workflows/ci.yml` 后，GitHub Actions 会在 Python 3.11、3.12、3.13 与 Windows 3.11 上运行测试、发布审计与打包验证，并额外运行需要 CPU 版 PyTorch 的训练控制流测试。仓库所有者可在具备 `workflow` scope 的凭据下通过本地 Git 或 GitHub 网页编辑器启用它。

## 代码约定

- 默认运行时保持只依赖 `numpy` 与 `Pillow`；新增依赖先说明用途并更新 `pyproject.toml` 与 `THIRD_PARTY_NOTICES.md`。
- 新后端实现 `eye_contact.contracts.Backend`，测试真实错误路径；`skipped` / `passthrough` 输出必须与输入逐像素一致。
- HTTP 请求不能选择或加载后端代码；配置与工厂导入仅发生在启动时。
- 保持服务默认只绑定回环地址；上传大小、图片尺寸与异常连接隔离需要回归测试。
- 评论、日志与测试夹具使用通用合成内容；避免把外部目标标识、个人路径或私有参数写进公开测试。
- 文档中的命令要在干净环境跑通；效果描述以实际测量为限。

## 不进入公开仓库的内容

- `local/`、`out/`、`*.local.*`、`.env*`、密钥/证书、虚拟环境与缓存；
- 第三方二进制、DLL、模型权重、检查点、数据集、真实人像、截图、日志与私有报告；
- 本机绝对路径、内部模块或类名、参数表、目标报告等无法从公开来源复现的内容；
- 历史提交里的同类内容同样属于泄露，单纯删除当前文件不够。

外部后端、AI 辅助分析与发布清理流程见 [`docs/external-backends.md`](docs/external-backends.md) 和 [`docs/ai-reverse-engineering.md`](docs/ai-reverse-engineering.md)。

## Pull Request

1. 描述问题、复现步骤与改动范围；
2. 标明新增测试及实际运行的命令；
3. 说明对 CLI、HTTP API、配置兼容性与隐私边界的影响；
4. 涉及依赖、权重、数据或示例素材时说明来源与许可证；
5. 由仓库所有者决定是否重写历史或更新远端，普通贡献者不要强推共享分支。

漏洞请按 [`SECURITY.md`](SECURITY.md) 私下报告，不要在公开 Issue 中贴敏感内容。
