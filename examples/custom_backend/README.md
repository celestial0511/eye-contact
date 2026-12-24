# 自定义后端最小示例

`MarkerBackend` 是一个仅用于验证注册与切换流程的示例后端：它把输出图像左上角
的 `marker_size × marker_size` 像素写成 `marker_color`（默认品红 `[255,0,255]`），
并返回 `status="corrected"`。测试通过该标记确认请求确实由示例后端处理，而不是
静默回退到内置后端。

## 运行

在项目根目录（安装后也可在任意目录）执行：

```bash
eye-contact backends --config examples/custom_backend/config.toml
eye-contact demo --output out/sample.png
eye-contact correct --config examples/custom_backend/config.toml \
  --input out/sample.png --output out/marker.png
eye-contact serve --config examples/custom_backend/config.toml
# 示例配置监听 http://127.0.0.1:8081（内置默认配置才是 8000）
curl http://127.0.0.1:8081/health
curl -F image=@out/sample.png -F strength=0.8 http://127.0.0.1:8081/correct
```

配置中 `extra_sys_path = ["../.."]` 相对本目录解析到项目根，从而可导入
`examples.custom_backend.backend`。切换到自己的后端时，可复制本目录结构：

1. 新建 `backend.py`，继承 `eye_contact.contracts.Backend`，实现 `_load` /
   `_process` / `_close`；
2. 在配置的 `[backends.<name>]` 中填写 `factory = "模块路径:类名"`，必要时加
   `extra_sys_path` 与 `options`；
3. 将 `[app] backend` 改为 `<name>`；
4. 重新运行 `eye-contact backends`、`correct`、`serve` 验证。

完整契约见 `docs/backend.md`。
