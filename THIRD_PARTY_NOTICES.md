# Third-Party Notices

This project does not bundle any third-party model weights, datasets, or vendor
files. At runtime the default installation depends on the following general
purpose libraries:

| Component | Use | License / Homepage |
| --- | --- | --- |
| NumPy | Array math for image processing and heuristics | BSD-3-Clause, https://numpy.org/ |
| Pillow | Image decoding/encoding and synthetic drawing | MIT-CMU (HPND), https://python-pillow.org/ |
| Python standard library | CLI, HTTP service, TOML parsing, tests (`unittest`) | PSF License, https://www.python.org/ |

Optional live-service dependency (installed only with `.[live]`):

| Component | Use | License / Homepage |
| --- | --- | --- |
| OpenCV (opencv-python-headless) | Camera capture, image resizing, JPEG/MJPEG encoding | Apache-2.0, https://opencv.org/ |

Optional development/packaging dependencies (not required at runtime):

| Component | Use | License / Homepage |
| --- | --- | --- |
| pytest | Optional test runner (tests also run with stdlib `unittest`) | MIT, https://pytest.org/ |
| build / setuptools / wheel | Building and checking distribution archives | MIT / PSF-style, https://pypi.org/project/build/ |

Optional offline training dependency (only inside a separate Intel GPU training
environment; not installed or imported by the default package, CLI, HTTP service
or `prepare`):

| Component | Use | License / Homepage |
| --- | --- | --- |
| PyTorch (XPU build) | Optional offline training/evaluation scripts in `tools/gaze_train/` | BSD-3-Clause, https://pytorch.org/ |

The pinned XPU environment in `tools/gaze_train/requirements-xpu.txt` also pulls
Intel runtime libraries transitively from the official PyTorch XPU index. Their
licenses ship with the installed packages and must be reviewed in the training
environment; they are not redistributed by this repository.

The synthetic portrait generator in `src/eye_contact/demo.py` creates images
from code and uses no external portraits or datasets.

`tools/gaze_train/` does not bundle any weights, checkpoints, human images or
third-party datasets. If you import locally authorized human pairs or public
datasets, their licenses (for example non-commercial research terms and separate
weight/redistribution permissions) remain your responsibility; review
`docs/training.md` before training or redistributing any derived checkpoint.

If you register an external backend, its code, model weights, and any resources
placed under `app.resource_dir` are your responsibility; verify their licenses
and record them in `models/manifest.toml` before redistribution.
