"""Startup-only backend registry. Requests never import or select code."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from .config import AppConfig, BackendSpec
from .contracts import Backend, BackendUnavailableError


class BackendRegistry:
    def __init__(self, config: AppConfig) -> None:
        self._config = config

    @property
    def config(self) -> AppConfig:
        return self._config

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._config.backends))

    def _resolve_extra_paths(self, spec: BackendSpec) -> None:
        base = self._config.base_dir
        for entry in spec.extra_sys_path:
            path = Path(entry).expanduser()
            if not path.is_absolute():
                if base is None:
                    raise BackendUnavailableError(
                        f"backend {spec.name!r}: relative extra_sys_path {entry!r} "
                        "requires a config loaded from a file"
                    )
                path = base / path
            path = path.resolve()
            if not path.is_dir():
                raise BackendUnavailableError(
                    f"backend {spec.name!r}: extra_sys_path is not a directory: {path}"
                )
            text = str(path)
            if text not in sys.path:
                sys.path.insert(0, text)

    def create(self, name: str | None = None) -> Backend:
        spec = self._config.backend_spec(name)
        self._resolve_extra_paths(spec)
        module_name, _, attr_name = spec.factory.partition(":")
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - startup boundary
            raise BackendUnavailableError(
                f"cannot import backend factory {spec.factory!r}: {exc}"
            ) from exc
        try:
            factory = getattr(module, attr_name)
        except AttributeError as exc:
            raise BackendUnavailableError(
                f"backend factory {spec.factory!r} has no attribute {attr_name!r}"
            ) from exc
        if not callable(factory):
            raise BackendUnavailableError(
                f"backend factory {spec.factory!r} is not callable"
            )
        try:
            backend = factory(
                resource_dir=self._config.resource_dir,
                options=spec.options,
            )
        except Exception as exc:  # noqa: BLE001 - startup boundary
            raise BackendUnavailableError(
                f"backend {spec.name!r} could not be constructed: {exc}"
            ) from exc
        if not isinstance(backend, Backend):
            raise BackendUnavailableError(
                f"backend {spec.name!r} must be an instance of eye_contact Backend"
            )
        if not getattr(backend, "name", None) or backend.name == Backend.name:
            backend.name = spec.name
        try:
            backend.load()
        except Exception as exc:  # noqa: BLE001 - startup boundary
            try:
                backend.close()
            except Exception:  # noqa: BLE001 - best effort cleanup
                pass
            raise BackendUnavailableError(
                f"backend {spec.name!r} failed to load: {exc}"
            ) from exc
        return backend
