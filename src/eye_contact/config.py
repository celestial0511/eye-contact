"""TOML configuration loading and validation."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from .contracts import BackendNotFoundError, ContractError, CorrectionRequest

DEFAULT_CONFIG_MAPPING: dict[str, Any] = {
    "app": {
        "backend": "builtin",
        "default_strength": 1.0,
    },
    "service": {
        "host": "127.0.0.1",
        "port": 8000,
        "max_upload_bytes": 10 * 1024 * 1024,
    },
    "backends": {
        "builtin": {
            "factory": "eye_contact.backends.builtin:BuiltinBackend",
        }
    },
}


def default_config() -> "AppConfig":
    return AppConfig.from_mapping(DEFAULT_CONFIG_MAPPING)


@dataclass(frozen=True)
class BackendSpec:
    name: str
    factory: str
    extra_sys_path: tuple[str, ...] = ()
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ContractError("backend name must be a non-empty string")
        if not isinstance(self.factory, str) or ":" not in self.factory:
            raise ContractError(
                f"backends.{self.name}.factory must use 'module:Object' form"
            )
        module, _, attr = self.factory.partition(":")
        if not module.strip() or not attr.strip():
            raise ContractError(
                f"backends.{self.name}.factory must use 'module:Object' form"
            )
        paths = tuple(str(item) for item in self.extra_sys_path)
        object.__setattr__(self, "extra_sys_path", paths)
        object.__setattr__(self, "options", dict(self.options))


@dataclass(frozen=True)
class ServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    max_upload_bytes: int = 10 * 1024 * 1024

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ContractError("service.host must be a non-empty string")
        port = self.port
        if isinstance(port, bool) or not isinstance(port, int):
            raise ContractError("service.port must be an integer")
        if not 0 <= port <= 65535:
            raise ContractError("service.port must be within 0..65535")
        max_bytes = self.max_upload_bytes
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
            raise ContractError("service.max_upload_bytes must be an integer")
        if max_bytes <= 0:
            raise ContractError("service.max_upload_bytes must be positive")


@dataclass(frozen=True)
class AppConfig:
    backend: str
    default_strength: float
    service: ServiceConfig
    backends: Mapping[str, BackendSpec]
    resource_dir: Path | None = None
    config_path: Path | None = None

    @property
    def base_dir(self) -> Path | None:
        return self.config_path.parent if self.config_path is not None else None

    def backend_spec(self, name: str | None = None) -> BackendSpec:
        key = name if name is not None else self.backend
        try:
            return self.backends[key]
        except KeyError:
            configured = ", ".join(sorted(self.backends)) or "(none)"
            raise BackendNotFoundError(
                f"unknown backend {key!r}; configured backends: {configured}"
            ) from None

    def with_backend(self, name: str) -> "AppConfig":
        self.backend_spec(name)
        return replace(self, backend=name)

    @classmethod
    def from_file(cls, path: str | Path) -> "AppConfig":
        resolved = Path(path).expanduser().resolve()
        try:
            raw = resolved.read_bytes()
        except OSError as exc:
            raise ContractError(f"cannot read config {resolved}: {exc}") from exc
        try:
            data = tomllib.loads(raw.decode("utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise ContractError(f"invalid TOML in {resolved}: {exc}") from exc
        return cls.from_mapping(data, base_dir=resolved.parent, config_path=resolved)

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
        *,
        base_dir: Path | None = None,
        config_path: Path | None = None,
    ) -> "AppConfig":
        if not isinstance(data, Mapping):
            raise ContractError("config root must be a table")

        app = data.get("app", {})
        if not isinstance(app, Mapping):
            raise ContractError("[app] must be a table")
        backend = app.get("backend", "builtin")
        if not isinstance(backend, str) or not backend.strip():
            raise ContractError("app.backend must be a non-empty string")

        try:
            request = CorrectionRequest(strength=app.get("default_strength", 1.0))
        except ContractError as exc:
            raise ContractError(f"app.default_strength invalid: {exc}") from exc

        resource_raw = app.get("resource_dir")
        resource_dir: Path | None = None
        if resource_raw is not None:
            if not isinstance(resource_raw, str) or not resource_raw.strip():
                raise ContractError("app.resource_dir must be a non-empty string")
            candidate = Path(resource_raw).expanduser()
            if not candidate.is_absolute() and base_dir is not None:
                candidate = base_dir / candidate
            if candidate.is_absolute():
                candidate = candidate.resolve()
            resource_dir = candidate

        service_data = data.get("service", {})
        if not isinstance(service_data, Mapping):
            raise ContractError("[service] must be a table")
        service = ServiceConfig(
            host=service_data.get("host", "127.0.0.1"),
            port=service_data.get("port", 8000),
            max_upload_bytes=service_data.get(
                "max_upload_bytes", 10 * 1024 * 1024
            ),
        )

        backends_raw = data.get("backends")
        if backends_raw is None:
            backends_raw = DEFAULT_CONFIG_MAPPING["backends"]
        if not isinstance(backends_raw, Mapping):
            raise ContractError("[backends] must be a table")
        backends: dict[str, BackendSpec] = {}
        for name, spec_data in backends_raw.items():
            if not isinstance(name, str) or not name.strip():
                raise ContractError("backend names must be non-empty strings")
            if not isinstance(spec_data, Mapping):
                raise ContractError(f"[backends.{name}] must be a table")
            factory = spec_data.get("factory")
            if not isinstance(factory, str):
                raise ContractError(f"backends.{name}.factory is required")
            extra_raw = spec_data.get("extra_sys_path", [])
            if not isinstance(extra_raw, list) or not all(
                isinstance(item, str) and item.strip() for item in extra_raw
            ):
                raise ContractError(
                    f"backends.{name}.extra_sys_path must be a list of paths"
                )
            options = spec_data.get("options", {})
            if not isinstance(options, Mapping):
                raise ContractError(f"backends.{name}.options must be a table")
            backends[name] = BackendSpec(
                name=name,
                factory=factory,
                extra_sys_path=tuple(extra_raw),
                options=options,
            )

        config = cls(
            backend=backend,
            default_strength=request.strength,
            service=service,
            backends=backends,
            resource_dir=resource_dir,
            config_path=Path(config_path) if config_path is not None else None,
        )
        config.backend_spec()
        return config
