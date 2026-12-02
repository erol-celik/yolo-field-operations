"""Tests for the local demo CLI entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from yolo_field_ops.__main__ import build_parser, main, resolve_runtime_options


def test_cli_defaults_use_localhost_and_port_5000(clean_env: pytest.MonkeyPatch) -> None:
    parser = build_parser()
    args = parser.parse_args([])
    host, port, cfg = resolve_runtime_options(args)

    assert host == "127.0.0.1"
    assert port == 5000
    assert cfg.model_path is None
    assert cfg.confidence_threshold == pytest.approx(0.25)
    assert cfg.iou_threshold == pytest.approx(0.45)


def test_cli_model_and_host_port_override_env(
    clean_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clean_env.setenv("YOLO_FIELD_MODEL", "from_env.pt")
    clean_env.setenv("YOLO_FIELD_HOST", "0.0.0.0")
    clean_env.setenv("YOLO_FIELD_PORT", "8080")

    cli_model = tmp_path / "custom.pt"
    cli_model.write_bytes(b"weights")

    parser = build_parser()
    args = parser.parse_args(
        [
            "--host",
            "127.0.0.1",
            "--port",
            "5055",
            "--model",
            str(cli_model),
            "--conf",
            "0.4",
            "--iou",
            "0.6",
        ]
    )
    host, port, cfg = resolve_runtime_options(args)

    assert host == "127.0.0.1"
    assert port == 5055
    assert cfg.model_path == str(cli_model)
    assert cfg.model_status == "configured"
    assert cfg.confidence_threshold == pytest.approx(0.4)
    assert cfg.iou_threshold == pytest.approx(0.6)


def test_cli_main_passes_resolved_host_port_and_model_to_server(
    clean_env: pytest.MonkeyPatch,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_run(self: Any, *, host: str, port: int, debug: bool) -> None:
        captured["host"] = host
        captured["port"] = port
        captured["debug"] = debug
        captured["model_path"] = self.config["APP_CONFIG"].model_path

    from flask import Flask

    monkeypatch.setattr(Flask, "run", _fake_run)

    exit_code = main(["--port", "5123", "--model", "weights/test.pt"])
    assert exit_code == 0
    assert captured == {
        "host": "127.0.0.1",
        "port": 5123,
        "debug": False,
        "model_path": "weights/test.pt",
    }
