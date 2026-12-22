"""Local CLI entry point for running the YOLO Field Operations web demo."""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping, Sequence

from yolo_field_ops.app import create_app
from yolo_field_ops.config import AppConfig

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5000


def _valid_port(raw: str) -> int:
    try:
        port = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Port must be an integer, got {raw!r}") from exc
    if not (1 <= port <= 65535):
        raise argparse.ArgumentTypeError(f"Port must be between 1 and 65535, got {port}")
    return port


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for `python -m yolo_field_ops`."""
    parser = argparse.ArgumentParser(
        prog="python -m yolo_field_ops",
        description="Run the local YOLO Field Operations Flask inspection demo.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help=f"Bind address (default: YOLO_FIELD_HOST or {DEFAULT_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=_valid_port,
        default=None,
        help=f"Bind port (default: YOLO_FIELD_PORT or {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to a local YOLO .pt model file (overrides YOLO_FIELD_MODEL).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Confidence threshold in (0, 1] (default: YOLO_FIELD_CONF or 0.25).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=None,
        help="IOU threshold in (0, 1] (default: YOLO_FIELD_IOU or 0.45).",
    )
    parser.add_argument(
        "--gallery-manifest",
        default=None,
        help="Optional path to a curated sample gallery manifest JSON file.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable Flask debug mode for local development.",
    )
    return parser


def resolve_runtime_options(
    args: argparse.Namespace,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, int, AppConfig]:
    """Resolve host, port, and AppConfig from CLI arguments and environment variables."""
    env = os.environ if environ is None else environ

    raw_host = args.host if args.host is not None else env.get("YOLO_FIELD_HOST", DEFAULT_HOST)
    host = raw_host.strip() or DEFAULT_HOST

    if args.port is not None:
        port = int(args.port)
    else:
        raw_port = env.get("YOLO_FIELD_PORT")
        port = _valid_port(raw_port) if raw_port and raw_port.strip() else DEFAULT_PORT

    cfg = AppConfig.from_env(
        env,
        model_override=args.model,
        conf_override=args.conf,
        iou_override=args.iou,
        gallery_manifest_override=args.gallery_manifest,
    )
    return host, port, cfg


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, construct the Flask app, and start the local server."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        host, port, cfg = resolve_runtime_options(args)
    except (argparse.ArgumentTypeError, ValueError) as exc:
        parser.error(str(exc))
    app = create_app(cfg)
    app.run(host=host, port=port, debug=bool(args.debug))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
