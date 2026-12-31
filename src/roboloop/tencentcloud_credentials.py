"""Personal Tencent Cloud API credential resolution.

Credentials come from explicit environment variables or a per-user JSON
config file; the container STS metadata endpoint is never consulted.
"""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

ENV_SECRET_ID = "TENCENTCLOUD_SECRET_ID"
ENV_SECRET_KEY = "TENCENTCLOUD_SECRET_KEY"
ENV_TOKEN = "TENCENTCLOUD_TOKEN"

CONFIG_PATH = Path.home() / ".config" / "roboloop" / "tencentcloud.json"

_CONFIGURE_HINT = (
    "Run scripts/configure_tencentcloud.py to store personal credentials, "
    "or set TENCENTCLOUD_SECRET_ID and TENCENTCLOUD_SECRET_KEY."
)


class CredentialError(RuntimeError):
    """Raised when personal Tencent Cloud credentials cannot be resolved."""


def _validate_pair(secret_id, secret_key, token, source):
    if not isinstance(secret_id, str) or not isinstance(secret_key, str):
        raise CredentialError(f"{source}: SecretId and SecretKey must be strings.")
    secret_id = secret_id.strip()
    secret_key = secret_key.strip()
    if not secret_id or not secret_key:
        raise CredentialError(f"{source}: SecretId and SecretKey must be non-empty.")
    if token is None:
        token = ""
    if not isinstance(token, str):
        raise CredentialError(f"{source}: Token must be a string.")
    return {"TmpSecretId": secret_id, "TmpSecretKey": secret_key, "Token": token.strip()}


def _check_file_permissions(path: Path) -> None:
    if os.name != "posix":
        return
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise CredentialError(
            f"{path}: credential file must not be readable by group or others "
            f"(mode {mode:o}); run chmod 600 or rerun configure_tencentcloud.py."
        )


def load_credentials(path=None, environ=None):
    """Return {"TmpSecretId", "TmpSecretKey", "Token"} for the personal key.

    Environment variables take precedence. If any of the three credential
    environment variables is set, the SecretId/SecretKey pair must both be
    present and non-blank; there is no fallback to the file in that case.
    Token is empty for long-lived keys.
    """
    environ = os.environ if environ is None else environ
    env_used = any(name in environ for name in (ENV_SECRET_ID, ENV_SECRET_KEY, ENV_TOKEN))
    if env_used:
        return _validate_pair(
            environ.get(ENV_SECRET_ID),
            environ.get(ENV_SECRET_KEY),
            environ.get(ENV_TOKEN),
            "environment",
        )
    path = Path(CONFIG_PATH if path is None else path).expanduser()
    if not path.is_file():
        raise CredentialError(f"No Tencent Cloud credentials configured. {_CONFIGURE_HINT}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CredentialError(f"Cannot read credentials from {path}: {exc}. {_CONFIGURE_HINT}")
    if not isinstance(data, dict):
        raise CredentialError(f"{path}: credential file must contain a JSON object. {_CONFIGURE_HINT}")
    _check_file_permissions(path)
    return _validate_pair(data.get("SecretId"), data.get("SecretKey"), data.get("Token"),
                          str(path))
