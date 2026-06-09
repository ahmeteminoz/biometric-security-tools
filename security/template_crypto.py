"""
Encrypted storage helper for biometric templates.

The encodings file contains face vectors, so binary pickle alone is not enough.
This module wraps the pickle payload with Fernet authenticated encryption.
"""

import os
from pathlib import Path
from typing import Optional


MAGIC = b"BSTPL1\n"
KEY_ENV = "BIOMETRIC_TEMPLATE_KEY"
DEFAULT_KEY_FILE = Path("dataset/template.key")


class TemplateCryptoError(RuntimeError):
    """Raised when encrypted template storage cannot be used."""


def _load_fernet():
    try:
        from cryptography.fernet import Fernet, InvalidToken
    except ImportError as exc:
        raise TemplateCryptoError(
            "cryptography is required for encrypted biometric templates. "
            "Install it with: pip install cryptography"
        ) from exc
    return Fernet, InvalidToken


def _protect_key_file(path: Path) -> None:
    """Best-effort owner-only permissions on platforms that support chmod."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def get_or_create_key(key_file: Optional[str] = None) -> bytes:
    """
    Return the Fernet key used to encrypt template data.

    Production deployments should set BIOMETRIC_TEMPLATE_KEY outside the repo.
    For the lab app, a local key file is generated so the demo remains usable.
    """
    env_key = os.environ.get(KEY_ENV)
    if env_key:
        return env_key.encode("ascii")

    Fernet, _ = _load_fernet()
    path = Path(key_file) if key_file else DEFAULT_KEY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        key = path.read_bytes().strip()
        if not key:
            raise TemplateCryptoError(f"Template key file is empty: {path}")
        return key

    key = Fernet.generate_key()
    path.write_bytes(key + b"\n")
    _protect_key_file(path)
    return key


def encrypt_payload(payload: bytes, key_file: Optional[str] = None) -> bytes:
    """Encrypt a serialized template payload and prepend a format marker."""
    Fernet, _ = _load_fernet()
    token = Fernet(get_or_create_key(key_file)).encrypt(payload)
    return MAGIC + token


def decrypt_payload(blob: bytes, key_file: Optional[str] = None) -> bytes:
    """Decrypt a template blob created by encrypt_payload()."""
    Fernet, InvalidToken = _load_fernet()
    if not blob.startswith(MAGIC):
        raise TemplateCryptoError("Template file is not encrypted")
    token = blob[len(MAGIC):]
    try:
        return Fernet(get_or_create_key(key_file)).decrypt(token)
    except InvalidToken as exc:
        raise TemplateCryptoError(
            "Template file cannot be decrypted. The template key is missing or wrong."
        ) from exc


def is_encrypted(blob: bytes) -> bool:
    """Return True when the file uses the encrypted template format."""
    return blob.startswith(MAGIC)
