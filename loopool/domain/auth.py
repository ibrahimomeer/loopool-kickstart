"""Player accounts: passwords hashed on the server, and session tokens so a phone never has to keep the password.

The phone sends the password once, over the connection it uses for everything else (use HTTPS in front of the server),
when an account is made or logged in to. The server keeps only a salted scrypt hash of it (a slow, memory-hard hash from
the standard library: a stolen database does not hand out passwords). A correct password is answered with a random
token; the phone keeps the token and presents it to join the queue, and the server keeps only the token's SHA-256 (the
token is 256 random bits, so a fast hash is enough). Nothing here is reversible, and nothing a phone stores is a password.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets

SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**14, 8, 1  # about 50 ms and 16 MB: the usual interactive setting
MIN_PASSWORD, MAX_PASSWORD = 6, 200
MAX_TOKENS = 5  # sessions kept per account (a phone each); the oldest is dropped
PREFIX = "scrypt"


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def hash_password(password: str) -> str:
    """A string that holds the salt and settings as well as the hash: scrypt$N$r$p$salt$hash."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, maxmem=64 * 1024 * 1024
    )
    return f"{PREFIX}${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    """True if `password` is the one `stored` was made from. Never raises: anything unreadable is simply False."""
    try:
        prefix, n, r, p, salt64, hash64 = stored.split("$")
        if prefix != PREFIX:
            return False
        want = base64.b64decode(hash64, validate=True)
        got = hashlib.scrypt(
            password.encode(),
            salt=base64.b64decode(salt64, validate=True),
            n=int(n),
            r=int(r),
            p=int(p),
            maxmem=64 * 1024 * 1024,
            dklen=len(want),
        )
        return hmac.compare_digest(got, want)
    except (ValueError, TypeError, AttributeError, OverflowError):
        return False


def new_token() -> str:
    return secrets.token_urlsafe(32)


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def has_token(account: dict, token: str) -> bool:
    if not token:
        return False
    digest = token_digest(token)
    return any(hmac.compare_digest(digest, t) for t in account.get("tokens", []))


def add_token(account: dict) -> str:
    """Start a session: returns the token (shown once) and keeps its digest, the newest MAX_TOKENS only."""
    token = new_token()
    account["tokens"] = [*account.get("tokens", []), token_digest(token)][-MAX_TOKENS:]
    return token


def proves_account(account: dict, params: dict) -> bool:
    """Does a request show it is the owner of the account: a token from an earlier login, or the password itself."""
    if has_token(account, str(params.get("token") or "")):
        return True
    password = str(params.get("password") or "")
    return bool(password) and verify_password(password, account.get("hash", ""))
