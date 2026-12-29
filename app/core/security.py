import hmac
import ipaddress
import secrets
import socket
import time
from collections import defaultdict
from functools import wraps
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse

from flask import current_app, jsonify, redirect, request, session, url_for

from app.db import db
from app.models import User

_RATE_LOCK = Lock()
_RATE_BUCKETS = defaultdict(list)


def get_csrf_token() -> str:
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


def verify_csrf_request() -> bool:
    expected = session.get("csrf_token", "")
    if not expected:
        return False
    provided = (
        request.headers.get("X-CSRF-Token")
        or request.form.get("csrf_token")
        or ""
    )
    if not provided:
        return False
    return hmac.compare_digest(expected, provided)


def get_current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    user = db.session.get(User, uid)
    if not user:
        session.pop("user_id", None)
        return None
    return user


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user = get_current_user()
        if not user:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Silakan login terlebih dahulu."}), 401
            next_url = request.full_path if request.query_string else request.path
            if not is_safe_next_url(next_url):
                next_url = "/"
            return redirect(url_for("web.login", next=next_url))
        return fn(*args, **kwargs)

    return wrapper


def is_safe_next_url(target: str) -> bool:
    if not target or not isinstance(target, str):
        return False
    target = target.strip()
    if not target.startswith("/") or target.startswith("//") or "\\" in target:
        return False
    parsed = urlparse(target)
    return not parsed.scheme and not parsed.netloc


def is_path_within(candidate_path: str, base_dir) -> bool:
    try:
        resolved_candidate = Path(candidate_path).resolve()
        resolved_base = Path(base_dir).resolve()
        return resolved_candidate.is_relative_to(resolved_base)
    except Exception:
        return False


def is_safe_external_url(url: str) -> bool:
    """Allow only public http/https URLs; block loopback, private, and link-local IPs."""
    if not url or len(url) > 2048:
        return False
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False

    hostname = parsed.hostname.strip().lower()
    if hostname in ("localhost", "localhost.localdomain"):
        return False

    try:
        infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except Exception:
        return False

    if not infos:
        return False

    for info in infos:
        ip_str = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            return False
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            return False
    return True


def check_rate_limit(key: str, max_calls: int = 15, window_sec: int = 300) -> bool:
    """Return True if request is allowed, False if throttled."""
    now = time.monotonic()
    cutoff = now - window_sec
    with _RATE_LOCK:
        bucket = [t for t in _RATE_BUCKETS[key] if t > cutoff]
        if len(bucket) >= max_calls:
            _RATE_BUCKETS[key] = bucket
            return False
        bucket.append(now)
        _RATE_BUCKETS[key] = bucket
        return True
