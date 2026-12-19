"""Failure-isolation helpers for the Protein Intelligence Lab app.

Pure standard library, no Streamlit / NumPy import: this module must stay
importable (and unit-testable) even when an optional dependency or asset is
missing, because its whole job is to degrade one feature instead of taking
down the whole page.

Core idea
---------
Every risky operation (asset load, model load, network fetch, mesh build)
returns a :class:`LoadResult` instead of raising:

* ``OK``          -- value is present.
* ``UNAVAILABLE`` -- an *expected* absence: file/asset not shipped, optional
  dependency not installed, external service unreachable/timed out, feature
  not applicable to this input. The rest of the app should keep working and
  the UI should say the feature is unavailable (not "error").
* ``ERROR``       -- something is present but broken: corrupt JSON/NPZ,
  missing keys, unexpected exception. The UI should say it failed, and the
  detail is worth logging/reporting because it indicates a bug or a bad
  deploy, not a normal state.

The distinction matters scientifically as well as for UX: "ΔΔG unavailable
(source mismatch)" must never look like "ΔΔG crashed", and neither may ever
silently become a number. ``LoadResult.value`` is ``None`` unless ``ok``,
unless the caller explicitly supplied a ``fallback`` -- and even then
``status`` still records what happened, so a fallback can never masquerade
as a real result.

Also provided, for the lazy-loading changes proposed in
``layers/phase7/README.md``:

* :class:`LazyLoader`   -- load-on-first-use, once, thread-safe; failures
  are not cached by default so a transient failure can be retried.
* :class:`BoundedCache` -- small LRU so per-session protein caches cannot
  grow without bound on a memory-limited host.
* :func:`cache_key`     -- deterministic, collision-resistant keys for
  ``st.cache_data`` / session-state entries (content digest, not identity).
* :func:`timed_load`    -- ``safe_load`` + elapsed time, for profiling a
  feature in production without a profiler attached.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Generic, Iterable, Mapping, Optional, TypeVar

__all__ = [
    "LoadStatus", "LoadResult", "classify_exception", "user_message",
    "safe_load", "timed_load", "load_json_file", "optional_asset",
    "require_keys", "cache_key", "LazyLoader", "BoundedCache",
]

T = TypeVar("T")

# Exceptions that mean "this feature cannot run here / right now" rather
# than "the code or data is broken". A missing asset or optional dependency
# is a deployment state the UI can explain; a corrupt asset (JSONDecodeError,
# KeyError, ValueError from a parser) is an ERROR and must not be smoothed
# over into "unavailable".
_UNAVAILABLE_EXCEPTIONS = (
    FileNotFoundError,
    NotADirectoryError,
    PermissionError,
    ImportError,               # includes ModuleNotFoundError
    ConnectionError,           # includes ConnectionRefused/Reset/Aborted
    TimeoutError,
    urllib.error.URLError,     # DNS failure, refused, timeout wrapped by urllib
)


class LoadStatus(str, Enum):
    OK = "ok"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


@dataclass(frozen=True)
class LoadResult(Generic[T]):
    """Outcome of a guarded load/computation. Never raises on access."""

    feature: str
    status: LoadStatus
    value: Optional[T] = None
    message: str = ""
    error_type: str = ""
    detail: str = ""
    elapsed_s: Optional[float] = None
    cache_key: str = ""
    # True only when `value` came from the caller's fallback, not the loader.
    used_fallback: bool = field(default=False)

    @property
    def ok(self) -> bool:
        return self.status is LoadStatus.OK

    @property
    def available(self) -> bool:
        """Alias reading naturally at call sites: ``if result.available:``."""
        return self.ok

    def unwrap_or(self, default: T) -> T:
        # A caller-supplied fallback is returned (that is what it is for),
        # but `status`/`used_fallback` still record that it is not a real
        # result -- check those before presenting the value as computed.
        return self.value if (self.ok or self.used_fallback) else default

    def user_message(self, hint: str = "") -> str:
        """One user-facing sentence; empty string when everything worked."""
        if self.ok:
            return ""
        return user_message(self.feature, self.status, hint=hint,
                            detail=self.detail or self.message)

    def to_dict(self) -> dict:
        """JSON-safe summary (value deliberately excluded: it may be huge)."""
        return {
            "feature": self.feature,
            "status": self.status.value,
            "message": self.message,
            "error_type": self.error_type,
            "detail": self.detail,
            "elapsed_s": self.elapsed_s,
            "cache_key": self.cache_key,
            "used_fallback": self.used_fallback,
        }


def classify_exception(exc: BaseException) -> LoadStatus:
    """UNAVAILABLE for expected absence/unreachability, ERROR otherwise.

    HTTPError is checked before URLError (it is a subclass): a 404 from
    UniProt/RCSB/AlphaFold means "that entry does not exist" (unavailable,
    user can pick another ID), while a 5xx is the service failing (error,
    worth retrying/reporting) -- both are distinguishable from a crash in
    our own parsing code.
    """
    if isinstance(exc, urllib.error.HTTPError):
        return (LoadStatus.UNAVAILABLE if 400 <= exc.code < 500
                else LoadStatus.ERROR)
    if isinstance(exc, _UNAVAILABLE_EXCEPTIONS):
        return LoadStatus.UNAVAILABLE
    return LoadStatus.ERROR


def user_message(feature: str, status: LoadStatus, *, hint: str = "",
                 detail: str = "") -> str:
    """Wording that keeps 'unavailable' and 'error' visibly different.

    Unavailable = expected, rest of the app unaffected, here is what to do
    instead. Error = unexpected, nothing was computed, retry/report. The
    raw exception detail is appended (truncated) for errors only, where it
    helps a bug report; for unavailable it is usually a path/URL the user
    cannot act on.
    """
    name = feature.strip() or "This feature"
    if status is LoadStatus.OK:
        return ""
    if status is LoadStatus.UNAVAILABLE:
        msg = (f"{name} is unavailable here, so it has been skipped. "
               "The rest of the platform still works.")
        if hint:
            msg += f" {hint}"
        return msg
    msg = (f"{name} failed unexpectedly, so no result is shown for it "
           "(rather than a guessed one). Try again, or choose another "
           "protein/input; if it keeps happening it is a bug worth reporting.")
    if hint:
        msg += f" {hint}"
    if detail:
        msg += f" [{detail[:200]}]"
    return msg


def safe_load(feature: str, loader: Callable[[], T], *,
              fallback: Optional[T] = None,
              unavailable_exceptions: Iterable[type] = (),
              key: str = "") -> LoadResult[T]:
    """Run ``loader()``; return a LoadResult instead of raising.

    ``unavailable_exceptions`` lets a call site declare its own expected
    absences (e.g. a domain ``RetrievalError`` for "no such accession")
    without this module importing domain code. KeyboardInterrupt /
    SystemExit are never swallowed.
    """
    extra = tuple(unavailable_exceptions)
    start = time.perf_counter()
    try:
        value = loader()
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 - isolation is the point
        status = (LoadStatus.UNAVAILABLE
                  if extra and isinstance(exc, extra)
                  else classify_exception(exc))
        return LoadResult(
            feature=feature, status=status,
            value=fallback, used_fallback=fallback is not None,
            message=user_message(feature, status),
            error_type=type(exc).__name__, detail=str(exc),
            elapsed_s=time.perf_counter() - start, cache_key=key)
    return LoadResult(feature=feature, status=LoadStatus.OK, value=value,
                      elapsed_s=time.perf_counter() - start, cache_key=key)


def timed_load(feature: str, loader: Callable[[], T], **kwargs) -> LoadResult[T]:
    """``safe_load`` with the elapsed time guaranteed present.

    (``safe_load`` already records ``elapsed_s``; this name exists so call
    sites that exist mainly to be timed read as such, and so the timing
    contract is explicit if ``safe_load`` ever changes.)
    """
    result = safe_load(feature, loader, **kwargs)
    if result.elapsed_s is None:  # defensive; safe_load always sets it
        result = LoadResult(**{**result.__dict__, "elapsed_s": 0.0})
    return result


def load_json_file(path: str, feature: str, *,
                   fallback: Optional[Any] = None) -> LoadResult:
    """Guarded JSON asset load: missing file -> UNAVAILABLE, corrupt -> ERROR."""
    def _load():
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return safe_load(feature, _load, fallback=fallback,
                     key=cache_key("json", path))


def optional_asset(path: str, feature: str) -> LoadResult[str]:
    """Guarded existence check for media assets passed to st.image/st.video.

    Returns the path as the value when present (and non-empty); a missing
    or zero-byte asset is UNAVAILABLE so the caller can skip that one
    figure/video instead of crashing the page render.
    """
    def _check() -> str:
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            raise FileNotFoundError(path)
        return path
    return safe_load(feature, _check, key=cache_key("asset", path))


def require_keys(mapping: Mapping, keys: Iterable[str],
                 feature: str) -> LoadResult[Mapping]:
    """Validate an asset/model dict has the keys the caller will index.

    Turns a bare ``KeyError`` deep in rendering (corrupt/truncated asset)
    into an ERROR result at load time, naming every missing key at once.
    """
    missing = [k for k in keys if k not in mapping]
    if missing:
        detail = f"missing keys: {', '.join(missing)}"
        return LoadResult(feature=feature, status=LoadStatus.ERROR,
                          message=user_message(feature, LoadStatus.ERROR),
                          error_type="MissingKeys", detail=detail)
    return LoadResult(feature=feature, status=LoadStatus.OK, value=mapping)


def _canonical(part: Any) -> str:
    if isinstance(part, (bytes, bytearray)):
        return "bytes:" + hashlib.sha256(bytes(part)).hexdigest()
    if isinstance(part, Mapping):
        items = sorted((str(k), _canonical(v)) for k, v in part.items())
        return "{" + ",".join(f"{k}={v}" for k, v in items) + "}"
    if isinstance(part, (list, tuple)):
        return "[" + ",".join(_canonical(v) for v in part) + "]"
    if isinstance(part, (set, frozenset)):
        return "{" + ",".join(sorted(_canonical(v) for v in part)) + "}"
    if isinstance(part, float):
        return repr(part)  # stable, distinguishes 0.3 from 0.30000000004
    return json.dumps(part, sort_keys=True, default=str)


def cache_key(*parts: Any, namespace: str = "", version: int = 1,
              length: int = 16) -> str:
    """Deterministic cache key from content, not object identity.

    Same inputs -> same key across processes/reruns (unlike ``hash()``);
    dict order and set order do not matter; raw bytes (e.g. an uploaded
    file) are digested, never embedded. ``version`` lets a format change
    invalidate old entries by bumping one number.
    """
    payload = "|".join([namespace, f"v{version}"] +
                       [_canonical(p) for p in parts])
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{namespace + ':' if namespace else ''}{digest[:length]}"


class LazyLoader(Generic[T]):
    """Load-on-first-use holder: nothing is read/imported until ``get()``.

    Success is cached (loaded once, thread-safe). Failure is *not* cached
    by default, so a transient network/asset failure can succeed on a later
    rerun; pass ``cache_failure=True`` for a permanently-absent optional
    dependency where retrying every rerun would waste time.
    """

    def __init__(self, feature: str, loader: Callable[[], T], *,
                 fallback: Optional[T] = None, cache_failure: bool = False,
                 unavailable_exceptions: Iterable[type] = ()):
        self.feature = feature
        self._loader = loader
        self._fallback = fallback
        self._cache_failure = cache_failure
        self._unavailable = tuple(unavailable_exceptions)
        self._lock = threading.Lock()
        self._result: Optional[LoadResult[T]] = None
        self.load_count = 0  # loader invocations; asserted in tests/profile

    @property
    def is_loaded(self) -> bool:
        return self._result is not None and self._result.ok

    def peek(self) -> Optional[LoadResult[T]]:
        """Current result without triggering a load (None if never tried)."""
        return self._result

    def get(self) -> LoadResult[T]:
        if self._result is not None and (self._result.ok or self._cache_failure):
            return self._result
        with self._lock:
            # Re-check inside the lock: another thread may have loaded it.
            if self._result is not None and (self._result.ok
                                             or self._cache_failure):
                return self._result
            self.load_count += 1
            self._result = safe_load(
                self.feature, self._loader, fallback=self._fallback,
                unavailable_exceptions=self._unavailable)
            return self._result

    def value_or(self, default: T) -> T:
        return self.get().unwrap_or(default)

    def reset(self) -> None:
        with self._lock:
            self._result = None


class BoundedCache(Generic[T]):
    """Tiny LRU cache with guarded loading, for per-session protein dicts.

    Streamlit's ``st.cache_data`` and a plain ``st.session_state`` dict both
    grow without bound as a user browses proteins; on a host whose memory
    floor may be well under 1 GB that is an OOM waiting for a long session.
    ``max_entries`` caps how many built proteins are retained; eviction is
    least-recently-used. Failed loads are returned but not cached.
    """

    def __init__(self, max_entries: int = 4):
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._entries: "OrderedDict[str, T]" = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def keys(self) -> list:
        return list(self._entries.keys())

    def get_or_load(self, key: str, feature: str,
                    loader: Callable[[], T], **kwargs) -> LoadResult[T]:
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return LoadResult(feature=feature, status=LoadStatus.OK,
                                  value=self._entries[key], cache_key=key)
        result = safe_load(feature, loader, key=key, **kwargs)
        if result.ok:
            with self._lock:
                self._entries[key] = result.value
                self._entries.move_to_end(key)
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)
        return result

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
