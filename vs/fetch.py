"""Download every pinned input and refuse any whose sha256 does not match."""
import hashlib
import http.client
import json
import os
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.request
import urllib.parse

from . import path


RETRY_HTTP_STATUS = {408, 429, 500, 502, 503, 504}


def sha256(fn):
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def entries():
    pins = json.load(open(path("pins", "sources.json")))
    return pins["sources"] + pins["reference_corpora"]


def _download_url(entry, fn, verbose, url, delays):
    request = urllib.request.Request(url, headers={"User-Agent": "voynichswarm-fetch/1"})
    for delay in delays:
        temporary = None
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                with tempfile.NamedTemporaryFile(dir=os.path.dirname(fn), suffix=".part", delete=False) as out:
                    temporary = out.name
                    out.write(response.read())
            digest = sha256(temporary)
            if digest == entry["sha256"]:
                os.replace(temporary, fn)
                temporary = None
            return digest
        except (
            urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead,
            ssl.SSLEOFError, ssl.SSLZeroReturnError,
        ) as error:
            if delay is None or (isinstance(error, urllib.error.HTTPError) and error.code not in RETRY_HTTP_STATUS):
                raise
            if isinstance(error, urllib.error.HTTPError):
                error.close()
            if verbose:
                print(f"retry {entry['id']} in {delay}s: {error}", file=sys.stderr, flush=True)
        finally:
            if temporary is not None:
                os.unlink(temporary)
        time.sleep(delay)


def _download_pin(entry, fn, verbose):
    """Try byte-identical Gutenberg mirrors; never install a checksum mismatch."""
    url = entry["url"]
    parsed = urllib.parse.urlsplit(url)
    urls = [url]
    if parsed.scheme == "https" and parsed.hostname == "gutenberg.pglaf.org":
        waterloo = urllib.parse.urlunsplit(("https", "mirror.csclub.uwaterloo.ca",
                                           "/gutenberg" + parsed.path, parsed.query, ""))
        ibiblio = urllib.parse.urlunsplit(("https", "www.mirrorservice.org",
                                          "/sites/ftp.ibiblio.org/pub/docs/books/gutenberg" + parsed.path,
                                          parsed.query, ""))
        urls = [waterloo, url, ibiblio]
    last_error = last_digest = None
    for i, candidate in enumerate(urls):
        try:
            # A single slow origin must not consume the entire scoring-job budget.
            delays = (None,) if i < len(urls) - 1 else (1, 4, None)
            digest = _download_url(entry, fn, verbose, candidate, delays)
            if digest == entry["sha256"]:
                return digest
            last_digest = digest
            if verbose and i < len(urls) - 1:
                print(f"checksum mismatch for {entry['id']}; trying mirror", file=sys.stderr, flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead,
                ssl.SSLEOFError, ssl.SSLZeroReturnError) as error:
            last_error = error
            if i == len(urls) - 1:
                break
            if verbose:
                print(f"download failed for {entry['id']}; trying mirror: {error}", file=sys.stderr, flush=True)
    if last_digest is not None:
        return last_digest
    raise last_error


def fetch(verbose=True):
    bad = 0
    for e in entries():
        fn = path(e["file"])
        got = sha256(fn) if os.path.exists(fn) else None
        if got != e["sha256"]:
            os.makedirs(os.path.dirname(fn), exist_ok=True)
            got = _download_pin(e, fn, verbose)
        ok = got == e["sha256"]
        bad += not ok
        if verbose:
            print(("ok  " if ok else "BAD ") + e["id"], got[:16], e["file"])
    if bad:
        sys.exit(f"{bad} input(s) failed checksum: refusing to continue")


def verify():
    for e in entries():
        fn = path(e["file"])
        if not os.path.exists(fn) or sha256(fn) != e["sha256"]:
            raise SystemExit(f"pinned input {e['id']} missing or altered: run `python3 -m vs fetch`")
