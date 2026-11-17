"""Public-source downloads with optional interface-specific DNS and routing."""

import functools
import subprocess
from urllib.parse import urljoin, urlsplit


@functools.lru_cache(maxsize=2048)
def resolve_direct(interface, host):
    result = subprocess.run(
        ["resolvectl", "query", "-i", interface, "-4", host],
        capture_output=True, text=True, timeout=12, check=True,
    )
    return result.stdout.splitlines()[0].split()[1]


def download(url, interface=None, timeout=45, max_bytes=0):
    """GET with a fresh DNS lookup on the chosen interface for each redirect host."""
    for _ in range(6):
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname or parts.username:
            raise ValueError(f"Expected a public HTTPS URL: {url}")
        args = [
            "curl", "-q", "--noproxy", "*", "--silent", "--show-error",
            "--connect-timeout", "10", "--max-time", str(timeout),
            "--user-agent", "StarfishCoursework/1.0 (academic dataset research)",
            "--write-out", "\n%{http_code}\n%{redirect_url}",
        ]
        if max_bytes:
            args += ["--max-filesize", str(max_bytes)]
        if interface:
            address = resolve_direct(interface, parts.hostname)
            args += [
                "--interface", f"if!{interface}", "--resolve",
                f"{parts.hostname}:{parts.port or 443}:{address}",
            ]
        result = subprocess.run([*args, "--", url], capture_output=True, timeout=timeout + 3)
        if result.returncode:
            raise OSError(result.stderr.decode(errors="replace").strip())
        body, status, target = result.stdout.rsplit(b"\n", 2)
        if status in {b"301", b"302", b"303", b"307", b"308"} and target:
            url = urljoin(url, target.decode())
            continue
        if status != b"200":
            raise OSError(f"HTTP {status.decode()} from {parts.hostname}")
        return body
    raise OSError("Too many redirects")
