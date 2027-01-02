"""
TruthLens AI — Phase 4: Cybersecurity Utilities (SSRF Protection & Safe URL Fetching)
=====================================================================================

Protects TruthLens AI's `/api/analyze-url` and image URL lookup endpoints against
**Server-Side Request Forgery (SSRF)** attacks where an attacker submits URLs like:
  - http://127.0.0.1:8000/admin
  - http://169.254.169.254/latest/meta-data/   (cloud metadata secret endpoint!)
  - http://192.168.1.1/router
  - file:///etc/passwd

How we defend:
  1. Allow ONLY `http` and `https` schemes.
  2. Reject embedded credentials (`user:pass@host`) and empty hostnames.
  3. Resolve DNS to ALL IP addresses (IPv4 + IPv6) and verify every resolved IP
     is globally routable (blocking private, loopback, link-local, multicast,
     reserved, and unspecified ranges!).
  4. Re-validate every redirect target hop-by-hop before following it.
  5. Enforce strict request timeout, content-type check, and maximum download size
     (2 MB) to prevent memory exhaustion / DoS.
  6. Extract plain text safely with BeautifulSoup (no JavaScript execution).
"""

from __future__ import annotations

import ipaddress
import re
import socket
from typing import Any, Dict, Tuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MB cap for articles
REQUEST_TIMEOUT_SEC = 8
MAX_REDIRECTS = 4

_USER_AGENT = "TruthLensAI-VerificationBot/1.0 (Educational Research Project)"
_MULTISPACE_RE = re.compile(r"\s+")


class SSRFBlockedError(ValueError):
    """Raised when a URL fails SSRF or scheme validation."""


def _is_public_ip(ip_str: str) -> bool:
    """Return True strictly if the IP address is globally routable (public)."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(url: str, resolve_dns: bool = True) -> str:
    """
    Validate a URL strictly against SSRF and invalid-scheme risks.
    Returns the normalized URL string or raises `SSRFBlockedError`.
    """
    raw = (url or "").strip()
    if not raw:
        raise SSRFBlockedError("URL cannot be empty.")
    if len(raw) > 2048:
        raise SSRFBlockedError("URL exceeds maximum allowed length (2048 chars).")

    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        raise SSRFBlockedError(f"Blocked URL scheme '{parsed.scheme}'. Only http and https are allowed.")
    if not parsed.hostname:
        raise SSRFBlockedError("URL is missing a valid hostname.")
    if parsed.username or parsed.password:
        raise SSRFBlockedError("URLs with embedded credentials are not allowed.")

    host = parsed.hostname.lower().strip(".")
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise SSRFBlockedError("Localhost and .local hostnames are blocked (SSRF protection).")

    # Direct IP literal check (works even offline!)
    ip_obj = None
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        if not _is_public_ip(host):
            raise SSRFBlockedError(f"Blocked non-public IP address: {host}")
        return raw

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise SSRFBlockedError(f"Could not resolve hostname '{host}': {exc}") from exc

        resolved_ips = {info[4][0] for info in infos if info and info[4]}
        if not resolved_ips:
            raise SSRFBlockedError(f"Hostname '{host}' resolved to no IP addresses.")
        for ip_str in resolved_ips:
            if not _is_public_ip(ip_str):
                raise SSRFBlockedError(
                    f"Blocked hostname '{host}' resolving to non-public IP {ip_str} (SSRF protection)."
                )
    return raw


def _safe_stream_get(url: str, max_bytes: int = MAX_RESPONSE_BYTES) -> Tuple[str, str, bytes]:
    """Fetch a URL safely with hop-by-hop redirect SSRF checks and byte limit."""
    current = validate_public_url(url, resolve_dns=True)
    headers = {"User-Agent": _USER_AGENT, "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5"}

    for _ in range(MAX_REDIRECTS + 1):
        with requests.get(
            current,
            headers=headers,
            timeout=REQUEST_TIMEOUT_SEC,
            allow_redirects=False,
            stream=True,
        ) as resp:
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location")
                if not loc:
                    raise ValueError(f"Redirect response ({resp.status_code}) missing Location header.")
                next_url = urljoin(current, loc)
                current = validate_public_url(next_url, resolve_dns=True)
                continue

            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "")
            chunks = []
            total = 0
            for chunk in resp.iter_content(chunk_size=16384):
                total += len(chunk)
                if total > max_bytes:
                    break
                chunks.append(chunk)
            return current, content_type, b"".join(chunks)

    raise ValueError(f"Exceeded maximum redirects ({MAX_REDIRECTS}).")


def fetch_article_from_url(url: str) -> Dict[str, Any]:
    """
    Safely download and extract headline + main article text from a public news URL.
    Strips `<script>`, `<style>`, `<nav>`, `<footer>`, `<aside>` tags defensively.
    """
    final_url, content_type, raw_bytes = _safe_stream_get(url)
    if "html" not in content_type.lower() and "xml" not in content_type.lower():
        raise ValueError(f"Unsupported content type '{content_type}'. Expected an HTML news page.")

    html = raw_bytes.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "nav", "footer", "aside", "form", "iframe"]):
        tag.decompose()

    title = ""
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = str(og_title["content"]).strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()

    # Prefer <article> paragraphs when present; fall back to body <p> tags
    article_root = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = []
    for p in article_root.find_all("p"):
        txt = _MULTISPACE_RE.sub(" ", p.get_text(" ", strip=True))
        if len(txt) >= 30:
            paragraphs.append(txt)

    body = "\n".join(paragraphs)[:6000]
    combined = f"{title}\n\n{body}".strip() if title else body

    return {
        "final_url": final_url,
        "domain": urlparse(final_url).netloc.lower().removeprefix("www."),
        "title": title,
        "text": combined,
        "paragraph_count": len(paragraphs),
        "char_count": len(combined),
    }


def sanitize_external_text(text: str, max_len: int = 500) -> str:
    """Plain-text cleanup for externally retrieved API strings (XSS-safe display prep)."""
    s = re.sub(r"<[^>]+>", "", str(text or ""))
    s = _MULTISPACE_RE.sub(" ", s).strip()
    return s[:max_len]
