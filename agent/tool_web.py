"""Public HTTPS text only. Recheck and pin the destination at every redirect."""

import http.client
import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import quote, urlencode, urljoin, urlsplit
from xml.etree import ElementTree

from runtime import require


def public_address(host):
    records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    require(records, "No DNS result")
    for record in records:
        addr = ipaddress.ip_address(record[4][0])
        require(
            addr.is_global
            and not addr.is_multicast
            and not addr.is_reserved
            and not getattr(addr, "ipv4_mapped", None)
            and not getattr(addr, "sixtofour", None)
            and not getattr(addr, "teredo", None),
            "Only public HTTPS destinations are allowed",
        )
    return records[0][4][0]


def fetch(url, search=False):
    for _ in range(4):
        parts = urlsplit(url)
        host = parts.hostname
        require(
            parts.scheme == "https"
            and host
            and not parts.username
            and not parts.password
            and parts.port in (None, 443)
            and "%" not in host
            and "\\" not in parts.netloc
            and len(url) <= 3000,
            "Enter a public https:// URL on port 443",
        )
        if search:
            require(host == "www.bing.com", "Search provider redirected off site")
        address = public_address(host)
        conn = http.client.HTTPSConnection(host, timeout=9)
        # Keep hostname verification and SNI, connect only to the checked address.
        conn._create_connection = (
            lambda target, timeout, source_address=None, ip=address: (
                socket.create_connection((ip, 443), timeout, source_address)
            )
        )
        path = quote(parts.path or "/", safe="/%:@-._~!$&'()*+,;=")
        if parts.query:
            path += "?" + quote(parts.query, safe="=&%/:,+?@")
        try:
            conn.request(
                "GET",
                path,
                headers={
                    "User-Agent": "Mozilla/5.0 DragonflyText/1.0",
                    "Accept-Encoding": "identity",
                },
            )
            r = conn.getresponse()
            if r.status in (301, 302, 303, 307, 308):
                url = urljoin(url, r.getheader("Location", ""))
                continue
            require(r.status == 200, f"Website returned HTTP {r.status}")
            mime = r.headers.get_content_type()
            require(
                mime
                in (
                    ("application/rss+xml", "application/xml", "text/xml")
                    if search
                    else ("text/plain", "text/html", "application/xhtml+xml")
                ),
                "Unsupported page format",
            )
            raw = r.read(1000000)
            require(not r.getheader("Content-Encoding"), "Compressed page unsupported")
            return raw.decode("utf8", "replace"), url, mime
        finally:
            conn.close()
    raise ValueError("Too many page redirects")


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg", "template"):
            self.skip += 1
        if not self.skip and tag in ("p", "br", "div", "li", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg", "template"):
            self.skip = max(0, self.skip - 1)

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(re.sub(r"\s+", " ", data))


def webpage(url):
    raw, final, mime = fetch(url)
    if mime != "text/plain":
        page = Page()
        page.feed(raw)
        raw = "".join(page.parts)
    text = "\n".join(s.strip() for s in raw.splitlines() if s.strip())
    require(text, "No readable text. This page may require JavaScript.")
    return final + "\n\n" + text


def search(query):
    require(0 < len(query) <= 350, "Use a search query of up to 350 characters")
    raw, _, _ = fetch(
        "https://www.bing.com/search?" + urlencode({"format": "rss", "q": query}), True
    )
    require("<!DOCTYPE" not in raw.upper(), "Invalid search response")
    try:
        items = ElementTree.fromstring(raw).findall("./channel/item")[:6]
    except ElementTree.ParseError:
        raise ValueError("Search provider did not return readable results") from None
    rows = []
    for item in items:
        title, link, summary = (
            item.findtext(k, "").strip() for k in ("title", "link", "description")
        )
        if link.startswith("https://"):
            rows.append(f"{title}\n{link}\n{summary[:420]}")
    require(rows, "No HTTPS search results. Try another query.")
    return "\n\n".join(rows)
