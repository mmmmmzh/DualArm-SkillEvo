"""Local-only OpenAI transport for the paired pilot. No credentials in job files."""
from __future__ import annotations

import getpass
import http.client
import json
import os
import re
import ssl
import sys
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

HOST = "api.openai.com"


def connect():
    proxy = urlsplit(getproxies().get("https", ""))
    if proxy.hostname and not proxy_bypass(HOST):
        if proxy.scheme != "http" or proxy.username:
            raise ValueError("Unsupported proxy")
        connection = http.client.HTTPSConnection(proxy.hostname, proxy.port or 80,
                                                 timeout=180, context=ssl.create_default_context())
        connection.set_tunnel(HOST, 443)
    else:
        connection = http.client.HTTPSConnection(HOST, timeout=180, context=ssl.create_default_context())
    connection.connect()
    return connection


def credential():
    if sys.stdin.isatty():
        print("Local RSI credential input", flush=True)
        secret = getpass.getpass("")
    else:
        secret = os.environ.get("OPENAI_API_KEY", "")
    if not re.fullmatch(r"sk-[A-Za-z0-9_-]{32,}", secret):
        raise ValueError("Missing local API credential")
    return secret


def request(secret, payload=None, before_send=None):
    # A failed TLS handshake sends no model request and does not consume a proposal.
    for i in range(5):
        try:
            c = connect()
            break
        except OSError:
            if i == 4:
                raise ConnectionError("No request sent") from None
    try:
        if before_send is not None:
            before_send()
        method, path = ("GET", "/v1/models") if payload is None else ("POST", "/v1/responses")
        c.request(method, path, payload, {"Authorization": "Bearer " + secret,
                                          "Content-Type": "application/json"})
        response = c.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Service returned HTTP {response.status}")
        return json.loads(response.read(2_000_000))
    finally:
        c.close()


if __name__ == "__main__":
    # Read-only preflight. Print only usable, dated model IDs.
    print(sorted(a["id"] for a in request(credential())["data"]
                 if re.fullmatch(r"gpt-5[.][0-9]+(-mini)?-20[0-9-]+", a["id"])))
