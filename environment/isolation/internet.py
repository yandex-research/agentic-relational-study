"""A separate CONNECT listener in each worker's loopback namespace."""

import ipaddress
import re
import select
import socket
import threading
import time

PRIVATE_DOMAINS = ("internal", "invalid", "localhost", "local")
BLOCKED_DOMAINS = PRIVATE_DOMAINS
BLOCKED_NETWORKS = ()
PROXY = "http://127.0.0.1:8128"
NAT64 = ipaddress.ip_network("64:ff9b::/96")


def configure(*, blocked_domains=(), blocked_networks=()):
    """Apply local restrictions in the trusted proxy process only."""
    global BLOCKED_DOMAINS, BLOCKED_NETWORKS
    for items in (blocked_domains, blocked_networks):
        if not isinstance(items, (list, tuple)) or not all(isinstance(s, str) for s in items):
            raise ValueError("Expected lists of blocked domains and networks")
    names = tuple(name.strip(".").lower() for name in blocked_domains)
    if any(not re.fullmatch(r"[a-z0-9-]+(?:[.][a-z0-9-]+)*", name) for name in names):
        raise ValueError("Invalid blocked domain")
    BLOCKED_NETWORKS = tuple(ipaddress.ip_network(net) for net in blocked_networks)
    BLOCKED_DOMAINS = PRIVATE_DOMAINS + names


def public_address(address):
    ip = ipaddress.ip_address(address)
    if any(ip in net for net in BLOCKED_NETWORKS):
        return False
    if ip.version == 6:
        if ip in NAT64:
            return public_address(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        if ip.ipv4_mapped or ip.sixtofour or ip.teredo or ip.scope_id:
            return False
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def destination(header):
    first = header.split(b"\r\n", 1)[0]
    match = re.fullmatch(rb"CONNECT ([a-zA-Z0-9.-]+):443 HTTP/1\.[01]", first)
    if not match:
        raise PermissionError
    host = match[1].decode("ascii").lower()
    if (
        len(host) > 253
        or any(host == d or host.endswith("." + d) for d in BLOCKED_DOMAINS)
        or not re.fullmatch(r"(?:[a-z0-9-]{1,63}\.)+[a-z]{2,63}", host)
    ):
        raise PermissionError
    return host


def dial(host):
    addresses = socket.getaddrinfo(host + ".", 443, type=socket.SOCK_STREAM)
    if not addresses or any(not public_address(a[4][0]) for a in addresses):
        raise PermissionError
    # Connect to the checked addresses directly, including DNS64 on IPv6-only hosts.
    for family, kind, proto, _, addr in addresses[:4]:
        upstream = socket.socket(family, kind, proto)
        try:
            upstream.settimeout(4)
            upstream.connect(addr)
            upstream.settimeout(30)
            return upstream
        except OSError:
            upstream.close()
    raise ConnectionError


def tunnel(client):
    client.settimeout(10)
    header = bytearray()
    while b"\r\n\r\n" not in header:
        chunk = client.recv(4096)
        if not chunk:
            return
        header.extend(chunk)
        if len(header) > 16384:
            raise PermissionError
    request, _, initial = header.partition(b"\r\n\r\n")
    try:
        upstream = dial(destination(request))
    except PermissionError:
        client.sendall(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
        return
    except OSError:
        client.sendall(b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n")
        return
    with upstream:
        client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        if initial:
            upstream.sendall(initial)
        peers = {client: upstream, upstream: client}
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            ready, _, _ = select.select(list(peers), [], [], 60)
            if not ready:
                return
            for src in ready:
                data = src.recv(65536)
                if not data:
                    return
                peers[src].sendall(data)


def accept_connection(listener, slots):
    client, _ = listener.accept()
    if not slots.acquire(blocking=False):
        client.close()
        return

    def serve_connection():
        try:
            with client:
                tunnel(client)
        except OSError:
            pass
        finally:
            slots.release()

    threading.Thread(target=serve_connection, daemon=True).start()


def send_listener(channel):
    # Called after unshare, before untrusted code or capability drop.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 8128))
        listener.listen(32)
        socket.send_fds(channel, [b"L"], [listener.fileno()])


def receive_listener(channel):
    channel.settimeout(12)
    message, fds, _, _ = socket.recv_fds(channel, 1, 1)
    if message != b"L" or len(fds) != 1:
        raise RuntimeError("missing sandbox proxy listener")
    listener = socket.socket(fileno=fds[0])
    if listener.getsockname() != ("127.0.0.1", 8128):
        raise RuntimeError("unexpected listener")
    return listener
