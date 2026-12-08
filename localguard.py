"""Only this computer's own page may use the local web panel.

The server listens on 127.0.0.1, but a browser on the same PC can reach it from any web site: a form or fetch
from another tab (CSRF) changes settings or starts things, and DNS rebinding (an attacker's host name that
resolves to 127.0.0.1) can even read the answers. So every request must name a local host, and a browser request
from another site is refused unless it is a plain link click (a GET navigation, which opens the page and does
nothing else). Programs without browser headers (curl, scripts) are let through: they already run as the user.
"""
from flask import jsonify, request

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def split_host(host):
    """'127.0.0.1:5005' -> ('127.0.0.1', '5005'); '[::1]:5005' -> ('::1', '5005'); 'localhost.' -> ('localhost', '')."""
    host = (host or "").strip().lower()
    if host.startswith("["):
        name, _, rest = host[1:].partition("]")
        port = rest[1:] if rest.startswith(":") else ""
    elif host.count(":") == 1:
        name, _, port = host.partition(":")
    else:
        name, port = host, ""
    return name.rstrip("."), port


def refusal():
    """The reason to refuse the current request, or None to serve it."""
    name, port = split_host(request.host)
    if name not in LOCAL_HOSTS:
        return "forbidden host"
    navigation = request.method == "GET" and request.headers.get("Sec-Fetch-Mode") == "navigate"
    site = request.headers.get("Sec-Fetch-Site")
    if site not in (None, "same-origin", "none") and not navigation:
        return "cross-site request refused"
    origin = request.headers.get("Origin")
    if origin is not None and not navigation:
        suffix = ":" + port if port else ""
        own = {"http://127.0.0.1" + suffix, "http://localhost" + suffix, "http://[::1]" + suffix}
        if origin.rstrip("/").lower() not in own:
            return "cross-origin request refused"
    return None


def install(app):
    """Refuse other web sites' requests to `app` (a Flask app served on 127.0.0.1)."""
    @app.before_request
    def _only_own_page():
        why = refusal()
        if why:
            return jsonify(error=why), 403
        return None
    return app
