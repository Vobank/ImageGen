"""localguard: the local panel serves its own page and local programs, never another web site."""
import pytest

flask = pytest.importorskip("flask")

import localguard  # noqa: E402


@pytest.fixture
def client():
    app = flask.Flask(__name__)
    state = {"changed": False}

    @app.get("/")
    def index():
        return "page"

    @app.get("/state")
    def get_state():
        return flask.jsonify(state)

    @app.post("/set")
    def set_state():
        state["changed"] = True
        return flask.jsonify(ok=True)

    localguard.install(app)
    app.config["TESTING"] = True
    return app.test_client(), state


OWN = {"Host": "127.0.0.1:5005", "Origin": "http://127.0.0.1:5005", "Sec-Fetch-Site": "same-origin"}


def test_own_page_and_local_programs_work(client):
    c, state = client
    assert c.get("/state", headers={"Host": "127.0.0.1:5005", "Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert c.post("/set", headers=OWN).status_code == 200
    assert c.post("/set", headers={"Host": "localhost:5005"}).status_code == 200          # curl: no browser headers
    assert c.get("/", headers={"Host": "[::1]:5005"}).status_code == 200
    assert state["changed"]


def test_a_link_from_another_site_still_opens_the_page(client):
    c, _ = client
    h = {"Host": "127.0.0.1:5005", "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"}
    assert c.get("/", headers=h).status_code == 200


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "cors"},
    {"Origin": "https://evil.example"},                                   # a browser without Sec-Fetch-*
    {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"},       # a form POST from another site
    {"Sec-Fetch-Site": "same-site", "Sec-Fetch-Mode": "no-cors"},         # another port of localhost
    {"Origin": "http://127.0.0.1:8080"},
    {"Origin": "null"},
])
def test_other_sites_cannot_change_anything(client, headers):
    c, state = client
    h = dict({"Host": "127.0.0.1:5005"}, **headers)
    assert c.post("/set", headers=h).status_code == 403
    assert not state["changed"]


@pytest.mark.parametrize("host", ["evil.example:5005", "attacker.test", "192.168.1.5:5005", "127.0.0.1.evil.example"])
def test_dns_rebinding_hosts_are_refused(client, host):
    c, _ = client
    assert c.get("/state", headers={"Host": host}).status_code == 403
    assert c.get("/", headers={"Host": host}).status_code == 403


@pytest.mark.parametrize("host, expected", [
    ("127.0.0.1:5005", ("127.0.0.1", "5005")), ("[::1]:5005", ("::1", "5005")), ("LOCALHOST.", ("localhost", "")),
    ("localhost", ("localhost", "")), ("", ("", "")),
])
def test_split_host(host, expected):
    assert localguard.split_host(host) == expected
