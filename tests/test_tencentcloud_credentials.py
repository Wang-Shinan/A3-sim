"""Offline tests for personal Tencent Cloud credential handling."""
import importlib.util
import io
import json
import os
import sys
import types
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboloop.tencentcloud_credentials import CredentialError, load_credentials  # noqa: E402


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def configure():
    return _load_module("configure_tencentcloud", ROOT / "scripts" / "configure_tencentcloud.py")


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("TENCENTCLOUD_SECRET_ID", "TENCENTCLOUD_SECRET_KEY",
                 "TENCENTCLOUD_TOKEN", "QCLOUD_CONTAINER_INSTANCE_CREDENTIALS_URL"):
        monkeypatch.delenv(name, raising=False)


class _Response:
    def __init__(self, data):
        self._data = data

    def read(self):
        return json.dumps(self._data).encode()

    def __enter__(self):
        return io.BytesIO(self.read())

    def __exit__(self, *args):
        return False


class _FakeOpener:
    def __init__(self, data):
        self.data = data
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append(request)
        body = self.data if isinstance(self.data, bytes) else json.dumps(self.data).encode()
        return io.BytesIO(body)


# --- resolver ---------------------------------------------------------------


def test_env_credentials_take_precedence(clean_env, monkeypatch, tmp_path):
    monkeypatch.setenv("TENCENTCLOUD_SECRET_ID", " env-id ")
    monkeypatch.setenv("TENCENTCLOUD_SECRET_KEY", "env-key")
    path = tmp_path / "conf.json"
    path.write_text(json.dumps({"SecretId": "file-id", "SecretKey": "file-key"}))
    creds = load_credentials(path)
    assert creds == {"TmpSecretId": "env-id", "TmpSecretKey": "env-key", "Token": ""}


@pytest.mark.parametrize("environ", [
    {"TENCENTCLOUD_SECRET_ID": "id"},
    {"TENCENTCLOUD_SECRET_KEY": "key"},
    {"TENCENTCLOUD_TOKEN": "tok"},
    {"TENCENTCLOUD_SECRET_ID": "  ", "TENCENTCLOUD_SECRET_KEY": "key"},
])
def test_partial_env_fails_without_file_fallback(clean_env, monkeypatch, tmp_path, environ):
    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    path = tmp_path / "conf.json"
    path.write_text(json.dumps({"SecretId": "file-id", "SecretKey": "file-key"}))
    with pytest.raises(CredentialError):
        load_credentials(path)


def test_file_source_and_optional_token(clean_env, tmp_path):
    path = tmp_path / "conf.json"
    path.write_text(json.dumps({"SecretId": " fid ", "SecretKey": "fkey", "Token": " ftok "}))
    path.chmod(0o600)
    creds = load_credentials(path)
    assert creds == {"TmpSecretId": "fid", "TmpSecretKey": "fkey", "Token": "ftok"}
    path.write_text(json.dumps({"SecretId": "fid", "SecretKey": "fkey"}))
    assert load_credentials(path)["Token"] == ""


def test_missing_file_instructs_configure(clean_env, tmp_path):
    with pytest.raises(CredentialError, match="configure_tencentcloud"):
        load_credentials(tmp_path / "nope.json")


@pytest.mark.parametrize("content", ["not json", "[1,2]",
                                     '{"SecretId": 1, "SecretKey": "k"}',
                                     '{"SecretId": "i"}'])
def test_invalid_file_rejected(clean_env, tmp_path, content):
    path = tmp_path / "conf.json"
    path.write_text(content)
    path.chmod(0o600)
    with pytest.raises(CredentialError):
        load_credentials(path)


@pytest.mark.skipif(os.name != "posix", reason="POSIX-only permission check")
@pytest.mark.parametrize("mode", [0o640, 0o604, 0o644, 0o777])
def test_group_or_other_readable_file_rejected(clean_env, tmp_path, mode):
    path = tmp_path / "conf.json"
    path.write_text(json.dumps({"SecretId": "i", "SecretKey": "k"}))
    path.chmod(mode)
    with pytest.raises(CredentialError, match="0600|600|group"):
        load_credentials(path)


def test_never_touches_metadata_endpoint(clean_env, monkeypatch, tmp_path):
    monkeypatch.setenv("QCLOUD_CONTAINER_INSTANCE_CREDENTIALS_URL", "http://169.254.0.1/x")

    def boom(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(urllib.request, "build_opener", boom)
    monkeypatch.setenv("TENCENTCLOUD_SECRET_ID", "id")
    monkeypatch.setenv("TENCENTCLOUD_SECRET_KEY", "key")
    assert load_credentials()["TmpSecretId"] == "id"


# --- configure script --------------------------------------------------------


def _fake_getpass(values):
    iterator = iter(values)
    return lambda prompt="": next(iterator)


def test_write_config_exclusive_and_mode(configure, tmp_path):
    path = tmp_path / "sub" / "tencentcloud.json"
    creds = {"TmpSecretId": "i", "TmpSecretKey": "k", "Token": ""}
    configure.write_config(path, creds)
    assert (path.stat().st_mode & 0o777) == 0o600
    assert json.loads(path.read_text()) == {"SecretId": "i", "SecretKey": "k"}
    with pytest.raises(FileExistsError):
        configure.write_config(path, creds)
    configure.write_config(path, creds, overwrite=True)


def test_main_refuses_existing_without_overwrite(configure, tmp_path, capsys):
    path = tmp_path / "tencentcloud.json"
    path.write_text("{}")
    code = configure.main(["--path", str(path)])
    assert code == 1
    assert "overwrite" in capsys.readouterr().err.lower()


def test_write_config_overwrite_truncates_and_fixes_mode(configure, tmp_path):
    path = tmp_path / "tencentcloud.json"
    path.write_text(json.dumps({"SecretId": "x" * 200, "SecretKey": "y" * 200,
                                "Token": "z" * 400}))
    path.chmod(0o644)
    creds = {"TmpSecretId": "i", "TmpSecretKey": "k", "Token": ""}
    configure.write_config(path, creds, overwrite=True)
    assert json.loads(path.read_text()) == {"SecretId": "i", "SecretKey": "k"}
    assert (path.stat().st_mode & 0o777) == 0o600


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW") or os.name != "posix",
                    reason="symlink refusal requires POSIX O_NOFOLLOW")
def test_write_config_refuses_symlink(configure, tmp_path, monkeypatch):
    monkeypatch.setattr("getpass.getpass", _fake_getpass(["i", "k", ""]))
    target = tmp_path / "target.json"
    target.write_text('{"keep": true}')
    link = tmp_path / "tencentcloud.json"
    link.symlink_to(target)
    creds = {"TmpSecretId": "i", "TmpSecretKey": "k", "Token": ""}
    with pytest.raises(OSError):
        configure.write_config(path=link, credentials=creds, overwrite=True)
    assert json.loads(target.read_text()) == {"keep": True}
    assert configure.main(["--path", str(link), "--overwrite"]) == 1


def test_main_writes_via_getpass(configure, tmp_path, monkeypatch):
    path = tmp_path / "cfg" / "tencentcloud.json"
    monkeypatch.setattr("getpass.getpass", _fake_getpass([" sid ", " skey ", ""]))
    assert configure.main(["--path", str(path)]) == 0
    assert json.loads(path.read_text()) == {"SecretId": "sid", "SecretKey": "skey"}


def test_identity_request_token_headers(configure):
    base = {"TmpSecretId": "i", "TmpSecretKey": "k", "Token": ""}
    request = configure.identity_request(base, "ap-beijing", timestamp=1_700_000_000)
    assert request.get_header("X-tc-token") is None
    assert "Credential=i/" in request.get_header("Authorization")
    assert request.get_header("X-tc-version") == "2018-08-13"
    temp = dict(base, Token="tok")
    request = configure.identity_request(temp, "ap-beijing")
    assert request.get_header("X-tc-token") == "tok"


def test_check_identity_success(configure):
    identity = {"Type": "User", "AccountId": "1", "UserId": "2", "PrincipalId": "3",
                "Arn": "arn", "RequestId": "req"}
    opener = _FakeOpener({"Response": identity})
    creds = {"TmpSecretId": "i", "TmpSecretKey": "k", "Token": ""}
    assert configure.check_identity(creds, opener=opener, region="ap-beijing") == identity


def test_check_identity_error_no_secret_leak(configure):
    error = {"Code": "AuthFailure.SECRETID", "Message": "denied SECRETID SECRETKEY TOKEN"}
    opener = _FakeOpener({"Response": {"Error": error}})
    creds = {"TmpSecretId": "SECRETID", "TmpSecretKey": "SECRETKEY", "Token": "TOKEN"}
    with pytest.raises(CredentialError) as excinfo:
        configure.check_identity(creds, opener=opener)
    message = str(excinfo.value)
    assert "AuthFailure" in message and "denied" in message
    for secret in ("SECRETID", "SECRETKEY", "TOKEN"):
        assert secret not in message


def test_check_identity_non_json_response_rejected(configure):
    opener = _FakeOpener(b"not-json")
    creds = {"TmpSecretId": "i", "TmpSecretKey": "k", "Token": ""}
    with pytest.raises(CredentialError):
        configure.check_identity(creds, opener=opener)


def test_write_config_write_failure_propagates_oserror(configure, tmp_path, monkeypatch):
    class FailingStream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def write(self, text):
            raise OSError("disk full")

    monkeypatch.setattr(os, "fdopen", lambda *a, **k: FailingStream())
    path = tmp_path / "conf.json"
    creds = {"TmpSecretId": "i", "TmpSecretKey": "k", "Token": ""}
    with pytest.raises(OSError, match="disk full"):
        configure.write_config(path, creds)


@pytest.mark.parametrize("data", [
    {"Response": {}},
    {"Response": {"AccountId": "1"}},
    {"Response": "nope"},
    {"NotResponse": {}},
    ["not", "a", "dict"],
])
def test_check_identity_malformed_response_rejected(configure, data):
    opener = _FakeOpener(data)
    creds = {"TmpSecretId": "i", "TmpSecretKey": "k", "Token": ""}
    with pytest.raises(CredentialError):
        configure.check_identity(creds, opener=opener)


# --- migrated transports -----------------------------------------------------

SUBMIT_V1 = ROOT / "storage/rl/rl_tione_td3_fql_v1_20261027/submit.py"
SUBMIT_V1R1 = ROOT / "storage/rl/rl_tione_td3_fql_v1r1_20261027/submit.py"
CLOUD_API = (ROOT / "storage/rl/explore_submit_failure_investigation_20261101"
             / "formal_package_preparation_20261101/cloud_api.py")
CLOUD_CONTROL = ROOT / "storage/rl/ppo_fleet_lora_independent_v1_20261104/cloud_control.py"


STORAGE_PRESENT = all(p.exists() for p in
                      (SUBMIT_V1, SUBMIT_V1R1, CLOUD_API, CLOUD_CONTROL))
requires_storage = pytest.mark.skipif(
    not STORAGE_PRESENT, reason="git-ignored storage packages absent on clean checkout")


@requires_storage
@pytest.mark.parametrize("path", [SUBMIT_V1, SUBMIT_V1R1, CLOUD_API, CLOUD_CONTROL])
def test_transport_uses_resolver_not_container_sts(path):
    source = path.read_text()
    assert "QCLOUD_CONTAINER_INSTANCE_CREDENTIALS_URL" not in source
    assert "load_credentials" in source


@requires_storage
def test_submit_client_passes_personal_credentials(clean_env, monkeypatch):
    monkeypatch.setenv("TENCENTCLOUD_SECRET_ID", "pid")
    monkeypatch.setenv("TENCENTCLOUD_SECRET_KEY", "pkey")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:1")
    real_environ = os.environ
    monkeypatch.setattr(os, "environ", dict(os.environ))
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    tikit = types.ModuleType("tikit")
    tikit_client = types.ModuleType("tikit.client")
    tikit_client.Client = FakeClient
    tikit.client = tikit_client
    monkeypatch.setitem(sys.modules, "tikit", tikit)
    monkeypatch.setitem(sys.modules, "tikit.client", tikit_client)

    for name, path in (("submit_v1", SUBMIT_V1), ("submit_v1r1", SUBMIT_V1R1)):
        captured.clear()
        module = _load_module(name, path)
        module.client()
        assert captured == {"secret_id": "pid", "secret_key": "pkey", "token": "",
                            "region": "ap-beijing"}
    assert "HTTPS_PROXY" not in os.environ
    assert real_environ.get("HTTPS_PROXY") == "http://proxy.invalid:1"


@requires_storage
def test_cloud_control_call_empty_token_header(clean_env, monkeypatch):
    monkeypatch.setenv("TENCENTCLOUD_SECRET_ID", "pid")
    monkeypatch.setenv("TENCENTCLOUD_SECRET_KEY", "pkey")
    monkeypatch.setenv("REGION", "ap-beijing")
    opener = _FakeOpener({"Response": {"Id": "task-1", "RequestId": "r"}})
    monkeypatch.setattr(urllib.request, "build_opener", lambda *a, **k: opener)
    module = _load_module("cloud_control", CLOUD_CONTROL)
    result = module.call("DescribeTrainingTasks", {"Limit": 1})
    assert result["Id"] == "task-1"
    (request,) = opener.requests
    assert request.get_header("X-tc-token") is None
    assert "Credential=pid/" in request.get_header("Authorization")


@requires_storage
def test_cloud_api_persists_response_with_empty_token(clean_env, monkeypatch, tmp_path):
    monkeypatch.setenv("TENCENTCLOUD_SECRET_ID", "pid")
    monkeypatch.setenv("TENCENTCLOUD_SECRET_KEY", "pkey")
    monkeypatch.setenv("REGION", "ap-beijing")
    payload = {"ResourceGroupSet": [], "TotalCount": 0, "RequestId": "r1"}
    opener = _FakeOpener({"Response": payload})
    monkeypatch.setattr(urllib.request, "build_opener", lambda *a, **k: opener)
    module = _load_module("cloud_api", CLOUD_API)
    client = module.Client(tmp_path)
    result = client.call("DescribeBillingResourceGroups", {"Offset": 0, "Limit": 1})
    assert result["RequestId"] == "r1"
    (request,) = opener.requests
    assert request.get_header("X-tc-token") is None
    saved = list(tmp_path.glob("*_DescribeBillingResourceGroups.json"))
    assert len(saved) == 1
    record = json.loads(saved[0].read_text())
    assert record["response"]["Response"]["RequestId"] == "r1"
