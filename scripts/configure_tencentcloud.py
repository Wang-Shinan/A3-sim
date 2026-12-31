"""Store or verify personal Tencent Cloud credentials for roboloop scripts."""
import argparse
import datetime
import getpass
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboloop.tencentcloud_credentials import CONFIG_PATH, CredentialError, load_credentials  # noqa: E402

STS_HOST = "sts.tencentcloudapi.com"
STS_VERSION = "2018-08-13"


def write_config(path, credentials, overwrite=False):
    """Write the credential JSON file exclusively; never truncate silently."""
    path = Path(path)
    if not path.parent.exists():
        path.parent.mkdir(parents=True, mode=0o700)
    payload = {"SecretId": credentials["TmpSecretId"], "SecretKey": credentials["TmpSecretKey"]}
    if credentials["Token"]:
        payload["Token"] = credentials["Token"]
    encoded = json.dumps(payload, indent=2) + "\n"
    flags = os.O_WRONLY | os.O_CREAT
    flags |= os.O_TRUNC if overwrite else os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        stream = os.fdopen(fd, "w", encoding="utf-8")
    except Exception:
        os.close(fd)
        raise
    with stream:
        stream.write(encoded)
    return path


def _sign(key, message):
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def identity_request(credentials, region, timestamp=None):
    """Build the signed STS GetCallerIdentity request; makes no network calls."""
    timestamp = int(timestamp if timestamp is not None else time.time())
    date = datetime.datetime.fromtimestamp(timestamp, datetime.timezone.utc).strftime("%Y-%m-%d")
    payload = b"{}"
    content_type = "application/json; charset=utf-8"
    canonical = (
        f"POST\n/\n\ncontent-type:{content_type}\nhost:{STS_HOST}\n\ncontent-type;host\n"
        + hashlib.sha256(payload).hexdigest()
    )
    scope = f"{date}/sts/tc3_request"
    text = (
        f"TC3-HMAC-SHA256\n{timestamp}\n{scope}\n"
        + hashlib.sha256(canonical.encode()).hexdigest()
    )
    key = ("TC3" + credentials["TmpSecretKey"]).encode()
    for component in (date, "sts", "tc3_request"):
        key = _sign(key, component)
    signature = hmac.new(key, text.encode(), hashlib.sha256).hexdigest()
    headers = {
        "Content-Type": content_type,
        "Host": STS_HOST,
        "Authorization": (
            f"TC3-HMAC-SHA256 Credential={credentials['TmpSecretId']}/{scope}, "
            f"SignedHeaders=content-type;host, Signature={signature}"
        ),
        "X-TC-Action": "GetCallerIdentity",
        "X-TC-Version": STS_VERSION,
        "X-TC-Region": region,
        "X-TC-Timestamp": str(timestamp),
    }
    if credentials["Token"]:
        headers["X-TC-Token"] = credentials["Token"]
    return urllib.request.Request(f"https://{STS_HOST}/", data=payload, headers=headers)


def check_identity(credentials=None, opener=None, region=None):
    """Call STS GetCallerIdentity; returns the parsed Response dict.

    Only identity fields are safe to print. API errors are reported as
    code/message without credential material or raw HTTP output.
    """
    credentials = load_credentials() if credentials is None else credentials
    region = region or os.environ.get("REGION", "ap-beijing")
    request = identity_request(credentials, region)
    if opener is None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=20) as response:
            try:
                data = json.load(response)
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise CredentialError("STS GetCallerIdentity returned a non-JSON response")
    except urllib.error.HTTPError as exc:
        try:
            data = json.load(exc)
        except Exception:
            raise CredentialError(f"STS GetCallerIdentity failed with HTTP {exc.code}")
    except CredentialError:
        raise
    except OSError as exc:
        raise CredentialError(f"STS GetCallerIdentity request failed: {exc.__class__.__name__}")
    if not isinstance(data, dict) or not isinstance(data.get("Response"), dict):
        raise CredentialError("STS GetCallerIdentity returned a malformed response")
    result = data["Response"]
    if "Error" in result:
        error = result["Error"] if isinstance(result["Error"], dict) else {}
        code, message = str(error.get("Code")), str(error.get("Message"))
        for value in credentials.values():
            if value:
                code = code.replace(value, "[REDACTED]")
                message = message.replace(value, "[REDACTED]")
        raise CredentialError(f"STS GetCallerIdentity error {code}: {message}")
    if not result.get("AccountId") or not result.get("UserId"):
        raise CredentialError("STS GetCallerIdentity returned no identity fields")
    return result


def interactive_configure(path):
    secret_id = getpass.getpass("SecretId: ").strip()
    secret_key = getpass.getpass("SecretKey: ").strip()
    token = getpass.getpass("Token (optional, empty for long-lived keys): ").strip()
    if not secret_id or not secret_key:
        raise CredentialError("SecretId and SecretKey are required.")
    return {"TmpSecretId": secret_id, "TmpSecretKey": secret_key, "Token": token}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="verify stored credentials via STS GetCallerIdentity")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing credential file")
    parser.add_argument("--path", type=Path, default=CONFIG_PATH,
                        help="credential file location")
    args = parser.parse_args(argv)
    try:
        if args.check:
            result = check_identity(credentials=load_credentials(args.path))
            fields = {k: result.get(k) for k in
                      ("Type", "AccountId", "UserId", "PrincipalId", "Arn", "RequestId")}
            print(json.dumps(fields, indent=2, ensure_ascii=False))
            return 0
        if args.path.exists() and not args.overwrite:
            raise FileExistsError(args.path)
        credentials = interactive_configure(args.path)
        destination = write_config(args.path, credentials, overwrite=args.overwrite)
        print(f"Wrote credentials to {destination} (mode 600).")
        return 0
    except FileExistsError:
        print(f"{args.path} already exists; pass --overwrite to replace it.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Error: cannot write {args.path}: {exc.__class__.__name__}", file=sys.stderr)
        return 1
    except CredentialError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
