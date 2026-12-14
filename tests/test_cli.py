import json
import os
import subprocess
import sys

import pytest
import tiktoken

from tokensplice import __version__
from tokensplice._core import EncodingError, _read


def command(*args, data=b""):
    return subprocess.run(
        [sys.executable, "-m", "tokensplice", *args],
        input=data,
        capture_output=True,
        timeout=20,
        check=False,
        env={**os.environ, "TIKTOKEN_CACHE_DIR": "", "HTTPS_PROXY": "http://127.0.0.1:1"},
    )


def test_cli_utf8_and_newlines(tmp_path):
    text = "hello\r\n世界 🇮🇳.\n"
    f = tmp_path / "input.txt"
    f.write_bytes(text.encode())
    ref = tiktoken.get_encoding("cl100k_base").encode_ordinary
    assert json.loads(command("ids", "-e", "cl100k_base", str(f)).stdout) == ref(text)
    assert int(command("count", data=text.encode()).stdout) == len(
        tiktoken.get_encoding("o200k_base").encode_ordinary(text)
    )
    proc = command("stream", "-e", "cl100k_base", "--chunk-size", "3", data=text.encode())
    assert proc.returncode == 0
    results = [json.loads(line) for line in proc.stdout.splitlines()]
    assert results[-1]["chars"] == len(text)
    for row in results:
        assert row["count"] == len(ref(text[: row["chars"]]))
    assert json.loads(command("stream").stdout) == dict(chars=0, count=0)
    assert __version__.encode() in command("--version").stdout


def test_cli_validation():
    for args, data in [
        (("count", "--max-chars", "2"), b"123"),
        (("ids",), b"\xff"),
        (("count", "--chunk-size", "2"), b""),
        (("stream", "--chunk-size", "0"), b""),
    ]:
        proc = command(*args, data=data)
        assert proc.returncode != 0 and proc.stderr and not proc.stdout
        assert b"Traceback" not in proc.stderr


def test_offline_and_tampering():
    script = """import socket, sys
def reject(event,args):
    if event in ('socket.connect','socket.getaddrinfo'):
        raise AssertionError(event)
sys.addaudithook(reject)
from tokensplice import count, ENCODINGS
assert all(count("hello",encoding=name)==1 for name in ENCODINGS)
"""
    subprocess.run([sys.executable, "-c", script], timeout=20, check=True)
    with pytest.raises(EncodingError, match="checksum"):
        _read("o200k_base", ".json", "bad")
    with pytest.raises(EncodingError, match="cannot load"):
        _read("missing", ".json", "bad")


def test_in_process_file_stream(tmp_path, capsys):
    from tokensplice.cli import main

    path = tmp_path / "text"
    path.write_bytes(b"hel")
    assert main(["count", str(path)]) == 0
    assert capsys.readouterr().out.strip() == "1"
    assert main(["ids", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == [4161]
    assert main(["stream", str(path), "--chunk-size", "1"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 3
    path.write_bytes(b"")
    assert main(["stream", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"count": 0, "chars": 0}
    path.write_bytes(b"abcdef")
    assert main(["count", str(path), "--max-chars", "4"]) == 1
    assert "exceeds" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["stream", str(path), "--chunk-size", "-1"])


def test_entrypoint(monkeypatch, capsys):
    import runpy

    monkeypatch.setattr(sys, "argv", ["tokensplice", "--version"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("tokensplice", run_name="__main__")
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"tokensplice {__version__}"
