"""Download public dataset rows as inert JSON. Only render role and text."""

import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path

SOURCE = "https://datasets-server.huggingface.co/rows?dataset=nebius%2FSWE-agent-trajectories&config=default&split=train&offset={}&length=1"
CACHE = Path(__file__).parent / "data"
OFFSETS = range(0, 80000, 5000)


def fetch(i):
    path = CACHE / f"{i}.json"
    for attempt in range(3):
        try:
            if not path.exists():
                with urllib.request.urlopen(SOURCE.format(i), timeout=35) as r:
                    raw = r.read(4000000)
                entry = json.loads(raw)["rows"][0]
                if entry["row_idx"] != i or entry["truncated_cells"]:
                    raise ValueError(f"Unexpected or truncated row {i}")
                path.write_bytes(raw)
            row = json.loads(path.read_bytes())["rows"][0]["row"]
            print(i, row["instance_id"], len(row["trajectory"]), path.stat().st_size, flush=True)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def turns(i):
    row = json.loads((CACHE / f"{i}.json").read_bytes())["rows"][0]["row"]
    prev = ""
    parts = []
    for msg in row["trajectory"]:
        # Plain text for each request immediately before a recorded agent answer.
        if msg["role"] == "ai" and prev:
            parts.append(prev)
            prev = ""
        content = msg["system_prompt"] if msg["role"] == "system" else msg["text"]
        assert isinstance(content, str)
        prev += f"[{msg['role']}]\n{content}\n"
    return row["instance_id"], parts


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, OFFSETS))
