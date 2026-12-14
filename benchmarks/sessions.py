"""Linux process memory for 256 independently built active sessions in each mode."""

import gc
import json
import platform
import subprocess
import sys
from pathlib import Path

from candidates import FILES, ROOT

from tokensplice import Prompt, Stream, __version__, count

MODES = ("stream", "count_only", "editable")
SESSIONS = 256


def rss():
    fields = Path("/proc/self/status").read_text().splitlines()
    return int(next(line.split()[1] for line in fields if line.startswith("VmRSS:"))) * 1024


def measure(mode):
    # Use the same code as the candidate benchmark. Each session has a unique
    # label and its own independent state. No subtree sharing across sessions.
    text = "\n".join(
        (ROOT / "src/tokensplice" / name).read_text(encoding="utf-8") for name in FILES
    )
    count(text)
    gc.collect()
    before = rss()
    states = []
    for i in range(SESSIONS):
        source = f"Session {i:06d}\n{text}"
        if mode == "stream":
            state = Stream.start(max_pending_chars=128).append(source)
        else:
            state = Prompt.from_text(source, keep_ids=mode == "editable")
        states.append(state)
    del source
    gc.collect()
    after = rss()
    retained = sum(s.pending_chars if isinstance(s, Stream) else len(s) for s in states)
    return {
        "rss_before_bytes": before,
        "rss_after_bytes": after,
        "retained_chars": retained,
        "logical_chars": sum(map(len, states)),
        "total_tokens": sum(s.count for s in states),
    }


if __name__ == "__main__":
    if sys.platform != "linux":
        raise SystemExit("RSS sampling requires Linux /proc")
    if len(sys.argv) == 2 and sys.argv[1] in MODES:
        print(json.dumps(measure(sys.argv[1])))
    else:
        samples = {
            mode: json.loads(subprocess.check_output([sys.executable, __file__, mode]))
            for mode in MODES
        }
        if len({(row["logical_chars"], row["total_tokens"]) for row in samples.values()}) != 1:
            raise RuntimeError("session totals differ")
        print(
            json.dumps(
                {
                    "sessions": SESSIONS,
                    "tokensplice": __version__,
                    "python": platform.python_version(),
                    "machine": platform.machine(),
                    "platform": platform.system(),
                    "modes": samples,
                },
                indent=2,
            )
        )
