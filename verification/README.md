# Release validation

## 0.4.0 evidence

- [demos.json](demos.json) contains the captured terminal output, including all 46 turns of the verified public history. [Reproduction guide](../docs/demos.md)
- [candidates.json](candidates.json) records every timed sample, decisions and Python allocation peaks. [sessions.json](sessions.json) reports Linux process memory across 256 independent sessions. [Method and limitations](../docs/workloads.md)
- [trillions-0.4.json](trillions-0.4.json) repeats the full occurrence comparison. See [the original method](../docs/trillions.md).
- [GitHub Actions](https://github.com/Rahulchaube1/TokenSplice-/actions/workflows/check.yml) runs the cross-platform suite, offline example checks, packaging and SDK integration checks. The provider responses are simulated. No production billing data is used.

## 0.3.0 shared-prompt check

[trillions.json](trillions.json) records a full run of [benchmarks/trillions.py](../benchmarks/trillions.py) against the installed 0.3.0 wheel. It compares the contents and token IDs of every block occurrence in the edited snapshot with precomputed references. The [experiment notes](../docs/trillions.md) describe how repetition affects the result. The default CI run uses the small configuration and compares it with one full upstream encode.

## 0.2.0 baseline

The original 0.2.0 wheel was installed into separate Linux x86-64 environments using Python 3.12.14 and 3.13.5. Both ran the complete pytest suite. The 3.12 report measures statement coverage in the installed library. It cannot guarantee correct behavior for every input or environment. For current checks, see the repository Actions tab.

- **pytest312.txt** and **pytest313.txt** contain the test summaries. Installation paths are shortened.
- **fuzz.json** records fixed-seed synthetic differential tests with the installed 3.12 wheel. See benchmarks/fuzz.py.
- **large.json** records a 3.13 stress check using an initial string of "test word " repeated 150,000 times. One batch replaced the first character of each 3,000-character interval with a hyacinth emoji. Eight independent branches inserted the character 字 at the recorded positions, applied token patches and matched an upstream full encode.
- **summary.csv**, **raw_us.csv** and **metadata.json** document the measured 0.2.0 source benchmark. The library code matches the tested wheel. See docs/benchmarks.md.
- Ruff lint and formatting checks, strict mypy checks, pip check and Twine package checks succeeded. No public release was uploaded.

The original 0.2.0 validation records are preserved here. The repository also includes a demo, packaging metadata and documentation added after the benchmark.
