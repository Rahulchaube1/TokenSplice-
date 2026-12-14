# Release validation

The original 0.2.0 wheel was installed into separate Linux x86-64 environments using Python 3.12.14 and 3.13.5. Both ran the complete pytest suite. The 3.12 report measures statement coverage in the installed library. It cannot guarantee correct behavior for every input or environment. For current checks, see the repository Actions tab.

- **pytest312.txt** and **pytest313.txt** contain the test summaries. Installation paths are shortened.
- **fuzz.json** records fixed-seed synthetic differential tests with the installed 3.12 wheel. See benchmarks/fuzz.py.
- **large.json** records a 3.13 stress check using an initial string of "test word " repeated 150,000 times. One batch replaced the first character of each 3,000-character interval with a hyacinth emoji. Eight independent branches inserted the character 字 at the recorded positions, applied token patches and matched an upstream full encode.
- **summary.csv**, **raw_us.csv** and **metadata.json** document the measured 0.2.0 source benchmark. The library code matches the tested wheel. See docs/benchmarks.md.
- Ruff lint and formatting checks, strict mypy checks, pip check and Twine package checks succeeded. No public release was uploaded.

The original 0.2.0 validation records are preserved here. The repository also includes a demo, packaging metadata and documentation added after the benchmark.
