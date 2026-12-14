# Reproduce the README demos

The nine terminal animations use standard output captured from TokenSplice 0.4.0. The chart and line reveals use presentation timing. Read the [complete output](../verification/demos.json) for a static version. The two earlier diagrams illustrate the large synthetic fixtures separately.

## Run locally

From a clone of the repository, install the package in a clean 64-bit Python environment. These commands assume the repository root is the working directory.

```bash
python -m pip install .
python benchmarks/demos.py stream
python benchmarks/demos.py check
```

The check command runs the local cases and compares their output line for line with the saved transcripts. It skips the public trace unless the JSON is already cached. Use Python UTF-8 mode (`python -X utf8`) on terminals with a legacy encoding.

| Command suffix | Input and check |
| --- | --- |
| `stream` | Read real JSON Lines from the installed CLI and count every prefix independently. |
| `joins` | Compare one boundary that merges tokens with one that can reuse both sides. |
| `patch` | Apply a replacement to the caller's ID list and check it against a fresh encode. |
| `batch` | Rename nine occurrences of a variable in an in-memory copy of [the AVL implementation](../src/tokensplice/_tree.py). |
| `budget` | Compare three real project documents against one 1,024-token input budget. |
| `sync` | Reconcile an edited copy of [the design notes](design.md) without supplying the changed position. |
| `languages` | Count four UTF-8 phrases under both supported vocabularies. |
| `window` | Change the last word in a shared 10.5-trillion-character snapshot and compare a three-ID window. |
| `agent --fetch` | Replay all 46 turns of the public AnalogJ lexicon example with full upstream ID and count comparisons. |

## Replay the public history

```bash
python benchmarks/demos.py agent --fetch
python benchmarks/demos.py check --fetch
```

The fetch option downloads row zero of [Nebius SWE-agent trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) as inert JSON into the ignored benchmarks/data directory if absent. The script hashes the rendered turns and checks their identity against [the original metadata](../verification/metadata.json). It prints only counts and the public issue identifier. The animation plots all 46 turns and shows six table rows for readability. The gray bars show total characters and the gold section shows the part encoded during that update.

## Rebuild the animations

The [capture and rendering script](../tools/render_demos.py) requires Pillow, DejaVu Sans Mono, Noto Sans Devanagari and Noto Sans CJK at the Linux paths in the script. The library itself has no graphics dependencies. Use a UTF-8 terminal with the fonts installed and run the public history once before recapturing.

```bash
python -m pip install Pillow
python tools/render_demos.py --capture
python benchmarks/demos.py check
```

Without `--capture`, rendering reads the saved JSON and does not need the dataset. Review changes to output whenever an example, encoding or input document changes. Regeneration should never be used to conceal a failed correctness check.

For the separate synthetic demonstrations, run [examples/demo.py](../examples/demo.py) or follow the [full traversal guide](trillions.md).
