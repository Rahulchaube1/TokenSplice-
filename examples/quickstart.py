"""Four local examples. Run after installing TokenSplice."""

from tokensplice import Edit, Prompt, Stream, count


def main() -> None:
    stream = Stream.start()
    for chunk in ["hel", "lo", " नमस्ते", " 世界 🌍"]:
        stream = stream.append(chunk)
        print(f"{len(stream)} characters, {stream.count} tokens")
    assert stream.count == count("hello नमस्ते 世界 🌍")

    # Reuse a long prompt when trying alternatives against a token budget.
    base = Prompt.from_text("Summarize the changes.\n" + "A code fragment.\n" * 1000)
    budget = base.count + 10
    for option in ["Use bullets.", "Use a table with all the details." * 10]:
        candidate = base.append(option)
        if candidate.count <= budget:
            print(f"Candidate fits with {budget - candidate.count} tokens left.")

    # Maintain the old list of IDs in place when changing one section.
    ids = base.ids()
    revised, patch = base.replace_with_patch(0, 9, "Review")
    patch.apply_to(ids)
    assert ids == revised.ids()
    print(f"Re-encoded {revised.reencoded_chars} of {len(revised)} characters.")

    # Every position in a batch belongs to the original text.
    p = Prompt.from_text("From Mia to Eli")
    new = p.replace_many([Edit(12, 15, "Leo"), Edit(5, 8, "Ada")])
    assert new.text == "From Ada to Leo" and new.verify()
    assert p.sync(new.text).ids() == new.ids()


if __name__ == "__main__":
    main()
