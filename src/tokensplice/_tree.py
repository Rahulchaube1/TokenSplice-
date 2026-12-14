"""Immutable AVL rope. Nodes carry both character and token positions."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TypeAlias


@dataclass(frozen=True, slots=True, eq=False)
class Leaf:
    text: str = field(repr=False)
    count: int
    packed: bytes | None = field(repr=False)
    height: int = field(init=False, default=1)
    blocks: int = field(init=False, default=1)

    @property
    def chars(self) -> int:
        return len(self.text)


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Branch:
    left: Node
    right: Node
    height: int = field(init=False)
    chars: int = field(init=False)
    count: int = field(init=False)
    blocks: int = field(init=False)

    def __post_init__(self) -> None:
        a, b = self.left, self.right
        object.__setattr__(self, "height", 1 + max(a.height, b.height))
        object.__setattr__(self, "chars", a.chars + b.chars)
        object.__setattr__(self, "count", a.count + b.count)
        object.__setattr__(self, "blocks", a.blocks + b.blocks)


Node: TypeAlias = Leaf | Branch
Tree: TypeAlias = Node | None


def build(blocks: list[Leaf]) -> Tree:
    """Build a balanced tree from ordered leaves in linear time."""

    def descend(start: int, end: int) -> Node:
        if end - start == 1:
            return blocks[start]
        mid = (start + end) // 2
        return Branch(descend(start, mid), descend(mid, end))

    return descend(0, len(blocks)) if blocks else None


def _balance(a: Node, b: Node) -> Branch:
    # Joining two AVL paths can produce a difference of two. Use a single
    # rotation for an outside-heavy child and a double rotation otherwise.
    if a.height > b.height + 1:
        assert isinstance(a, Branch)
        x, y = a.left, a.right
        if x.height >= y.height:
            return Branch(x, Branch(y, b))
        assert isinstance(y, Branch)
        return Branch(Branch(x, y.left), Branch(y.right, b))
    if b.height > a.height + 1:
        assert isinstance(b, Branch)
        x, y = b.left, b.right
        if y.height >= x.height:
            return Branch(Branch(a, x), y)
        assert isinstance(x, Branch)
        return Branch(Branch(a, x.left), Branch(x.right, y))
    return Branch(a, b)


def _join(a: Node, b: Node) -> Node:
    if a.height > b.height + 1:
        assert isinstance(a, Branch)
        return _balance(a.left, _join(a.right, b))
    if b.height > a.height + 1:
        assert isinstance(b, Branch)
        return _balance(_join(a, b.left), b.right)
    return Branch(a, b)


def join(a: Tree, b: Tree) -> Tree:
    if a is None:
        return b
    if b is None:
        return a
    return _join(a, b)


def split(root: Tree, at: int) -> tuple[Tree, Tree]:
    """Split at a known leaf boundary. Never cut a tokenized leaf."""
    if at == 0:
        return None, root
    if root is not None and at == root.chars:
        return root, None
    if not isinstance(root, Branch):
        raise ValueError("not a block boundary")
    if at < root.left.chars:
        a, b = split(root.left, at)
        return a, join(b, root.right)
    if at == root.left.chars:
        return root.left, root.right
    a, b = split(root.right, at - root.left.chars)
    return join(root.left, a), b


def locate(root: Node, at: int) -> tuple[int, Leaf]:
    """Find the start and leaf containing character at."""
    start = 0
    while isinstance(root, Branch):
        border = start + root.left.chars
        if at < border:
            root = root.left
        else:
            start = border
            root = root.right
    return start, root


def leaves(root: Tree, *, reverse: bool = False) -> Iterator[Leaf]:
    if root is None:
        return
    stack = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, Leaf):
            yield node
        elif reverse:
            stack.extend((node.left, node.right))
        else:
            stack.extend((node.right, node.left))


def read(root: Tree, start: int, stop: int) -> Iterator[str]:
    """Read a character interval while skipping unrelated subtrees."""
    if start == stop or root is None:
        return
    if isinstance(root, Leaf):
        yield root.text[start:stop]
        return
    border = root.left.chars
    if start < border:
        yield from read(root.left, start, min(border, stop))
    if stop > border:
        yield from read(root.right, max(0, start - border), stop - border)
