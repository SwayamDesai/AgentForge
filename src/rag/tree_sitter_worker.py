"""One-shot native Tree-sitter worker isolated from the indexing process."""

from __future__ import annotations

import json
import sys
from typing import Any

from tree_sitter_language_pack import get_parser

_SYMBOL_TYPES = {
    "decorated_definition",
    "function_definition",
    "function_declaration",
    "method_definition",
    "method_declaration",
    "class_definition",
    "class_declaration",
    "interface_declaration",
    "type_declaration",
    "type_spec",
    "struct_item",
    "enum_item",
    "trait_item",
    "impl_item",
    "function_item",
    "mod_item",
    "singleton_method",
}


def main() -> None:
    grammar = sys.argv[1]
    source = sys.stdin.read().encode("utf-8")
    tree = get_parser(grammar).parse(source)
    if tree.root_node.has_error:
        raise SystemExit(2)
    symbols: list[dict[str, Any]] = []

    def visit(node: Any, parent: str | None, depth: int) -> None:
        is_symbol = node.type in _SYMBOL_TYPES
        current_parent = parent
        child_depth = depth
        if is_symbol:
            name_node = node.child_by_field_name("name")
            name = (
                source[name_node.start_byte : name_node.end_byte].decode(
                    "utf-8", errors="replace"
                )
                if name_node is not None
                else None
            )
            symbols.append(
                {
                    "start": node.start_point.row,
                    "end": node.end_point.row + (1 if node.end_point.column else 0),
                    "name": name,
                    "node_type": node.type,
                    "parent": parent,
                    "depth": depth,
                }
            )
            current_parent = name or parent
            child_depth += 1
        for child in node.named_children:
            visit(child, current_parent, child_depth)

    visit(tree.root_node, None, 0)
    print(json.dumps(sorted(symbols, key=lambda item: (item["start"], item["end"]))))


if __name__ == "__main__":
    main()
