from __future__ import annotations

import ast
import functools


@functools.lru_cache(maxsize=256)
def summarize_text(
    text: str,
    max_chars: int = 2000,
    max_items: int = 15,
) -> str:
    """Summarize text, using Python AST parsing for code files."""
    token_estimate = len(text) // 4
    token_budget = max_chars // 4
    if not text or token_estimate <= token_budget:
        return text

    # Skip AST for binary/non-text content.
    non_printable = sum(1 for c in text if not c.isprintable() and not c.isspace())
    is_binary_like = len(text) > 0 and (non_printable / len(text)) > 0.3
    # Only trigger AST summarization for likely code files
    code_markers = (
        "def ", "class ", "import ", "function ", "```",
        ".py", ".js", ".java", ".cpp", ".cs", ".go", ".ts",
    )
    is_likely_code = (not is_binary_like) and any(marker in text for marker in code_markers)
    # Try Python source summarization first
    try:
        tree = ast.parse(text) if is_likely_code else None
    except (SyntaxError, ValueError, MemoryError):
        tree = None

    if tree is not None:
        lines: list[str] = []
        # Module docstring
        docstring = ast.get_docstring(tree)
        if docstring:
            lines.append(f"Docstring: {docstring[:200]}")

        # Imports
        import_lines = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    import_lines.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                module = node.module
                for alias in node.names:
                    import_lines.append(f"{module}.{alias.name}" if module else alias.name)
        if import_lines:
            unique_imports = sorted(set(import_lines))
            if len(unique_imports) > 5:
                lines.append(f"Imports: {', '.join(unique_imports[:5])} ... (+{len(unique_imports) - 5} more)")
            else:
                lines.append(f"Imports: {', '.join(unique_imports)}")

        # Top-level definitions
        defs = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sig = f"{node.name}({', '.join(arg.arg for arg in node.args.args)})"
                defs.append(f"func {node.name}({sig})")
            elif isinstance(node, ast.ClassDef):
                methods = [
                    n.name for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                defs.append(f"class {node.name}(methods={methods})")
        if defs:
            for d in defs[:max_items]:
                lines.append(d)
            if len(defs) > max_items:
                lines.append(f"... (+{len(defs) - max_items} more definitions)")

        summary = "\n".join(lines)
        return f"{summary}\n... (AST summary; original ~{token_estimate} tokens > budget ~{token_budget})"

    # Non-Python fallback: truncate with marker (token-aware)
    half = max_chars // 2
    head = text[:half]
    tail = text[-half:]
    return (
        f"{head}\n... (truncated: ~{len(text)//4} tokens > budget ~{max_chars//4}) ...\n{tail}"
    )
