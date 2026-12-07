#!/usr/bin/env python3
"""Writes the apps' design-token code from design/tokens.json.

  python3 design/generate_tokens.py           rewrite the code
  python3 design/generate_tokens.py --check   exit 1 if the code is out of date

iOS: the block between the GENERATED markers in ApolloTheme.swift (ApolloPalette and DesignTokens).
Android: ui/theme/Color.kt (the Material palette) and ui/theme/DesignTokens.kt (shared sizes and opacities).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKENS = ROOT / "design" / "tokens.json"
IOS_THEME = ROOT / "ios/LLMHub/Sources/LLMHub/ApolloTheme.swift"
ANDROID_THEME = ROOT / "android/app/src/main/java/com/llmhub/llmhub/ui/theme"
ANDROID_COLORS = ANDROID_THEME / "Color.kt"
ANDROID_TOKENS = ANDROID_THEME / "DesignTokens.kt"

BEGIN = "// BEGIN GENERATED design tokens: edit design/tokens.json and run `python3 design/generate_tokens.py`."
END = "// END GENERATED design tokens"
HEADER = "// Generated from design/tokens.json by design/generate_tokens.py: edit the tokens, not this file."

HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
NAME = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")


def check_color(name, value):
    if not NAME.match(name) or not HEX.match(value):
        raise SystemExit(f"tokens.json: bad colour {name!r}: {value!r} (want a name and #RRGGBB)")
    return value[1:].upper()


def number(value):
    return f"{value:g}"


def ios_block(tokens):
    ios, shared = tokens["ios"], tokens["shared"]
    lines = [BEGIN, "", "/// The iOS palette (design/tokens.json \"ios\"): the app's only accent colours."]
    lines.append("enum ApolloPalette {")
    for name, value in ios["palette"].items():
        lines.append(f'    static let {name} = Color(hex: "{check_color(name, value)}")')
    lines += ["}", "", "/// Sizes and opacities both apps share (design/tokens.json \"shared\"), in points.", "enum DesignTokens {"]
    for group, kind in (("radius", "CGFloat"), ("spacing", "CGFloat"), ("opacity", "Double")):
        lines.append(f"    enum {group.capitalize()} {{")
        for name, value in shared[group].items():
            if name.startswith("$"):
                continue
            lines.append(f"        static let {name}: {kind} = {number(value)}")
        lines.append("    }")
    lines += ["}", "", END]
    return "\n".join(lines)


def ios_theme(tokens, current):
    block = ios_block(tokens)
    if BEGIN in current:
        start = current.index(BEGIN)
        end = current.index(END, start) + len(END)
        return current[:start] + block + current[end:]
    # First run: the hand-written palette becomes the generated block.
    match = re.search(r"enum ApolloPalette \{.*?\n\}", current, re.S)
    if not match:
        raise SystemExit("ApolloTheme.swift: no ApolloPalette and no GENERATED markers")
    return current[:match.start()] + block + current[match.end():]


def android_colors(tokens):
    android = tokens["android"]
    lines = ["package com.llmhub.llmhub.ui.theme", "", "import androidx.compose.ui.graphics.Color", "", HEADER,
             "// " + android.get("$comment", "")]
    for group in android["palette"]:
        lines += ["", f"// {group['comment']}"]
        for name, value in group["colors"].items():
            lines.append(f"val {name} = Color(0xFF{check_color(name, value)})")
    return "\n".join(lines) + "\n"


def android_tokens(tokens):
    shared = tokens["shared"]
    lines = ["package com.llmhub.llmhub.ui.theme", "", "import androidx.compose.ui.unit.dp", "", HEADER, "",
             "/** Sizes and opacities both apps share (design/tokens.json \"shared\"), in dp. */", "object DesignTokens {"]
    for group in ("radius", "spacing", "opacity"):
        lines.append(f"    object {group.capitalize()} {{")
        for name, value in shared[group].items():
            if name.startswith("$"):
                continue
            lines.append(f"        const val {name} = {number(value)}f" if group == "opacity"
                         else f"        val {name} = {number(value)}.dp")
        lines.append("    }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main():
    check = "--check" in sys.argv[1:]
    tokens = json.loads(TOKENS.read_text())
    outputs = {
        IOS_THEME: ios_theme(tokens, IOS_THEME.read_text()),
        ANDROID_COLORS: android_colors(tokens),
        ANDROID_TOKENS: android_tokens(tokens),
    }
    stale = [path for path, text in outputs.items() if not path.exists() or path.read_text() != text]
    if check:
        for path in stale:
            print(f"out of date: {path.relative_to(ROOT)}")
        sys.exit(1 if stale else 0)
    for path in stale:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(outputs[path])
        tmp.replace(path)
        print(f"wrote {path.relative_to(ROOT)}")
    if not stale:
        print("up to date")


if __name__ == "__main__":
    main()
