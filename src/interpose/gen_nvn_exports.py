#!/usr/bin/env python3
"""Generate canonical C++20 NVN export table data from NVN export declarations."""

import argparse
import pathlib
import re
import sys

ENTRY_RE = re.compile(
    r'^new\("(?P<name>[^"]+)",\s*'
    r'new HostCallSignature\((?P<sig>[^)]+)\),\s*'
    r'.*,\s*S(?P<idx>\d+),\s*'
    r'(?P<blocking>true|false),\s*'
    r'(?P<implemented>true|false)\),?$'
)

VALID_TYPES = {"Void", "I32", "I64", "F32", "F64"}


def parse_exports(source_path: pathlib.Path):
    text = source_path.read_text(encoding="utf-8")
    match = re.search(
        r"private static NvnExport\[\] CreateExports\(\)\s*\{(.*?)\n\s*\}",
        text,
        re.S,
    )
    if not match:
        raise RuntimeError(f"Could not find CreateExports() in {source_path}")

    entries = []
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if not line.startswith('new("'):
            continue
        m = ENTRY_RE.match(line)
        if not m:
            raise RuntimeError(f"Failed to parse entry line: {line}")
        name = m.group("name")
        raw_types = [t.strip() for t in m.group("sig").split(",")]
        types = []
        for t in raw_types:
            if not t.startswith("HostCallType."):
                raise RuntimeError(f"Unexpected HostCallType token {t!r} in {name}")
            short = t.split(".", 1)[1]
            if short not in VALID_TYPES:
                raise RuntimeError(f"Unknown AbiType {short!r} in {name}")
            types.append(short)
        ret_type = types[0]
        arg_types = types[1:]
        if any(a == "Void" for a in arg_types):
            raise RuntimeError(f"Void argument in {name}")
        if len(arg_types) > 8:
            raise RuntimeError(f"Too many arguments ({len(arg_types)}) in {name}")
        idx = int(m.group("idx"))
        blocking = m.group("blocking") == "true"
        implemented = m.group("implemented") == "true"
        entries.append((idx, name, ret_type, arg_types, blocking, implemented))

    if not entries:
        raise RuntimeError("Parsed zero NVN exports")

    # Verify strict index contiguity and ASCII sort order
    for expected_idx, entry in enumerate(entries):
        if entry[0] != expected_idx:
            raise RuntimeError(f"Expected index {expected_idx}, got {entry[0]} ({entry[1]})")
    names = [e[1] for e in entries]
    if names != sorted(names) or len(set(names)) != len(names):
        raise RuntimeError("NVN exports are not strictly sorted and unique")

    return entries


def format_entry(idx: int, name: str, ret_type: str, arg_types: list[str], blocking: bool, implemented: bool) -> str:
    hook_id_expr = (
        "abi::kHookNvnBootstrapLoader"
        if name == "nvnBootstrapLoader"
        else f"abi::kHookNvnBase + {idx}u"
    )
    padded_args = [f"AbiType::{a}" for a in arg_types] + ["AbiType::Void"] * (8 - len(arg_types))
    args_str = ", ".join(padded_args)
    return (
        f'NvnExportInfo{{"{name}", {idx}u, {hook_id_expr}, '
        f"abi::kInterposeRegionBase + {idx}ULL * kNvnSyntheticStubStride, "
        f"AbiType::{ret_type}, {len(arg_types)}u, {{{args_str}}}, "
        f'{"true" if blocking else "false"}, {"true" if implemented else "false"}}}'
    )


def generate_inc(entries) -> str:
    lines = [
        "// Generated from NVN export declarations by gen_nvn_exports.py.",
        "// Do not edit by hand; re-run gen_nvn_exports.py to regenerate.",
        f"// Total canonical NVN exports: {len(entries)}",
        "",
    ]
    for entry in entries:
        lines.append(f"    {format_entry(*entry)},")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=pathlib.Path,
        required=True,
        help="Path to NVN export definitions source file",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "nvn_exports_data.inc",
        help="Output .inc path",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if output file differs from regenerated content",
    )
    args = parser.parse_args()

    entries = parse_exports(args.source)
    rendered = generate_inc(entries)

    if args.check:
        current = args.output.read_text(encoding="utf-8") if args.output.exists() else ""
        if current != rendered:
            print(f"Mismatch: {args.output} is out of date", file=sys.stderr)
            return 1
        print(f"OK: {len(entries)} NVN exports verified in {args.output}")
        return 0

    args.output.write_text(rendered, encoding="utf-8")
    print(f"Wrote {len(entries)} NVN exports to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
