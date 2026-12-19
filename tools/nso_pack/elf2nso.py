#!/usr/bin/env python3
"""
elf2nso.py - Pure Python 3 Switch AArch64 ELF64 compiler, linker, NSO0 packer, and verifier.

Zero external pip dependencies (Python 3 stdlib only).
Supports:
  - Compiling AArch64 .c/.S sources with clang (--target=aarch64-none-elf) and linking via lld
  - Packing ELF64 ET_DYN into spec-compliant Switch NSO0 binaries (0x100-byte NsoHeader,
    optional pure-Python LZ4 raw block compression, SHA-256 segment hashes, Build-ID,
    MOD0 + .dynamic + .dynsym + .dynstr + .rela.dyn + .eh_frame_hdr)
  - Verifying NSO0 binaries (--verify / verify) including LZ4 decompression, SHA-256 checks,
    MOD0 / .dynamic / .dynsym / .rela.dyn validation, and cross-checking against
    src/common/nso_format.hpp and src/runtime/fs/pfs0.cpp layouts.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# =============================================================================
# Switch NSO0 / MOD0 / PFS0 / ELF64 Constants (matching src/common/nso_format.hpp)
# =============================================================================
NSO_MAGIC = 0x304F534E   # b"NSO0"
MOD0_MAGIC = 0x30444F4D  # b"MOD0"
PFS0_MAGIC = 0x30534650  # b"PFS0"

NSO_HEADER_SIZE = 0x100
MOD0_HEADER_SIZE = 0x1C
PFS0_HEADER_SIZE = 0x10
PFS0_ENTRY_SIZE = 0x18

NSO_FLAG_TEXT_COMPRESS = 1 << 0
NSO_FLAG_RO_COMPRESS = 1 << 1
NSO_FLAG_DATA_COMPRESS = 1 << 2
NSO_FLAG_TEXT_HASH = 1 << 3
NSO_FLAG_RO_HASH = 1 << 4
NSO_FLAG_DATA_HASH = 1 << 5

PAGE_SIZE = 0x1000
PAGE_MASK = PAGE_SIZE - 1

# ELF64 constants
ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
EM_AARCH64 = 183

PT_LOAD = 1
PT_DYNAMIC = 2
PT_NOTE = 4

PF_X = 1
PF_W = 2
PF_R = 4

SHT_NOBITS = 8
SHT_NOTE = 7
SHT_DYNSYM = 11

DT_NULL = 0
DT_PLTRELSZ = 2
DT_HASH = 4
DT_STRTAB = 5
DT_SYMTAB = 6
DT_RELA = 7
DT_RELASZ = 8
DT_RELAENT = 9
DT_STRSZ = 10
DT_SYMENT = 11
DT_INIT = 12
DT_FINI = 13
DT_JMPREL = 23
DT_INIT_ARRAY = 25
DT_INIT_ARRAYSZ = 27
DT_GNU_HASH = 0x6FFFFEF5

R_AARCH64_ABS64 = 257
R_AARCH64_GLOB_DAT = 1025
R_AARCH64_JUMP_SLOT = 1026
R_AARCH64_RELATIVE = 1027

NT_GNU_BUILD_ID = 3

# Exact NsoHeader binary layout (0x100 bytes, little-endian):
#   0x00: magic(I), version(I), reserved0(I), flags(I)
#   0x10: text(III), module_name_offset(I)
#   0x20: ro(III), module_name_size(I)
#   0x30: data(III), bss_size(I)
#   0x40: build_id(32s)
#   0x60: text_comp_sz(I), ro_comp_sz(I), data_comp_sz(I)
#   0x6C: reserved1(28s)
#   0x88: api_info_off(I), api_info_sz(I), dynstr_off(I), dynstr_sz(I), dynsym_off(I), dynsym_sz(I)
#   0xA0: text_hash(32s), ro_hash(32s), data_hash(32s)
NSO_HEADER_FMT = "<IIIIIIIIIIIIIIII32sIII28sIIIIII32s32s32s"
assert struct.calcsize(NSO_HEADER_FMT) == NSO_HEADER_SIZE

MOD0_HEADER_FMT = "<Iiiiiii"
assert struct.calcsize(MOD0_HEADER_FMT) == MOD0_HEADER_SIZE

ELF64_SYM_FMT = "<IBBHQQ"
assert struct.calcsize(ELF64_SYM_FMT) == 24

ELF64_DYN_FMT = "<qQ"
assert struct.calcsize(ELF64_DYN_FMT) == 16

ELF64_RELA_FMT = "<QQq"
assert struct.calcsize(ELF64_RELA_FMT) == 24


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


# =============================================================================
# Pure-Python LZ4 Raw Block Compressor & Decompressor (matches src/runtime/fs/nsp.cpp)
# =============================================================================
def _emit_lz4_ext_len(out: bytearray, extra: int) -> None:
    while extra >= 255:
        out.append(255)
        extra -= 255
    out.append(extra)


def lz4_compress_block(src: bytes) -> bytes:
    """Compress raw bytes into an LZ4 raw block (standard Switch NSO format)."""
    n = len(src)
    if n == 0:
        return b""

    min_match = 4
    last_literals = 5
    mf_limit = 12
    max_dist = 0xFFFF
    hash_log = 15
    hash_size = 1 << hash_log

    out = bytearray()
    if n < mf_limit:
        token = min(n, 15) << 4
        out.append(token)
        if n >= 15:
            _emit_lz4_ext_len(out, n - 15)
        out.extend(src)
        return bytes(out)

    htab = [-1] * hash_size
    match_limit = n - last_literals
    mf_end = n - mf_limit

    def hash4(pos: int) -> int:
        v = (
            src[pos]
            | (src[pos + 1] << 8)
            | (src[pos + 2] << 16)
            | (src[pos + 3] << 24)
        )
        return ((v * 2654435761) & 0xFFFFFFFF) >> (32 - hash_log)

    anchor = 0
    ip = 0

    while ip <= mf_end:
        h = hash4(ip)
        ref = htab[h]
        htab[h] = ip

        if (
            ref >= 0
            and 0 < (ip - ref) <= max_dist
            and src[ref] == src[ip]
            and src[ref + 1] == src[ip + 1]
            and src[ref + 2] == src[ip + 2]
            and src[ref + 3] == src[ip + 3]
        ):
            # Extend match (supports overlapping RLE matches!)
            m_len = min_match
            max_m = match_limit - ip
            while m_len < max_m and src[ref + m_len] == src[ip + m_len]:
                m_len += 1

            lit_len = ip - anchor
            m_extra = m_len - min_match
            token = (min(lit_len, 15) << 4) | min(m_extra, 15)
            out.append(token)
            if lit_len >= 15:
                _emit_lz4_ext_len(out, lit_len - 15)
            if lit_len > 0:
                out.extend(src[anchor:ip])

            dist = ip - ref
            out.append(dist & 0xFF)
            out.append((dist >> 8) & 0xFF)

            if m_extra >= 15:
                _emit_lz4_ext_len(out, m_extra - 15)

            ip += m_len
            anchor = ip
            if ip <= mf_end and ip >= 2:
                htab[hash4(ip - 2)] = ip - 2
        else:
            ip += 1

    # Final literal-only sequence
    lit_len = n - anchor
    out.append(min(lit_len, 15) << 4)
    if lit_len >= 15:
        _emit_lz4_ext_len(out, lit_len - 15)
    if lit_len > 0:
        out.extend(src[anchor:n])

    return bytes(out)


def lz4_decompress_block(src: bytes, dst_size: int) -> bytes:
    """Decompress an LZ4 raw block (exact mirror of src/runtime/fs/nsp.cpp)."""
    if dst_size == 0:
        return b""

    src_size = len(src)
    dst = bytearray(dst_size)
    ip = 0
    op = 0

    while ip < src_size:
        token = src[ip]
        ip += 1

        lit_len = token >> 4
        if lit_len == 15:
            while ip < src_size:
                b = src[ip]
                ip += 1
                lit_len += b
                if b != 255:
                    break

        if ip + lit_len > src_size or op + lit_len > dst_size:
            raise ValueError(
                f"LZ4 literal overflow: ip={ip} lit_len={lit_len} src={src_size} op={op} dst={dst_size}"
            )
        if lit_len > 0:
            dst[op : op + lit_len] = src[ip : ip + lit_len]
            ip += lit_len
            op += lit_len

        if ip >= src_size:
            break

        if ip + 2 > src_size:
            raise ValueError("LZ4 truncated match offset")
        offset = src[ip] | (src[ip + 1] << 8)
        ip += 2
        if offset == 0 or offset > op:
            raise ValueError(f"LZ4 invalid match offset {offset} at op={op}")

        match_len = (token & 0x0F) + 4
        if (token & 0x0F) == 15:
            while ip < src_size:
                b = src[ip]
                ip += 1
                match_len += b
                if b != 255:
                    break

        if op + match_len > dst_size:
            raise ValueError(
                f"LZ4 match overflow: op={op} match_len={match_len} dst={dst_size}"
            )

        match_pos = op - offset
        for i in range(match_len):
            dst[op] = dst[match_pos + i]
            op += 1

    if op != dst_size:
        raise ValueError(f"LZ4 decompressed size mismatch: got {op}, expected {dst_size}")
    return bytes(dst)


# =============================================================================
# ELF64 Parser
# =============================================================================
@dataclass
class ElfSection:
    name: str
    sh_type: int
    sh_flags: int
    sh_addr: int
    sh_offset: int
    sh_size: int
    sh_link: int
    sh_entsize: int


@dataclass
class ElfSegment:
    p_type: int
    p_flags: int
    p_offset: int
    p_vaddr: int
    p_filesz: int
    p_memsz: int
    p_align: int


@dataclass
class ParsedElf:
    raw: bytes
    e_type: int
    e_entry: int
    segments: List[ElfSegment]
    sections: Dict[str, ElfSection]


def parse_elf64(raw: bytes) -> ParsedElf:
    if len(raw) < 64 or raw[:4] != ELF_MAGIC:
        raise ValueError("Input is not an ELF binary")
    ei_class, ei_data = raw[4], raw[5]
    if ei_class != ELFCLASS64 or ei_data != ELFDATA2LSB:
        raise ValueError(f"Expected ELF64 little-endian, got class={ei_class} data={ei_data}")

    (
        e_type,
        e_machine,
        _e_version,
        e_entry,
        e_phoff,
        e_shoff,
        _e_flags,
        _e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", raw, 16)

    if e_machine != EM_AARCH64:
        raise ValueError(f"Expected EM_AARCH64 ({EM_AARCH64}), got {e_machine}")

    segments: List[ElfSegment] = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_align = (
            struct.unpack_from("<IIQQQQQQ", raw, off)
        )
        segments.append(
            ElfSegment(p_type, p_flags, p_offset, p_vaddr, p_filesz, p_memsz, p_align)
        )

    sh_raw = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        fields = struct.unpack_from("<IIQQQQIIQQ", raw, off)
        sh_raw.append(fields)

    shstr_data = b""
    if e_shstrndx < len(sh_raw):
        shstr = sh_raw[e_shstrndx]
        shstr_data = raw[shstr[4] : shstr[4] + shstr[5]]

    sections: Dict[str, ElfSection] = {}
    for fields in sh_raw:
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, _info, _align, sh_entsize = fields
        end = shstr_data.find(b"\x00", sh_name)
        name = shstr_data[sh_name:end].decode("utf-8", errors="replace") if end >= 0 else ""
        if name:
            sections[name] = ElfSection(
                name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_entsize
            )

    return ParsedElf(raw=raw, e_type=e_type, e_entry=e_entry, segments=segments, sections=sections)


def extract_build_id(elf: ParsedElf) -> Optional[bytes]:
    sec = elf.sections.get(".note.gnu.build-id")
    if sec is None or sec.sh_size < 16:
        return None
    data = elf.raw[sec.sh_offset : sec.sh_offset + sec.sh_size]
    pos = 0
    while pos + 12 <= len(data):
        namesz, descsz, ntype = struct.unpack_from("<III", data, pos)
        pos += 12
        name_end = pos + align_up(namesz, 4)
        desc_end = name_end + align_up(descsz, 4)
        if desc_end > len(data):
            break
        name = data[pos : pos + namesz].rstrip(b"\x00")
        if name == b"GNU" and ntype == NT_GNU_BUILD_ID:
            desc = data[name_end : name_end + descsz]
            return desc[:32].ljust(32, b"\x00")
        pos = desc_end
    return None


# =============================================================================
# ELF64 -> Switch NSO0 Packer
# =============================================================================
def pack_elf_to_nso(
    elf_bytes: bytes,
    compress: bool = True,
    force_compress: bool = False,
    module_name: str = "",
) -> bytes:
    elf = parse_elf64(elf_bytes)
    loads = sorted(
        [s for s in elf.segments if s.p_type == PT_LOAD and s.p_memsz > 0],
        key=lambda s: s.p_vaddr,
    )
    if len(loads) != 3:
        raise ValueError(
            f"Expected exactly 3 PT_LOAD segments (text, ro, data), found {len(loads)}: "
            + ", ".join(f"va=0x{s.p_vaddr:x} flags={s.p_flags}" for s in loads)
        )

    seg_text, seg_ro, seg_data = loads
    if seg_text.p_vaddr != 0:
        raise ValueError(f".text segment must start at VA 0x0, got 0x{seg_text.p_vaddr:x}")
    if not (seg_text.p_flags & PF_X):
        raise ValueError("Segment 0 must be executable (.text)")
    if (seg_ro.p_flags & PF_W) or (seg_ro.p_flags & PF_X):
        raise ValueError("Segment 1 must be read-only (.ro)")
    if not (seg_data.p_flags & PF_W):
        raise ValueError("Segment 2 must be writable (.data + .bss)")

    if seg_ro.p_vaddr & PAGE_MASK:
        raise ValueError(f".ro segment VA 0x{seg_ro.p_vaddr:x} is not page-aligned")
    if seg_data.p_vaddr & PAGE_MASK:
        raise ValueError(f".data segment VA 0x{seg_data.p_vaddr:x} is not page-aligned")

    text_raw = elf.raw[seg_text.p_offset : seg_text.p_offset + seg_text.p_filesz]
    ro_raw = elf.raw[seg_ro.p_offset : seg_ro.p_offset + seg_ro.p_filesz]
    data_raw = elf.raw[seg_data.p_offset : seg_data.p_offset + seg_data.p_filesz]

    # Validate MOD0 inside .text and align data_raw / bss_size to exact __bss_start..__bss_end
    if len(text_raw) < 8:
        raise ValueError(".text segment too small for Switch entry + MOD0 offset")
    mod0_off = struct.unpack_from("<I", text_raw, 4)[0]
    if mod0_off + MOD0_HEADER_SIZE > len(text_raw):
        raise ValueError(f"MOD0 offset 0x{mod0_off:x} out of .text bounds (0x{len(text_raw):x})")
    mod0_magic, dyn_rel, bss_start_rel, bss_end_rel, eh_s_rel, eh_e_rel, rt_rel = struct.unpack_from(
        MOD0_HEADER_FMT, text_raw, mod0_off
    )
    if mod0_magic != MOD0_MAGIC:
        raise ValueError(f"Invalid MOD0 magic at .text+0x{mod0_off:x}: 0x{mod0_magic:08x}")

    bss_start_va = mod0_off + bss_start_rel
    bss_end_va = mod0_off + bss_end_rel

    if bss_start_va < seg_data.p_vaddr + len(data_raw):
        raise ValueError(
            f"MOD0 __bss_start (0x{bss_start_va:x}) overlaps .data end (0x{seg_data.p_vaddr + len(data_raw):x})"
        )
    # Zero-pad data_raw up to exact __bss_start so ProcessLoader's data_va + data.decompressed_size == __bss_start
    pad_to_bss = bss_start_va - (seg_data.p_vaddr + len(data_raw))
    if pad_to_bss > 0:
        data_raw = data_raw + (b"\x00" * pad_to_bss)

    bss_size = max(bss_end_va - bss_start_va, seg_data.p_memsz - len(data_raw))
    bss_size = align_up(bss_size, 16)

    # Check page separation (matching ProcessLoader::LoadNsos)
    text_end_aligned = align_up(len(text_raw), PAGE_SIZE)
    ro_end_aligned = align_up(seg_ro.p_vaddr + len(ro_raw), PAGE_SIZE)
    if seg_ro.p_vaddr < text_end_aligned:
        raise ValueError(f".ro VA 0x{seg_ro.p_vaddr:x} overlaps .text end page 0x{text_end_aligned:x}")
    if seg_data.p_vaddr < ro_end_aligned:
        raise ValueError(f".data VA 0x{seg_data.p_vaddr:x} overlaps .ro end page 0x{ro_end_aligned:x}")

    # Extract .dynstr and .dynsym offsets relative to .ro segment (matching src/runtime/fs/nsp.cpp)
    dynstr_off = 0
    dynstr_sz = 0
    dynsym_off = 0
    dynsym_sz = 0

    if ".dynstr" in elf.sections:
        s = elf.sections[".dynstr"]
        if not (seg_ro.p_vaddr <= s.sh_addr and s.sh_addr + s.sh_size <= seg_ro.p_vaddr + len(ro_raw)):
            raise ValueError(".dynstr must reside within .ro segment")
        dynstr_off = s.sh_addr - seg_ro.p_vaddr
        dynstr_sz = s.sh_size

    if ".dynsym" in elf.sections:
        s = elf.sections[".dynsym"]
        if not (seg_ro.p_vaddr <= s.sh_addr and s.sh_addr + s.sh_size <= seg_ro.p_vaddr + len(ro_raw)):
            raise ValueError(".dynsym must reside within .ro segment")
        dynsym_off = s.sh_addr - seg_ro.p_vaddr
        dynsym_sz = s.sh_size

    # SHA-256 hashes of DECOMPRESSED segments
    text_hash = hashlib.sha256(text_raw).digest()
    ro_hash = hashlib.sha256(ro_raw).digest()
    data_hash = hashlib.sha256(data_raw).digest()

    build_id = extract_build_id(elf)
    if build_id is None:
        build_id = hashlib.sha256(text_raw + ro_raw + data_raw).digest()

    flags = NSO_FLAG_TEXT_HASH | NSO_FLAG_RO_HASH | NSO_FLAG_DATA_HASH

    def maybe_compress(raw: bytes, bit: int) -> Tuple[bytes, int]:
        nonlocal flags
        if not compress or len(raw) == 0:
            return raw, len(raw)
        comp = lz4_compress_block(raw)
        # Self-verify decompression before emitting
        if lz4_decompress_block(comp, len(raw)) != raw:
            raise RuntimeError("Internal LZ4 compression self-check failed")
        if force_compress or len(comp) < len(raw):
            flags |= bit
            return comp, len(comp)
        return raw, len(raw)

    text_file_data, text_comp_sz = maybe_compress(text_raw, NSO_FLAG_TEXT_COMPRESS)
    ro_file_data, ro_comp_sz = maybe_compress(ro_raw, NSO_FLAG_RO_COMPRESS)
    data_file_data, data_comp_sz = maybe_compress(data_raw, NSO_FLAG_DATA_COMPRESS)

    # Module name bytes placed immediately after 0x100 header (standard Switch NSO layout)
    mod_name_bytes = module_name.encode("utf-8") + b"\x00"
    mod_name_off = NSO_HEADER_SIZE
    mod_name_sz = len(mod_name_bytes)
    mod_name_padded = mod_name_bytes + b"\x00" * (align_up(mod_name_sz, 4) - mod_name_sz)

    text_file_off = NSO_HEADER_SIZE + len(mod_name_padded)
    ro_file_off = text_file_off + len(text_file_data)
    data_file_off = ro_file_off + len(ro_file_data)

    header = struct.pack(
        NSO_HEADER_FMT,
        NSO_MAGIC,
        0,  # version
        0,  # reserved0
        flags,
        text_file_off,
        seg_text.p_vaddr,
        len(text_raw),
        mod_name_off,
        ro_file_off,
        seg_ro.p_vaddr,
        len(ro_raw),
        mod_name_sz,
        data_file_off,
        seg_data.p_vaddr,
        len(data_raw),
        bss_size,
        build_id,
        text_comp_sz,
        ro_comp_sz,
        data_comp_sz,
        b"\x00" * 0x1C,  # reserved1
        0,  # api_info_offset
        0,  # api_info_size
        dynstr_off,
        dynstr_sz,
        dynsym_off,
        dynsym_sz,
        text_hash,
        ro_hash,
        data_hash,
    )
    assert len(header) == NSO_HEADER_SIZE

    return header + mod_name_padded + text_file_data + ro_file_data + data_file_data


# =============================================================================
# Cross-verification against src/common/nso_format.hpp & src/runtime/fs/pfs0.cpp
# =============================================================================
def cross_verify_repo_headers(repo_root: Path) -> List[str]:
    notes: List[str] = []
    nso_hpp = repo_root / "src" / "common" / "nso_format.hpp"
    pfs0_cpp = repo_root / "src" / "runtime" / "fs" / "pfs0.cpp"

    if nso_hpp.is_file():
        src = nso_hpp.read_text(encoding="utf-8")
        checks = [
            (r"sizeof\(NsoHeader\)\s*==\s*0x100", "NsoHeader size == 0x100"),
            (r"sizeof\(Mod0Header\)\s*==\s*0x1C", "Mod0Header size == 0x1C"),
            (r"kNsoMagic\s*=\s*0x304F534Eu", "kNsoMagic == 0x304F534E"),
            (r"kMod0Magic\s*=\s*0x30444F4Du", "kMod0Magic == 0x30444F4D"),
            (r"kPfs0Magic\s*=\s*0x30534650u", "kPfs0Magic == 0x30534650"),
            (r"kRAarch64Relative\s*=\s*1027", "R_AARCH64_RELATIVE == 1027"),
        ]
        for pat, desc in checks:
            if not re.search(pat, src):
                raise ValueError(f"Cross-check failed against {nso_hpp}: missing {desc}")
        notes.append(f"nso_format.hpp OK ({len(checks)} layout checks)")

    if pfs0_cpp.is_file():
        src = pfs0_cpp.read_text(encoding="utf-8")
        checks = [
            (r"sizeof\(Pfs0HeaderRaw\)\s*==\s*16", "Pfs0HeaderRaw == 16"),
            (r"sizeof\(Pfs0FileEntryRaw\)\s*==\s*24", "Pfs0FileEntryRaw == 24"),
        ]
        for pat, desc in checks:
            if not re.search(pat, src):
                raise ValueError(f"Cross-check failed against {pfs0_cpp}: missing {desc}")
        notes.append(f"pfs0.cpp OK ({len(checks)} container checks)")

    return notes


def verify_pfs0_roundtrip(nso_name: str, nso_bytes: bytes) -> None:
    """Wrap NSO in a minimal PFS0 container matching src/runtime/fs/pfs0.cpp and parse back."""
    strtab = nso_name.encode("utf-8") + b"\x00"
    strtab += b"\x00" * (align_up(len(strtab), 4) - len(strtab))
    pfs0_hdr = struct.pack("<IIII", PFS0_MAGIC, 1, len(strtab), 0)
    entry = struct.pack("<QQII", 0, len(nso_bytes), 0, 0)
    container = pfs0_hdr + entry + strtab + nso_bytes

    magic, fcount, st_sz, _res = struct.unpack_from("<IIII", container, 0)
    assert magic == PFS0_MAGIC and fcount == 1 and st_sz == len(strtab)
    e_off, e_sz, e_name_off, _e_res = struct.unpack_from("<QQII", container, PFS0_HEADER_SIZE)
    data_off = PFS0_HEADER_SIZE + fcount * PFS0_ENTRY_SIZE + st_sz
    name_end = container.find(b"\x00", PFS0_HEADER_SIZE + fcount * PFS0_ENTRY_SIZE + e_name_off)
    parsed_name = container[PFS0_HEADER_SIZE + fcount * PFS0_ENTRY_SIZE + e_name_off : name_end].decode("utf-8")
    extracted = container[data_off + e_off : data_off + e_off + e_sz]
    if parsed_name != nso_name or extracted != nso_bytes:
        raise ValueError("PFS0 roundtrip verification mismatch")


# =============================================================================
# Comprehensive NSO0 Verifier (--verify / verify)
# =============================================================================
def verify_nso(
    nso_path: Path,
    repo_root: Optional[Path] = None,
    expect_symbols: Sequence[str] = (),
    verbose: bool = True,
) -> Dict[str, object]:
    raw = nso_path.read_bytes()
    if len(raw) < NSO_HEADER_SIZE:
        raise ValueError(f"{nso_path}: file smaller than 0x100 NSO header ({len(raw)} bytes)")

    # Cross-check repository headers when available
    if repo_root is None:
        candidate = Path(__file__).resolve().parents[2]
        if (candidate / "src" / "common" / "nso_format.hpp").is_file():
            repo_root = candidate
    header_notes = cross_verify_repo_headers(repo_root) if repo_root else []

    fields = struct.unpack_from(NSO_HEADER_FMT, raw, 0)
    (
        magic,
        version,
        reserved0,
        flags,
        text_foff,
        text_moff,
        text_sz,
        mod_name_off,
        ro_foff,
        ro_moff,
        ro_sz,
        mod_name_sz,
        data_foff,
        data_moff,
        data_sz,
        bss_size,
        build_id,
        text_comp_sz,
        ro_comp_sz,
        data_comp_sz,
        _reserved1,
        _api_off,
        _api_sz,
        dynstr_off,
        dynstr_sz,
        dynsym_off,
        dynsym_sz,
        text_hash,
        ro_hash,
        data_hash,
    ) = fields

    if magic != NSO_MAGIC:
        raise ValueError(f"{nso_path}: invalid NSO magic 0x{magic:08x}")
    if version != 0 or reserved0 != 0:
        raise ValueError(f"{nso_path}: unexpected NSO version={version} reserved0={reserved0}")
    if text_moff != 0:
        raise ValueError(f"{nso_path}: text.memory_offset must be 0, got 0x{text_moff:x}")
    if (ro_moff & PAGE_MASK) != 0 or (data_moff & PAGE_MASK) != 0:
        raise ValueError(f"{nso_path}: ro/data memory offsets must be 0x1000-aligned")
    if ro_moff < align_up(text_moff + text_sz, PAGE_SIZE):
        raise ValueError(f"{nso_path}: ro segment overlaps text page range")
    if data_moff < align_up(ro_moff + ro_sz, PAGE_SIZE):
        raise ValueError(f"{nso_path}: data segment overlaps ro page range")

    def extract(name: str, foff: int, dsz: int, csz: int, comp_bit: int, hash_bit: int, expected_hash: bytes) -> bytes:
        is_comp = (flags & comp_bit) != 0
        if dsz == 0:
            return b""
        if is_comp:
            if foff + csz > len(raw):
                raise ValueError(f"{nso_path}: compressed {name} segment exceeds file size")
            seg = lz4_decompress_block(raw[foff : foff + csz], dsz)
        else:
            if foff + dsz > len(raw):
                raise ValueError(f"{nso_path}: uncompressed {name} segment exceeds file size")
            seg = raw[foff : foff + dsz]
        if (flags & hash_bit) != 0:
            actual_hash = hashlib.sha256(seg).digest()
            if actual_hash != expected_hash:
                raise ValueError(
                    f"{nso_path}: SHA-256 mismatch for {name}: got {actual_hash.hex()}, expected {expected_hash.hex()}"
                )
        return seg

    text = extract("text", text_foff, text_sz, text_comp_sz, NSO_FLAG_TEXT_COMPRESS, NSO_FLAG_TEXT_HASH, text_hash)
    ro = extract("ro", ro_foff, ro_sz, ro_comp_sz, NSO_FLAG_RO_COMPRESS, NSO_FLAG_RO_HASH, ro_hash)
    data = extract("data", data_foff, data_sz, data_comp_sz, NSO_FLAG_DATA_COMPRESS, NSO_FLAG_DATA_HASH, data_hash)

    # Reconstruct full virtual image for MOD0 / .dynamic / .rela.dyn validation
    total_img_sz = align_up(data_moff + data_sz + bss_size, PAGE_SIZE)
    image = bytearray(total_img_sz)
    image[text_moff : text_moff + text_sz] = text
    image[ro_moff : ro_moff + ro_sz] = ro
    image[data_moff : data_moff + data_sz] = data

    # Validate entry instruction at .text+0 is AArch64 B <imm26>
    if len(text) < 8:
        raise ValueError(f"{nso_path}: .text too small")
    entry_insn, mod0_off = struct.unpack_from("<II", text, 0)
    if (entry_insn & 0xFC000000) != 0x14000000:
        raise ValueError(f"{nso_path}: .text+0 is not an AArch64 B instruction (0x{entry_insn:08x})")

    # Validate MOD0 header
    if mod0_off + MOD0_HEADER_SIZE > len(text):
        raise ValueError(f"{nso_path}: MOD0 offset 0x{mod0_off:x} out of .text range")
    mod0_magic, dyn_rel, bss_s_rel, bss_e_rel, eh_s_rel, eh_e_rel, rt_rel = struct.unpack_from(
        MOD0_HEADER_FMT, text, mod0_off
    )
    if mod0_magic != MOD0_MAGIC:
        raise ValueError(f"{nso_path}: invalid MOD0 magic 0x{mod0_magic:08x}")

    dynamic_va = mod0_off + dyn_rel
    bss_start_va = mod0_off + bss_s_rel
    bss_end_va = mod0_off + bss_e_rel
    eh_start_va = mod0_off + eh_s_rel
    eh_end_va = mod0_off + eh_e_rel
    rt_va = mod0_off + rt_rel

    if not (data_moff <= dynamic_va < data_moff + data_sz):
        raise ValueError(f"{nso_path}: MOD0 .dynamic VA 0x{dynamic_va:x} not inside .data segment")
    if bss_start_va != data_moff + data_sz:
        raise ValueError(
            f"{nso_path}: MOD0 bss_start 0x{bss_start_va:x} != data_end 0x{data_moff + data_sz:x}"
        )
    if bss_end_va > data_moff + data_sz + bss_size or bss_end_va < bss_start_va:
        raise ValueError(f"{nso_path}: MOD0 bss_end 0x{bss_end_va:x} inconsistent with bss_size 0x{bss_size:x}")
    if not (ro_moff <= eh_start_va <= eh_end_va <= ro_moff + ro_sz):
        raise ValueError(f"{nso_path}: MOD0 .eh_frame_hdr [0x{eh_start_va:x}, 0x{eh_end_va:x}) not inside .ro")
    if eh_end_va > eh_start_va and image[eh_start_va] != 1:
        raise ValueError(f"{nso_path}: invalid .eh_frame_hdr version byte {image[eh_start_va]} (expected 1)")
    if not (bss_start_va <= rt_va < bss_end_va):
        raise ValueError(f"{nso_path}: MOD0 runtime_module VA 0x{rt_va:x} not inside .bss")

    # Parse .dynamic table
    dyn: Dict[int, int] = {}
    pos = dynamic_va
    while pos + 16 <= data_moff + data_sz:
        d_tag, d_val = struct.unpack_from(ELF64_DYN_FMT, image, pos)
        pos += 16
        if d_tag == DT_NULL:
            break
        dyn[d_tag] = d_val

    for req_tag, tag_name in [(DT_STRTAB, "DT_STRTAB"), (DT_STRSZ, "DT_STRSZ"), (DT_SYMTAB, "DT_SYMTAB"), (DT_SYMENT, "DT_SYMENT")]:
        if req_tag not in dyn:
            raise ValueError(f"{nso_path}: .dynamic missing {tag_name}")
    if dyn[DT_SYMENT] != 24:
        raise ValueError(f"{nso_path}: DT_SYMENT={dyn[DT_SYMENT]}, expected 24")

    # Cross-check NsoHeader dynstr/dynsym offsets against .dynamic
    if ro_moff + dynstr_off != dyn[DT_STRTAB]:
        raise ValueError(
            f"{nso_path}: NsoHeader dynstr (0x{ro_moff + dynstr_off:x}) != DT_STRTAB (0x{dyn[DT_STRTAB]:x})"
        )
    if dynstr_sz != dyn[DT_STRSZ]:
        raise ValueError(f"{nso_path}: NsoHeader dynstr_size ({dynstr_sz}) != DT_STRSZ ({dyn[DT_STRSZ]})")
    if ro_moff + dynsym_off != dyn[DT_SYMTAB]:
        raise ValueError(
            f"{nso_path}: NsoHeader dynsym (0x{ro_moff + dynsym_off:x}) != DT_SYMTAB (0x{dyn[DT_SYMTAB]:x})"
        )

    # Validate .rela.dyn entries (all targets must be in writable .data)
    rela_count = 0
    if DT_RELA in dyn and DT_RELASZ in dyn:
        rela_va = dyn[DT_RELA]
        rela_sz = dyn[DT_RELASZ]
        if not (ro_moff <= rela_va and rela_va + rela_sz <= ro_moff + ro_sz):
            raise ValueError(f"{nso_path}: .rela.dyn not inside .ro")
        if rela_sz % 24 != 0:
            raise ValueError(f"{nso_path}: DT_RELASZ ({rela_sz}) not a multiple of 24")
        rela_count = rela_sz // 24
        for i in range(rela_count):
            r_off, r_info, _r_add = struct.unpack_from(ELF64_RELA_FMT, image, rela_va + i * 24)
            r_type = r_info & 0xFFFFFFFF
            if not (data_moff <= r_off < data_moff + data_sz):
                raise ValueError(
                    f"{nso_path}: relocation #{i} (type={r_type}) targets 0x{r_off:x} outside writable .data"
                )

    # Parse .dynsym symbols exactly as src/runtime/fs/nsp.cpp does
    if dynsym_off + dynsym_sz > len(ro) or dynstr_off + dynstr_sz > len(ro):
        raise ValueError(f"{nso_path}: dynsym/dynstr exceeds .ro segment bounds")
    strtab = ro[dynstr_off : dynstr_off + dynstr_sz]
    sym_count = dynsym_sz // 24
    symbols: Dict[str, Tuple[int, int, int, int]] = {}
    for i in range(sym_count):
        st_name, st_info, _st_other, st_shndx, st_value, st_size = struct.unpack_from(
            ELF64_SYM_FMT, ro, dynsym_off + i * 24
        )
        if st_name >= len(strtab):
            raise ValueError(f"{nso_path}: dynsym[{i}] st_name={st_name} >= dynstr_size={len(strtab)}")
        end = strtab.find(b"\x00", st_name)
        sname = strtab[st_name:end].decode("utf-8", errors="replace") if end >= 0 else ""
        if sname:
            symbols[sname] = (st_value, st_size, st_info, st_shndx)

    for exp in expect_symbols:
        if exp not in symbols:
            raise ValueError(f"{nso_path}: expected symbol '{exp}' not found in .dynsym")

    # Verify PFS0 container compatibility (src/runtime/fs/pfs0.cpp)
    verify_pfs0_roundtrip("main", raw)

    summary = {
        "path": str(nso_path),
        "file_size": len(raw),
        "flags": flags,
        "compressed": {
            "text": bool(flags & NSO_FLAG_TEXT_COMPRESS),
            "ro": bool(flags & NSO_FLAG_RO_COMPRESS),
            "data": bool(flags & NSO_FLAG_DATA_COMPRESS),
        },
        "text_size": text_sz,
        "ro_size": ro_sz,
        "data_size": data_sz,
        "bss_size": bss_size,
        "mod0_off": mod0_off,
        "rela_count": rela_count,
        "symbol_count": len(symbols),
        "symbols": symbols,
        "build_id": build_id.hex()[:32],
        "header_notes": header_notes,
    }

    if verbose:
        comp_str = "".join(
            c if (flags & b) else "-"
            for c, b in [("T", NSO_FLAG_TEXT_COMPRESS), ("R", NSO_FLAG_RO_COMPRESS), ("D", NSO_FLAG_DATA_COMPRESS)]
        )
        print(
            f"[VERIFY OK] {nso_path.name}: {len(raw)}B (flags=0x{flags:02x} lz4={comp_str}) "
            f"text=0x{text_sz:x} ro=0x{ro_sz:x} data=0x{data_sz:x} bss=0x{bss_size:x} "
            f"mod0=+0x{mod0_off:x} rela={rela_count} syms={len(symbols)} build_id={build_id.hex()[:16]}"
        )
        if header_notes:
            print("            cross-check: " + ", ".join(header_notes))

    return summary


# =============================================================================
# Toolchain Discovery & Build Driver (clang + lld)
# =============================================================================
def find_clang(explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    env = os.environ.get("CLANG")
    if env:
        return env
    found = shutil.which("clang")
    if not found:
        raise FileNotFoundError("clang not found in PATH")
    return found


def find_lld(explicit: Optional[str] = None) -> List[str]:
    if explicit:
        p = Path(explicit)
        return [str(p), "-flavor", "gnu"] if p.name == "lld" else [str(p)]
    env = os.environ.get("LLD")
    if env:
        p = Path(env)
        return [str(p), "-flavor", "gnu"] if p.name == "lld" else [str(p)]
    for name in ("ld.lld", "ld.lld-21", "ld.lld-20"):
        found = shutil.which(name)
        if found:
            return [found]
    for path in (
        "/opt/emsdk/upstream/bin/ld.lld",
        "/opt/emsdk/upstream/bin/lld",
        "/usr/bin/lld",
    ):
        if os.path.isfile(path) and os.access(path, os.X_OK):
            if os.path.basename(path) == "lld":
                return [path, "-flavor", "gnu"]
            return [path]
    raise FileNotFoundError("ld.lld / lld not found (checked PATH and /opt/emsdk/upstream/bin/lld)")


def build_nso(
    sources: Sequence[Path],
    output: Path,
    include_dirs: Sequence[Path],
    defines: Sequence[str],
    opt_level: str,
    compress: bool,
    force_compress: bool,
    module_name: str,
    linker_script: Path,
    keep_elf: Optional[Path] = None,
    clang_bin: Optional[str] = None,
    lld_bin: Optional[str] = None,
    extra_cflags: Sequence[str] = (),
) -> None:
    clang = find_clang(clang_bin)
    lld_cmd = find_lld(lld_bin)

    with tempfile.TemporaryDirectory(prefix="elf2nso_") as tmpdir:
        tmp = Path(tmpdir)
        objs: List[Path] = []
        for idx, src in enumerate(sources):
            if src.suffix == ".o":
                objs.append(src)
                continue
            obj = tmp / f"{idx:02d}_{src.stem}.o"
            cmd = [
                clang,
                "--target=aarch64-none-elf",
                "-march=armv8-a+simd",
                "-fPIC",
                "-ffreestanding",
                "-fno-builtin",
                "-fno-stack-protector",
                "-funwind-tables",
                "-Wall",
                "-Wextra",
                f"-O{opt_level}",
            ]
            if src.suffix == ".c":
                cmd.append("-std=gnu11")
            for inc in include_dirs:
                cmd.extend(["-I", str(inc)])
            for d in defines:
                cmd.extend(["-D", d])
            cmd.extend(extra_cflags)
            cmd.extend(["-c", str(src), "-o", str(obj)])
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                sys.stderr.write(f"Compile failed for {src}:\n{' '.join(cmd)}\n{res.stderr}\n")
                raise SystemExit(res.returncode)
            objs.append(obj)

        elf_path = keep_elf if keep_elf else (tmp / f"{output.stem}.elf")
        elf_path.parent.mkdir(parents=True, exist_ok=True)
        link_cmd = (
            lld_cmd
            + [
                "-shared",
                "-Bsymbolic",
                "--eh-frame-hdr",
                "--hash-style=sysv",
                "--build-id=sha1",
                "-z",
                "max-page-size=0x1000",
                "-z",
                "common-page-size=0x1000",
                "-z",
                "now",
                "-T",
                str(linker_script),
                "-o",
                str(elf_path),
            ]
            + [str(o) for o in objs]
        )
        res = subprocess.run(link_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            sys.stderr.write(f"Link failed:\n{' '.join(link_cmd)}\n{res.stderr}\n")
            raise SystemExit(res.returncode)

        nso_bytes = pack_elf_to_nso(
            elf_path.read_bytes(),
            compress=compress,
            force_compress=force_compress,
            module_name=module_name or output.stem,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(nso_bytes)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)

    # Convenience shortcut: support `elf2nso.py --verify file.nso [...]`
    if args_list and args_list[0] == "--verify":
        args_list = ["verify"] + args_list[1:]

    default_ld = Path(__file__).resolve().parent / "switch_nso.ld"

    parser = argparse.ArgumentParser(
        prog="elf2nso.py",
        description="Compile/link AArch64 Switch guest programs and pack/verify NSO0 binaries.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # build subcommand
    p_build = sub.add_parser("build", help="Compile .c/.S sources, link ELF64, and pack NSO0")
    p_build.add_argument("sources", nargs="+", type=Path, help="Input .c/.S/.o files")
    p_build.add_argument("-o", "--output", required=True, type=Path, help="Output .nso path")
    p_build.add_argument("-I", "--include", action="append", default=[], type=Path, help="Include dir")
    p_build.add_argument("-D", "--define", action="append", default=[], help="Preprocessor define")
    p_build.add_argument("-O", "--opt", default="2", help="Optimization level (default: 2)")
    p_build.add_argument("--compress", dest="compress", action="store_true", default=True, help="Enable LZ4 compression (default)")
    p_build.add_argument("--no-compress", dest="compress", action="store_false", help="Disable LZ4 compression")
    p_build.add_argument("--force-compress", action="store_true", default=False, help="Always emit LZ4 even if larger")
    p_build.add_argument("--module-name", default="", help="Embedded NSO module name")
    p_build.add_argument("--linker-script", type=Path, default=default_ld, help="Linker script path")
    p_build.add_argument("--keep-elf", type=Path, default=None, help="Also save intermediate ELF64")
    p_build.add_argument("--clang", default=None, help="Path to clang")
    p_build.add_argument("--lld", default=None, help="Path to ld.lld or lld")
    p_build.add_argument("--verify", action="store_true", help="Immediately verify the generated NSO0")

    # pack subcommand
    p_pack = sub.add_parser("pack", help="Pack an existing AArch64 ELF64 into NSO0")
    p_pack.add_argument("elf", type=Path, help="Input ELF64 file")
    p_pack.add_argument("-o", "--output", required=True, type=Path, help="Output .nso path")
    p_pack.add_argument("--compress", dest="compress", action="store_true", default=True)
    p_pack.add_argument("--no-compress", dest="compress", action="store_false")
    p_pack.add_argument("--force-compress", action="store_true", default=False)
    p_pack.add_argument("--module-name", default="")
    p_pack.add_argument("--verify", action="store_true")

    # verify subcommand
    p_ver = sub.add_parser("verify", help="Verify one or more NSO0 binaries")
    p_ver.add_argument("nsos", nargs="+", type=Path, help="Input .nso files")
    p_ver.add_argument("--repo-root", type=Path, default=None, help="WasmNX repo root for header cross-check")
    p_ver.add_argument("--expect-symbol", action="append", default=[], help="Require symbol name in .dynsym")

    ns = parser.parse_args(args_list)

    if ns.cmd == "build":
        build_nso(
            sources=ns.sources,
            output=ns.output,
            include_dirs=ns.include,
            defines=ns.define,
            opt_level=ns.opt,
            compress=ns.compress,
            force_compress=ns.force_compress,
            module_name=ns.module_name,
            linker_script=ns.linker_script,
            keep_elf=ns.keep_elf,
            clang_bin=ns.clang,
            lld_bin=ns.lld,
        )
        if ns.verify:
            verify_nso(ns.output)
        return 0

    if ns.cmd == "pack":
        nso_bytes = pack_elf_to_nso(
            ns.elf.read_bytes(),
            compress=ns.compress,
            force_compress=ns.force_compress,
            module_name=ns.module_name or ns.output.stem,
        )
        ns.output.parent.mkdir(parents=True, exist_ok=True)
        ns.output.write_bytes(nso_bytes)
        if ns.verify:
            verify_nso(ns.output)
        return 0

    if ns.cmd == "verify":
        for nso in ns.nsos:
            verify_nso(nso, repo_root=ns.repo_root, expect_symbols=ns.expect_symbol)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
