"""
Pack LucidCascade mod files into a Godot 4 PCK file.

Godot 4 PCK format (version 2):
  - Magic: "GDPC" (4 bytes)
  - Pack version: uint32 (= 2)
  - Engine version: major(uint32), minor(uint32), patch(uint32)
  - Pack flags: uint32
  - File base offset: uint64 (where file data starts in the PCK)
  - Reserved: 16 x uint32 (64 bytes, all zero)
  - File count: uint32
  - File entries: [path_len(uint32), path(bytes, null-terminated), offset(uint64), size(uint64), md5(16 bytes)] x count
  - File data: raw bytes starting at file_base offset

This script packs mod_runtime.gd into the PCK at the path expected by
BubbleLoader: res://mods/LucidCascade/mod_runtime.gd
"""

import hashlib
import struct
import sys
from pathlib import Path


def md5_of(data: bytes) -> bytes:
    """Return the raw 16-byte MD5 digest of data."""
    return hashlib.md5(data).digest()


def pack_pck(files: dict[str, bytes], output: Path) -> None:
    """
    Create a Godot 4 PCK file (format version 2).

    Args:
        files: mapping of res:// paths to file content bytes
        output: path to write the .pck file
    """
    MAGIC = b"GDPC"
    FORMAT_VERSION = 2
    ENGINE_MAJOR = 4
    ENGINE_MINOR = 0
    ENGINE_PATCH = 0
    FLAGS = 0

    # Header size: magic(4) + version(4) + major(4) + minor(4) + patch(4) +
    #              flags(4) + file_base(8) + reserved(64) = 96 bytes
    HEADER_SIZE = 96

    # File table: count(4) + entries
    file_count = len(files)
    table_size = 4  # file count field

    # Each entry: path_len(4) + path_bytes(padded) + offset(8) + size(8) + md5(16) + per_file_flags(4)
    entry_infos: list[tuple[bytes, bytes]] = []
    for res_path, content in files.items():
        # Strip res:// prefix — Godot auto-prepends it when loading PCK.
        # graphictweaks (working reference) stores bare paths like
        # "mods/graphictweaks/mod.cfg", not "res://mods/graphictweaks/mod.cfg".
        store_path = res_path.removeprefix("res://")
        path_bytes = store_path.encode("utf-8") + b"\x00"  # null-terminated
        # Pad path to 4-byte alignment
        pad = (4 - (len(path_bytes) % 4)) % 4
        path_bytes_padded = path_bytes + b"\x00" * pad
        table_size += 4 + len(path_bytes_padded) + 8 + 8 + 16 + 4
        entry_infos.append((path_bytes_padded, content))

    # file_base: where file data starts (after header + file table)
    # Align to 64-byte boundary for good measure
    raw_file_base = HEADER_SIZE + table_size
    file_base = ((raw_file_base + 63) // 64) * 64

    # Build file entries with offsets relative to file_base
    entries_data = bytearray()
    file_data = bytearray()
    current_offset = 0

    for path_bytes_padded, content in entry_infos:
        md5 = md5_of(content)
        entries_data += struct.pack("<I", len(path_bytes_padded))
        entries_data += path_bytes_padded
        entries_data += struct.pack("<Q", current_offset)  # offset relative to file_base
        entries_data += struct.pack("<Q", len(content))
        entries_data += md5
        entries_data += struct.pack("<I", 0)  # per-file flags (0 = no encryption)
        file_data += content
        current_offset += len(content)

    with open(output, "wb") as f:
        # Write header
        f.write(MAGIC)
        f.write(struct.pack("<I", FORMAT_VERSION))
        f.write(struct.pack("<I", ENGINE_MAJOR))
        f.write(struct.pack("<I", ENGINE_MINOR))
        f.write(struct.pack("<I", ENGINE_PATCH))
        f.write(struct.pack("<I", FLAGS))
        f.write(struct.pack("<Q", file_base))
        f.write(b"\x00" * 64)  # reserved

        # Write file count + entries
        f.write(struct.pack("<I", file_count))
        f.write(bytes(entries_data))

        # Pad to file_base
        current_pos = HEADER_SIZE + 4 + len(entries_data)
        if current_pos < file_base:
            f.write(b"\x00" * (file_base - current_pos))

        # Write file data
        f.write(bytes(file_data))

    total = len(file_data)
    print(f"Packed {file_count} file(s) ({total} bytes) -> {output}")
    print(f"  file_base = {file_base} (0x{file_base:X})")


def main() -> None:
    script_dir = Path(__file__).parent
    mod_dir = script_dir.parent

    # Files to pack into the PCK
    files: dict[str, bytes] = {}

    # mod.cfg -> res://mods/LucidCascade/mod.cfg  (QualiaMods discovery)
    cfg_path = script_dir / "mod.cfg"
    if not cfg_path.exists():
        print(f"ERROR: {cfg_path} not found", file=sys.stderr)
        sys.exit(1)
    files["res://mods/LucidCascade/mod.cfg"] = cfg_path.read_bytes()

    # mod_main.gd -> res://mods/LucidCascade/mod_main.gd  (QualiaMods entry point)
    main_path = script_dir / "mod_main.gd"
    if not main_path.exists():
        print(f"ERROR: {main_path} not found", file=sys.stderr)
        sys.exit(1)
    files["res://mods/LucidCascade/mod_main.gd"] = main_path.read_bytes()

    # mod_main.gd.remap -> res://mods/LucidCascade/mod_main.gd.remap  (resource redirect)
    remap_content = b'[remap]\n\npath="res://mods/LucidCascade/mod_main.gd"\ntype="GDScript"\n'
    files["res://mods/LucidCascade/mod_main.gd.remap"] = remap_content

    # mod_runtime.gd -> res://mods/LucidCascade/mod_runtime.gd  (BubbleLoader entry point)
    runtime_path = script_dir / "mod_runtime.gd"
    if not runtime_path.exists():
        print(f"ERROR: {runtime_path} not found", file=sys.stderr)
        sys.exit(1)
    files["res://mods/LucidCascade/mod_runtime.gd"] = runtime_path.read_bytes()

    # SPIR-V shaders -> res://shaders/compiled/*.spv  (GPU compute shaders)
    shaders_dir = mod_dir / "shaders" / "compiled"
    if shaders_dir.exists():
        for spv_file in sorted(shaders_dir.glob("*.spv")):
            pck_path = f"res://shaders/compiled/{spv_file.name}"
            files[pck_path] = spv_file.read_bytes()
            print(f"  + shader: {pck_path} ({len(files[pck_path])} bytes)")
    else:
        print("WARNING: shaders/compiled/ not found — no SPIR-V shaders packed", file=sys.stderr)

    output = mod_dir / "export" / "LucidCascade" / "LucidCascade.pck"
    output.parent.mkdir(parents=True, exist_ok=True)
    pack_pck(files, output)


if __name__ == "__main__":
    main()
