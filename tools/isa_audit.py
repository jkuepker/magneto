#!/usr/bin/env python3
"""magneto ISA audit: PRIV=0, VSP=0, SSP=0 across 100% of compiled gfx1201 kernels.

Usage:
    tools/isa_audit.py <build_dir> [--rocm-path /opt/rocm] [--offload-arch gfx1201] [-v] [--json OUT]
    tools/isa_audit.py --parse-notes notes.txt      # audit an existing `llvm-readobj --notes` dump

For every `.o` under <build_dir> (CMake names HIP objects `*.hip.o`) that carries AMDGPU device code:
  1. raw AMDGPU ELF code object                     -> audited directly
  2. clang offload bundle (`-fgpu-rdc` objects)     -> `clang-offload-bundler --type=o --unbundle`
  3. host object with an embedded `.hip_fatbin`      -> `llvm-objcopy --dump-section` + unbundle
     (targets tried: `hipv4-amdgcn-amd-amdhsa--<arch>`, then `hipv4-amdgcn-amd-amdhsa-<arch>`)
then `llvm-readobj --notes` dumps the AMDHSA metadata (`amdhsa.kernels`) and each kernel is checked:
  PRIV  `.private_segment_fixed_size` == 0 and no dynamic call stack (`.uses_dynamic_stack` /
        `is_dynamic_callstack`), since a dynamic stack implies scratch use
  VSP   `.vgpr_spill_count` == 0
  SSP   `.sgpr_spill_count` == 0

Prints `<passed>/<total> kernels PRIV=0, VSP=0, SSP=0` plus every offending kernel, and exits non-zero
if any kernel fails or if zero kernels were found (an empty audit is never a pass).

Offline tooling only (Python 3.12+, standard library only); never on the serving path.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

EM_AMDGPU = 224
BUNDLE_MAGICS = (b"__CLANG_OFFLOAD_BUNDLE__", b"CCOB")  # plain / compressed offload bundle
FATBIN_SECTION = ".hip_fatbin"
SKIP_DIR_NAMES = {"CompilerIdC", "CompilerIdCXX", "CompilerIdHIP", "CMakeScratch"}

# Metadata keys (normalized: leading '.' stripped, lower-case, '-' -> '_').
KEY_NAME = ("name",)
KEY_SYMBOL = ("symbol",)
KEY_PRIV = ("private_segment_fixed_size", "privatesegmentfixedsize")
KEY_VSP = ("vgpr_spill_count", "numspilledvgprs")
KEY_SSP = ("sgpr_spill_count", "numspilledsgprs")
KEY_DYN = ("uses_dynamic_stack", "is_dynamic_callstack", "isdynamiccallstack")


@dataclasses.dataclass
class KernelRecord:
    obj: str
    name: str
    priv: int = 0
    vsp: int = 0
    ssp: int = 0
    dynamic_stack: bool = False

    @property
    def ok(self) -> bool:
        return self.priv == 0 and self.vsp == 0 and self.ssp == 0 and not self.dynamic_stack


@dataclasses.dataclass
class Tools:
    bundler: str | None
    readobj: str | None
    objcopy: str | None


# ---------------------------------------------------------------------------------------------
# Metadata parsing (YAML subset emitted by `llvm-readobj --notes`; no PyYAML dependency)
# ---------------------------------------------------------------------------------------------
def _norm_key(key: str) -> str:
    return key.strip().lstrip(".").lower().replace("-", "_")


def _parse_scalar(value: str) -> str:
    v = value.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
        v = v[1:-1]
    return v


def _to_int(value: str | None) -> int:
    if value is None:
        return 0
    v = value.strip()
    try:
        return int(v, 0)
    except ValueError:
        try:
            return int(float(v))
        except ValueError:
            return 0


def _to_bool(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in ("true", "1", "yes")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _first(d: dict[str, str], keys: tuple[str, ...]) -> str | None:
    for k in keys:
        if k in d:
            return d[k]
    return None


def parse_amdhsa_kernels(notes_text: str) -> list[dict[str, str]]:
    """Extracts the top-level key/value pairs of every `amdhsa.kernels` list item.

    Handles any number of metadata blocks (one per note) and arbitrary base indentation.
    Nested structures (`.args`, ...) are skipped; only scalar keys at the kernel's own level are kept.
    """
    lines = notes_text.splitlines()
    kernels: list[dict[str, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if _norm_key(stripped.split(":", 1)[0]) != "amdhsa.kernels" or ":" not in stripped:
            i += 1
            continue
        section_indent = _indent(line)
        i += 1
        item_indent: int | None = None
        key_indent: int | None = None
        current: dict[str, str] | None = None
        while i < n:
            line = lines[i]
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                i += 1
                continue
            ind = _indent(line)
            # Leaving the section: a sibling/parent key at or above the section's indentation
            # (a list item may legally sit at the same indent as its parent key in YAML).
            if ind < section_indent or (ind == section_indent and not stripped.startswith("- ")):
                break
            if stripped.startswith("- ") and (item_indent is None or ind == item_indent):
                item_indent = ind
                current = {}
                kernels.append(current)
                body = stripped[2:]
                key_indent = ind + 2 + (len(body) - len(body.lstrip(" ")))
                stripped = body.strip()
                ind = key_indent
            if current is None or key_indent is None:
                i += 1
                continue
            if ind == key_indent and ":" in stripped and not stripped.startswith("- "):
                key, _, value = stripped.partition(":")
                value = value.strip()
                if value:  # scalar (nested mappings/lists have an empty value)
                    current[_norm_key(key)] = _parse_scalar(value)
            i += 1
    return kernels


def kernels_from_notes(notes_text: str, obj_label: str) -> list[KernelRecord]:
    records: list[KernelRecord] = []
    for kd in parse_amdhsa_kernels(notes_text):
        name = _first(kd, KEY_NAME) or _first(kd, KEY_SYMBOL) or "<unnamed>"
        records.append(
            KernelRecord(
                obj=obj_label,
                name=name,
                priv=_to_int(_first(kd, KEY_PRIV)),
                vsp=_to_int(_first(kd, KEY_VSP)),
                ssp=_to_int(_first(kd, KEY_SSP)),
                dynamic_stack=_to_bool(_first(kd, KEY_DYN)),
            )
        )
    return records


# ---------------------------------------------------------------------------------------------
# Device code extraction
# ---------------------------------------------------------------------------------------------
def _find_tool(rocm_path: Path, names: tuple[str, ...]) -> str | None:
    for name in names:
        cand = rocm_path / "llvm" / "bin" / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def _is_amdgpu_elf(data: bytes) -> bool:
    if len(data) < 20 or data[:4] != b"\x7fELF":
        return False
    little = data[5] == 1
    e_machine = int.from_bytes(data[18:20], "little" if little else "big")
    return e_machine == EM_AMDGPU


def _run(cmd: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)


def _target_triples(arch: str) -> tuple[str, ...]:
    return (f"hipv4-amdgcn-amd-amdhsa--{arch}", f"hipv4-amdgcn-amd-amdhsa-{arch}")


def _unbundle(tools: Tools, src: Path, out: Path, arch: str) -> bool:
    if not tools.bundler:
        return False
    for triple in _target_triples(arch):
        if out.exists():
            out.unlink()
        proc = _run([tools.bundler, "--type=o", f"--targets={triple}", f"--input={src}",
                     f"--output={out}", "--unbundle"])
        if proc.returncode == 0 and out.is_file() and _is_amdgpu_elf(out.read_bytes()[:64]):
            return True
    return False


class ExtractError(Exception):
    """Object carries device-code markers but no gfx `arch` code object could be extracted."""


def extract_code_object(obj: Path, tools: Tools, arch: str, tmpdir: Path) -> Path | None:
    """Returns a path to the gfx `arch` AMDGPU code object for `obj`.

    Returns None ONLY for plain host objects (no device-code markers at all). An object that does carry
    offload-bundle / `.hip_fatbin` markers but cannot be unbundled raises ExtractError, so a toolchain
    or triple mismatch can never silently shrink the audited kernel set.
    """
    try:
        data = obj.read_bytes()
    except OSError as exc:
        raise ExtractError(f"cannot read object: {exc}") from exc
    if _is_amdgpu_elf(data):
        return obj
    has_bundle = any(m in data for m in BUNDLE_MAGICS)
    has_fatbin = FATBIN_SECTION.encode() in data
    if not (has_bundle or has_fatbin):
        return None  # plain host object (GCC .cpp.o etc.)

    out = tmpdir / "device.co"
    # (a) the object itself is an offload bundle (-fgpu-rdc)
    if has_bundle and _unbundle(tools, obj, out, arch):
        return out
    # (b) host object with an embedded .hip_fatbin section (default non-rdc HIP compile)
    if has_fatbin and tools.objcopy:
        fatbin = tmpdir / "section.hipfb"
        scratch = tmpdir / "scratch.o"
        proc = _run([tools.objcopy, f"--dump-section={FATBIN_SECTION}={fatbin}", str(obj), str(scratch)])
        if proc.returncode == 0 and fatbin.is_file() and fatbin.stat().st_size > 0:
            if _is_amdgpu_elf(fatbin.read_bytes()[:64]):
                return fatbin
            if _unbundle(tools, fatbin, out, arch):
                return out
    missing = [n for n, t in (("clang-offload-bundler", tools.bundler), ("llvm-objcopy", tools.objcopy)) if not t]
    hint = f" (missing tools: {', '.join(missing)})" if missing else ""
    raise ExtractError(f"device-code markers present but no {arch} code object could be extracted{hint}")


@dataclasses.dataclass
class ObjectResult:
    records: list[KernelRecord]
    warning: str | None = None
    error: str | None = None


def audit_object(obj: Path, build_dir: Path, tools: Tools, arch: str) -> ObjectResult:
    label = str(obj.relative_to(build_dir)) if obj.is_relative_to(build_dir) else str(obj)
    with tempfile.TemporaryDirectory(prefix="magneto_isa_") as td:
        try:
            co = extract_code_object(obj, tools, arch, Path(td))
        except ExtractError as exc:
            return ObjectResult([], error=f"{label}: {exc}")
        if co is None:
            return ObjectResult([])
        if not tools.readobj:
            return ObjectResult([], error=f"{label}: device code found but llvm-readobj is unavailable")
        proc = _run([tools.readobj, "--notes", str(co)])
        if proc.returncode != 0:
            err = proc.stderr.decode(errors="replace").strip()
            return ObjectResult([], error=f"{label}: llvm-readobj --notes failed: {err}")
        notes = proc.stdout.decode(errors="replace")
    records = kernels_from_notes(notes, label)
    if not records:
        # Legit for TUs that only define __device__ helpers (no __global__ kernels).
        return ObjectResult([], warning=f"{label}: device code object has no amdhsa.kernels metadata")
    return ObjectResult(records)


def find_objects(build_dir: Path) -> list[Path]:
    objs: list[Path] = []
    for root, dirs, files in os.walk(build_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIR_NAMES and not d.startswith(".")]
        for f in files:
            if f.endswith(".o"):
                objs.append(Path(root) / f)
    # Audit HIP objects first (deterministic output order).
    objs.sort(key=lambda p: (not p.name.endswith(".hip.o"), str(p)))
    return objs


# ---------------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------------
def dedupe(records: list[KernelRecord]) -> list[KernelRecord]:
    seen: dict[tuple[str, str], KernelRecord] = {}
    for r in records:
        key = (r.obj, r.name)
        prev = seen.get(key)
        if prev is None:
            seen[key] = r
        else:  # keep the worst observation
            prev.priv = max(prev.priv, r.priv)
            prev.vsp = max(prev.vsp, r.vsp)
            prev.ssp = max(prev.ssp, r.ssp)
            prev.dynamic_stack = prev.dynamic_stack or r.dynamic_stack
    return list(seen.values())


def report(records: list[KernelRecord], warnings: list[str], errors: list[str], verbose: bool,
           json_out: str | None) -> int:
    records = dedupe(records)
    total = len(records)
    failed = [r for r in records if not r.ok]
    passed = total - len(failed)

    for w in warnings:
        print(f"isa_audit: warning: {w}", file=sys.stderr)
    for e in errors:
        print(f"isa_audit: ERROR: {e}", file=sys.stderr)
    if verbose:
        for r in sorted(records, key=lambda r: (r.obj, r.name)):
            status = "ok  " if r.ok else "FAIL"
            print(f"  {status} {r.name} [{r.obj}] PRIV={r.priv} VSP={r.vsp} SSP={r.ssp}"
                  f"{' DYNSTACK' if r.dynamic_stack else ''}")
    for r in sorted(failed, key=lambda r: (r.obj, r.name)):
        print(f"FAIL {r.name} [{r.obj}]: PRIV={r.priv} VSP={r.vsp} SSP={r.ssp}"
              f"{' dynamic_callstack=true' if r.dynamic_stack else ''}")

    print(f"{passed}/{total} kernels PRIV=0, VSP=0, SSP=0")

    if json_out:
        payload = {
            "passed": passed,
            "total": total,
            "failed": [dataclasses.asdict(r) for r in failed],
            "kernels": [dataclasses.asdict(r) for r in records],
            "warnings": warnings,
            "errors": errors,
        }
        Path(json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    rc = 0
    if total == 0:
        print("isa_audit: ERROR: zero kernels found (build the *_device targets with HIP enabled first)",
              file=sys.stderr)
        rc = 1
    if failed:
        print(f"isa_audit: ERROR: {len(failed)} kernel(s) violate PRIV=0, VSP=0, SSP=0", file=sys.stderr)
        rc = 1
    if errors:
        print(f"isa_audit: ERROR: {len(errors)} object(s) with device code could not be audited "
              "(audit incomplete)", file=sys.stderr)
        rc = 1
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build_dir", nargs="?", help="CMake build directory to scan for *.o")
    ap.add_argument("--rocm-path", default=os.environ.get("ROCM_PATH") or "/opt/rocm")
    ap.add_argument("--offload-arch", default="gfx1201")
    ap.add_argument("--parse-notes", metavar="FILE",
                    help="audit an existing `llvm-readobj --notes` text dump instead of scanning objects")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--json", metavar="OUT", help="also write a JSON report")
    ap.add_argument("-v", "--verbose", action="store_true", help="list every kernel")
    args = ap.parse_args(argv)

    if args.parse_notes:
        text = Path(args.parse_notes).read_text(encoding="utf-8", errors="replace")
        return report(kernels_from_notes(text, args.parse_notes), [], [], args.verbose, args.json)

    if not args.build_dir:
        ap.error("build_dir is required unless --parse-notes is given")
    build_dir = Path(args.build_dir).resolve()
    if not build_dir.is_dir():
        print(f"isa_audit: ERROR: build dir not found: {build_dir}", file=sys.stderr)
        print("0/0 kernels PRIV=0, VSP=0, SSP=0")
        return 1

    rocm = Path(args.rocm_path)
    tools = Tools(
        bundler=_find_tool(rocm, ("clang-offload-bundler",)),
        readobj=_find_tool(rocm, ("llvm-readobj", "llvm-readelf")),
        objcopy=_find_tool(rocm, ("llvm-objcopy",)),
    )
    warnings: list[str] = []
    if not tools.bundler:
        warnings.append(f"clang-offload-bundler not found under {rocm}/llvm/bin or PATH")
    if not tools.readobj:
        warnings.append(f"llvm-readobj not found under {rocm}/llvm/bin or PATH")

    objs = find_objects(build_dir)
    records: list[KernelRecord] = []
    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(audit_object, o, build_dir, tools, args.offload_arch) for o in objs]
        for fut in futures:
            res = fut.result()
            records.extend(res.records)
            if res.warning:
                warnings.append(res.warning)
            if res.error:
                errors.append(res.error)

    if args.verbose:
        print(f"isa_audit: scanned {len(objs)} object file(s) under {build_dir} for {args.offload_arch}")
    return report(records, warnings, errors, args.verbose, args.json)


if __name__ == "__main__":
    sys.exit(main())
