#!/usr/bin/env python3
"""Verify optional x86 ISA translation-unit boundaries in compile_commands.json."""

import argparse
import json
from pathlib import Path
import re
import shlex
import sys


LIBRARY_SOURCES = {
    "src/backend/cpu/kernels/add_rmsnorm/add_rmsnorm_a32_w32_avx2.cpp",
    "src/backend/cpu/kernels/attention/attention_a32_kv32_avx2.cpp",
    "src/backend/cpu/kernels/attention/attention_a32_kv32_flash_avx2.cpp",
    "src/backend/cpu/kernels/attention/attention_a32_kvbf16_avx2.cpp",
    "src/backend/cpu/kernels/attention/attention_abf16_kvbf16_avx2.cpp",
    "src/backend/cpu/kernels/dot_product/dot_product_f32_avx2.cpp",
    "src/backend/cpu/kernels/rmsnorm/rmsnorm_a32_w32_avx2.cpp",
    "src/backend/cpu/kernels/silu_mul/silu_mul_avx2.cpp",
    "src/backend/cpu/kernels/gemm/gemm_a32_wbf16_avx2.cpp",
    "src/backend/cpu/kernels/gemm/gemm_a32_w32_avx2.cpp",
    "src/backend/cpu/kernels/gemm/gemm_a32_w32_packed_b_avx2.cpp",
    "src/backend/cpu/kernels/linear/linear_a32_w32_avx2.cpp",
    "src/backend/cpu/kernels/matmul/matmul_a32_b32_avx2.cpp",
}
TEST_SOURCE = "tests/unit/backend/cpu/kernels/avx_learning/test_avx_learning_avx2.cpp"
CANDIDATE_SOURCE = "tests/benchmark/cpu_kernels/gemm_avx2_candidates.cpp"
AVX_MACROS = ("GEMM_HAS_AVX2_FMA_KERNEL", "RMSNORM_HAS_AVX2_FMA_KERNEL",
              "DOT_PRODUCT_HAS_AVX2_FMA_KERNEL", "AETHERMIND_TEST_HAS_AVX2_FMA",
              "ATTENTION_HAS_AVX2_KERNEL", "ADD_RMSNORM_HAS_AVX2_KERNEL",
              "SILU_MUL_HAS_AVX2_KERNEL")
F16C_SOURCE = "src/backend/cpu/fp16_conversion_f16c.cpp"
AVX2_CONVERSION_SOURCE = "src/backend/cpu/fp16_conversion_avx2.cpp"
BF16_AVX2_CONVERSION_SOURCE = "src/backend/cpu/bf16_conversion_avx2.cpp"
W16_F16_GEMM_SOURCE = "src/backend/cpu/kernels/gemm/gemm_a32_wf16_avx2.cpp"
W16_F16_GEMM_MACRO = "GEMM_HAS_A32_F16_AVX2_FMA_KERNEL"
KVF16_ATTENTION_SOURCE = "src/backend/cpu/kernels/attention/attention_a32_kvf16_avx2.cpp"
KVF16_ATTENTION_MACRO = "ATTENTION_HAS_KVF16_AVX2_KERNEL"

A16_AVX2_SOURCES = {
    "src/backend/cpu/kernels/gemm/gemm_a16_w16_avx2.cpp",
    "src/backend/cpu/kernels/rmsnorm/rmsnorm_a16_w32_avx2.cpp",
}
A16_AVX512BF16_SOURCES = {
    "src/backend/cpu/kernels/gemm/gemm_abf16_wbf16_avx512bf16.cpp",
    "src/backend/cpu/kernels/rmsnorm/rmsnorm_a16_w32_avx512bf16.cpp",
}
A16_AVX512FP16_SOURCES = {
    "src/backend/cpu/kernels/gemm/gemm_af16_wf16_avx512fp16.cpp",
    "src/backend/cpu/kernels/rmsnorm/rmsnorm_a16_w32_avx512fp16.cpp",
}
A16_AVX2_MACRO = "A16_HAS_AVX2_FMA_KERNEL"
A16_AVX512BF16_MACRO = "A16_HAS_AVX512BF16_KERNEL"
A16_AVX512FP16_MACRO = "A16_HAS_AVX512FP16_KERNEL"


def uplift_options(arguments):
    result = set()
    for argument in arguments:
        lower = argument.lower()
        if lower.startswith(("-mavx", "-mfma", "-mf16c", "-msse3", "-mssse3",
                             "-msse4", "-mbmi", "-mlzcnt", "-mpopcnt", "-maes",
                             "-mpclmul", "/arch:avx", "+avx", "+fma")):
            result.add(argument)
        elif lower.startswith("-march=") and lower.split("=", 1)[1] not in {
                "x86-64", "i386", "i486", "i586", "i686", "armv8-a"}:
            result.add(argument)
        elif lower.startswith("-mcpu=") and lower.split("=", 1)[1] != "generic":
            result.add(argument)
        elif lower in {"-march", "-mcpu", "-target-cpu"}:
            result.add(argument)
    return result


def project_sources(source, source_dir):
    def relative(path):
        try:
            value = path.resolve().relative_to(source_dir).as_posix()
        except ValueError:
            return None
        return value if value.startswith(("src/", "apps/", "tests/")) else None

    direct = relative(source)
    if direct is not None:
        return {direct}, False
    if "Unity" not in source.parts:
        return set(), False
    # CMake-generated Unity files live in the build tree. Attribute them by
    # their included sources so a target-wide ISA flag cannot escape checking.
    included = set()
    for name in re.findall(r'^\s*#\s*include\s+"([^"]+)"', source.read_text(), re.MULTILINE):
        path = Path(name)
        value = relative(path if path.is_absolute() else source.parent / path)
        if value is not None:
            included.add(value)
    return included, True


def verify(source_dir, build_dir, expect_avx2, expect_f16c=False, expect_avx2_conversion=False,
           expect_a16_avx2=False, expect_a16_avx512bf16=False, expect_a16_avx512fp16=False):
    source_dir = source_dir.resolve()
    entries = json.loads((build_dir / "compile_commands.json").read_text())
    cache = (build_dir / "CMakeCache.txt").read_text()
    disabled_bools = {"", "0", "OFF", "NO", "FALSE", "N", "IGNORE", "NOTFOUND"}

    def cache_enabled(name):
        value = next((line.split("=", 1)[1] for line in cache.splitlines()
                      if line.startswith(f"{name}:BOOL=")), "OFF").upper()
        return value not in disabled_bools

    tests_enabled = cache_enabled("BUILD_TESTS")
    benchmarks_enabled = cache_enabled("BUILD_BENCHMARKS")
    legacy_sources = LIBRARY_SOURCES | {TEST_SOURCE}
    candidate_sources = {CANDIDATE_SOURCE}
    a16_sources = A16_AVX2_SOURCES | A16_AVX512BF16_SOURCES | A16_AVX512FP16_SOURCES
    optional_sources = (legacy_sources
                        | {F16C_SOURCE, AVX2_CONVERSION_SOURCE, BF16_AVX2_CONVERSION_SOURCE, W16_F16_GEMM_SOURCE,
                           KVF16_ATTENTION_SOURCE}
                        | a16_sources
                        | candidate_sources)
    expected = {name: {"-mavx2", "-mfma"} for name in
                ((LIBRARY_SOURCES | ({TEST_SOURCE} if tests_enabled else set())) if expect_avx2 else set())}
    if expect_avx2 and (tests_enabled or benchmarks_enabled):
        expected[CANDIDATE_SOURCE] = {"-mavx2", "-mfma"}
    if expect_f16c:
        expected[F16C_SOURCE] = {"-mavx", "-mf16c"}
    if expect_avx2 and expect_f16c:
        for name in (W16_F16_GEMM_SOURCE, KVF16_ATTENTION_SOURCE):
            expected[name] = {"-mavx2", "-mfma", "-mavx", "-mf16c"}
    if expect_avx2_conversion:
        expected[AVX2_CONVERSION_SOURCE] = {"-mavx2"}
        expected[BF16_AVX2_CONVERSION_SOURCE] = {"-mavx2"}
    if expect_a16_avx2:
        expected.update({name: {"-mavx2", "-mfma", "-mavx", "-mf16c"} for name in A16_AVX2_SOURCES})
    if expect_a16_avx512bf16:
        expected.update({name: {"-mavx512f", "-mavx512bf16"} for name in A16_AVX512BF16_SOURCES})
    if expect_a16_avx512fp16:
        expected.update({name: {"-mavx512f", "-mavx512fp16"} for name in A16_AVX512FP16_SOURCES})
    seen = set()
    project_entries = 0
    for entry in entries:
        source = Path(entry["file"])
        if not source.is_absolute():
            source = Path(entry["directory"]) / source
        owned_sources, unity = project_sources(source, source_dir)
        if not owned_sources:
            continue
        if unity and owned_sources & optional_sources:
            raise ValueError(f"Optional ISA implementation merged into Unity: {source}")
        relative = str(source) if unity else next(iter(owned_sources))
        project_entries += 1
        arguments = entry.get("arguments")
        if arguments is None:
            arguments = shlex.split(entry["command"])
        options = uplift_options(arguments)
        if relative in optional_sources:
            if relative not in expected:
                if relative in legacy_sources:
                    kind = "AVX2"
                elif relative == BF16_AVX2_CONVERSION_SOURCE:
                    kind = "BF16"
                elif relative in A16_AVX2_SOURCES:
                    kind = "A16 AVX2"
                elif relative in A16_AVX512BF16_SOURCES:
                    kind = "A16 AVX512-BF16"
                elif relative in A16_AVX512FP16_SOURCES:
                    kind = "A16 AVX512-FP16"
                elif relative in candidate_sources:
                    kind = "AVX2 candidate"
                else:
                    kind = "FP16"
                raise ValueError(f"Optional {kind} source compiled in baseline: {relative}")
            lto_options = [argument for argument in arguments
                           if argument.startswith("-flto") or argument == "-fno-lto"]
            if options != expected[relative] or not lto_options or lto_options[-1] != "-fno-lto":
                raise ValueError(f"Optional source has invalid ISA/LTO options: {relative}: {sorted(options)}")
            seen.add(relative)
        elif options:
            raise ValueError(f"Baseline translation unit has ISA uplift options: {relative}: {sorted(options)}")
        definitions = [argument[2:].split("=", 1)[0] for argument in arguments if argument.startswith("-D")]
        forbidden = set(AVX_MACROS) if not expect_avx2 else set()
        if not expect_f16c:
            forbidden.add("FP16_HAS_F16C_CONVERSION")
        if not (expect_avx2 and expect_f16c):
            forbidden.update((W16_F16_GEMM_MACRO, KVF16_ATTENTION_MACRO))
        if not expect_avx2_conversion:
            forbidden.add("FP16_HAS_AVX2_CONVERSION")
            forbidden.add("BF16_HAS_AVX2_CONVERSION")
        if not expect_a16_avx2:
            forbidden.add(A16_AVX2_MACRO)
        if not expect_a16_avx512bf16:
            forbidden.add(A16_AVX512BF16_MACRO)
        if not expect_a16_avx512fp16:
            forbidden.add(A16_AVX512FP16_MACRO)
        if forbidden.intersection(definitions):
            raise ValueError(f"Optional ISA availability macro in baseline: {relative}")
    if project_entries == 0:
        raise ValueError("No project compile commands found")
    if seen != set(expected):
        raise ValueError(f"Missing optional implementation commands: {sorted(set(expected) - seen)}")
    return {"optional_avx2_compiled": expect_avx2,
            "optional_f16c_compiled": expect_f16c,
            "optional_avx2_conversion_compiled": expect_avx2_conversion,
            "optional_a16_avx2_compiled": expect_a16_avx2,
            "optional_a16_avx512bf16_compiled": expect_a16_avx512bf16,
            "optional_a16_avx512fp16_compiled": expect_a16_avx512fp16,
            "project_compile_commands": project_entries,
            "isa_translation_units": sorted(seen)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--expect-avx2", required=True, choices=("ON", "OFF"))
    parser.add_argument("--expect-f16c", default="OFF", choices=("ON", "OFF"))
    parser.add_argument("--expect-avx2-conversion", default="OFF", choices=("ON", "OFF"))
    parser.add_argument("--expect-a16-avx2", default="OFF", choices=("ON", "OFF"))
    parser.add_argument("--expect-a16-avx512bf16", default="OFF", choices=("ON", "OFF"))
    parser.add_argument("--expect-a16-avx512fp16", default="OFF", choices=("ON", "OFF"))
    options = parser.parse_args()
    try:
        result = verify(options.source_dir, options.build_dir, options.expect_avx2 == "ON",
                        options.expect_f16c == "ON", options.expect_avx2_conversion == "ON",
                        options.expect_a16_avx2 == "ON",
                        options.expect_a16_avx512bf16 == "ON",
                        options.expect_a16_avx512fp16 == "ON")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"CPU ISA build verification failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
