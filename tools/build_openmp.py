"""Build the optional native library with the selected OpenMP C compiler."""

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=os.environ.get("CC") or
                        ("cl" if os.name == "nt" and shutil.which("cl") else "gcc"),
                        help="compiler executable path (default: CC, cl, or gcc)")
    parser.add_argument("--compiler-style", choices=("msvc", "gnu"))
    parser.add_argument("--output", type=Path, help="alternate path to the compiled library")
    args = parser.parse_args()
    compiler = shutil.which(args.compiler)
    if compiler is None:
        parser.error(f"compiler {args.compiler!r} not found; load a compiler or pass --compiler")
    source = Path(__file__).resolve().parents[1] / "src" / "backends" / "openmp_kernels.c"
    library = (args.output or source.parents[1] / (
        "_openmp_native.dll" if os.name == "nt" else "_openmp_native.so")).resolve()
    style = args.compiler_style or (
        "msvc" if Path(compiler).stem.lower() in {"cl", "clang-cl"} else "gnu"
    )
    library.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="_openmp_build_", dir=library.parent) as temp:
        output = Path(temp) / library.name
        if style == "msvc":
            flags = ["/nologo", "/std:c11", "/O2", "/fp:strict", "/openmp",
                     "/LD", str(source), f"/Fe{output}"]
        else:
            flags = ["-std=c11", "-O3", "-ffp-contract=off", "-fopenmp", "-shared"]
            if os.name != "nt":
                flags.append("-fPIC")
            flags += [str(source), "-o", str(output), "-lm"]
        command = [compiler, *flags]
        print(shlex.join(command), flush=True)
        subprocess.run(command, check=True, cwd=temp)
        output.replace(library)
    print(f"Built {library}")


if __name__ == "__main__":
    main()
