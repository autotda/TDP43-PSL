"""Build the PETLS 1.0.1 extension for the active CPython 3.11 x64 environment."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

SOURCE = "https://files.pythonhosted.org/packages/38/43/c489a558d5e7972e409b180d83663d2601406bea8be8fbc8cdcaa703ca47/petls-1.0.1.tar.gz"
SHA256 = "46a7b2ba942d57ee64924abbcc670abd7e07e3a692d5d58deb8e257c77a59a34"


def configure(source):
    cmake = source / "CMakeLists.txt"
    text = cmake.read_text(encoding="utf-8")
    cmake.write_text(text.replace("add_subdirectory(cpp)", "find_package(Eigen3 REQUIRED NO_MODULE)\nadd_subdirectory(cpp)"), encoding="utf-8")
    cpp = source / "cpp/CMakeLists.txt"
    text = cpp.read_text(encoding="utf-8")
    text = text[:text.index("set(CMAKE_CXX_FLAGS ")] + text[text.index("# pthread from flagser"):]
    text = text.replace("set(Boost_NO_BOOST_CMAKE ON)", "")
    text = text[:text.index("# get eigen")] + "find_package(Eigen3 REQUIRED NO_MODULE)\n" + text[text.index("include_directories(${CMAKE_CURRENT_LIST_DIR}/include/spectra/include)"):]
    cpp.write_text(text, encoding="utf-8")
    (source / "pybind11.cmake").write_text("find_package(pybind11 CONFIG REQUIRED)\n", encoding="utf-8")
    header = source / "cpp/include/petls_headers/petls.hpp"
    text = header.read_text(encoding="utf-8")
    header.write_text(text.replace("std::chrono::_V2::", "std::chrono::"), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="Conda Library folder with clang, Eigen, Boost and CMake")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11) or not os.environ.get("INCLUDE"):
        parser.error("Use a Visual Studio x64 Developer shell with CPython 3.11")
    library = args.library.resolve(strict=True)
    bin_dir = library / "bin"
    environment = os.environ.copy()
    environment.update(PATH=str(bin_dir) + os.pathsep + environment["PATH"],
                       CC=(bin_dir / "clang.exe").as_posix(), CXX=(bin_dir / "clang++.exe").as_posix(),
                       CMAKE_PREFIX_PATH=library.as_posix(), CMAKE_GENERATOR="Ninja",
                       CMAKE_ARGS="-DPETLS_USE_ALPHA_COMPLEX=OFF -DPETLS_USE_LAPACK=OFF",
                       CMAKE_BUILD_PARALLEL_LEVEL="2")
    with tempfile.TemporaryDirectory(prefix="petls-") as temp:
        archive = Path(temp) / "petls-1.0.1.tar.gz"
        with urllib.request.urlopen(SOURCE, timeout=90) as response:
            archive.write_bytes(response.read())
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            raise RuntimeError("PETLS source hash mismatch")
        with tarfile.open(archive) as bundle:
            bundle.extractall(temp, filter="data")
        source = Path(temp) / "petls-1.0.1"
        configure(source)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-build-isolation",
                        "--no-deps", "--no-cache-dir", "."], cwd=source, env=environment, check=True)


if __name__ == "__main__":
    main()
