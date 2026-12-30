# Building PETLS 1.0.1 on Windows x64

The default replay does not need this step. The source build uses a Visual Studio x64 developer shell with the MSVC headers and Windows SDK, plus Clang, Ninja, CMake, Eigen, Boost and pybind11. The test host already had these C++ tools installed. The Python package was built in a separate empty virtual environment, not imported from the existing installation.

1. Install Visual Studio Build Tools with C++ desktop development and a Windows SDK. Start an **x64 Native Tools Command Prompt** with conda available and change to the repository root.
2. Use a conda prefix with the toolchain listed in `tools/toolchain-windows.txt`. The file records the build host versions, not a pip requirements file. The example below requests a separate tools prefix. If one already exists, use its Library directory instead.
3. Use a 64-bit CPython 3.11 environment. Activate the target before running the helper. Do not use the full bundle if you only need the lightweight replay.

```bat
conda create -n psl-tools -c conda-forge -c defaults --file tools\toolchain-windows.txt
conda activate psl-tools
set "PSL_LIBRARY=%CONDA_PREFIX%\Library"
py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r environment.txt
python tools\build_windows.py --library "%PSL_LIBRARY%"
python -m pip check
python -c "import petls; print(petls.__file__)"
python reproduce.py --native
```

The helper downloads the [PyPI source archive](https://pypi.org/project/petls/1.0.1/#files), checks its SHA-256, uses local Eigen and pybind11, removes incompatible compiler flags, replaces a compiler-specific chrono namespace and disables optional alpha-complex and LAPACK support. It does not change the eigensolver code. Visual Studio x64 compiler headers, SDK, and conda libraries are build prerequisites, not supplied by pip. The example conda creation command was not used to reinstall the pre-existing toolchain. If exact conda builds are unavailable, use an existing compatible toolchain or the compiler-free replay.
