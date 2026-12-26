@echo off
rem Builds build\grad_lib.dll, the gradient library for Python, with GCC 16.2. The library holds the C++ runtime, so
rem that Python can load it on a machine without a compiler.
rem
rem Every build script here has one form. It deletes the old binary first, so that a failed build leaves none. It
rem compiles from this script's own folder with paths relative to it, so that it works from any current folder and the
rem binary holds no absolute path. FLAGS holds every option of the compiler, and -Wl,--no-insert-timestamp keeps the
rem time of the build out of the binary, so that two builds of the same sources give the same bytes. The flags are
rem printed on the line "Flags: ...". It builds only and runs nothing.
setlocal
pushd "%~dp0" || exit /b 1
if not exist build mkdir build
if exist build\grad_lib.dll del build\grad_lib.dll
if exist build\grad_lib.dll (
    echo The old build\grad_lib.dll could not be deleted. Nothing was built.
    popd
    exit /b 1
)
set "FLAGS=-std=c++26 -freflection -fcontracts -fcontract-evaluation-semantic=ignore -O2 -mavx2 -mfma -ffp-contract=off -Wa,-muse-unaligned-vector-move -static -shared -Wall -Wextra -Wl,--no-insert-timestamp"
echo Flags: %FLAGS%
g++ %FLAGS% -I include src\grad_lib.cpp -o build\grad_lib.dll
if errorlevel 1 (
    echo The build of build\grad_lib.dll failed.
    popd
    exit /b 1
)
echo Built build\grad_lib.dll
popd
exit /b 0
