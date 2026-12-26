@echo off
rem Builds build\tests.exe, the library's tests, with GCC 16.2. Contracts are enforced. Run the tests from this folder,
rem since they read the headers they cover by their relative paths.
rem
rem Every build script here has one form. It deletes the old binary first, so that a failed build leaves none. It
rem compiles from this script's own folder with paths relative to it, so that it works from any current folder and the
rem binary holds no absolute path. FLAGS holds every option of the compiler, and -Wl,--no-insert-timestamp keeps the
rem time of the build out of the binary, so that two builds of the same sources give the same bytes. The flags are
rem printed on the line "Flags: ...". It builds only and runs nothing.
setlocal
pushd "%~dp0" || exit /b 1
if not exist build mkdir build
if exist build\tests.exe del build\tests.exe
if exist build\tests.exe (
    echo The old build\tests.exe could not be deleted. Nothing was built.
    popd
    exit /b 1
)
set "FLAGS=-std=c++26 -freflection -fcontracts -fcontract-evaluation-semantic=enforce -O2 -mavx2 -mfma -ffp-contract=off -Wa,-muse-unaligned-vector-move -static -Wall -Wextra -Wl,--no-insert-timestamp"
echo Flags: %FLAGS%
g++ %FLAGS% -I include -I tests tests\main.cpp -o build\tests.exe
if errorlevel 1 (
    echo The build of build\tests.exe failed.
    popd
    exit /b 1
)
echo Built build\tests.exe
popd
exit /b 0
