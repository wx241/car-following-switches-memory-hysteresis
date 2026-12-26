@echo off
rem Builds build\switch_check.exe, the check of the switch counts, with GCC 16.2.
rem
rem Every build script here has one form. It deletes the old binary first, so that a failed build leaves none. It
rem compiles from this script's own folder with paths relative to it, so that it works from any current folder and the
rem binary holds no absolute path. FLAGS holds every option of the compiler, and -Wl,--no-insert-timestamp keeps the
rem time of the build out of the binary, so that two builds of the same sources give the same bytes. The flags are
rem printed on the line "Flags: ...", and passed in the macro BUILD_FLAGS to the program, which writes them into its
rem record. It builds only and runs nothing.
setlocal
pushd "%~dp0" || exit /b 1
if not exist build mkdir build
if exist build\switch_check.exe del build\switch_check.exe
if exist build\switch_check.exe (
    echo The old build\switch_check.exe could not be deleted. Nothing was built.
    popd
    exit /b 1
)
set "FLAGS=-std=c++26 -freflection -fcontracts -fcontract-evaluation-semantic=ignore -O2 -mavx2 -mfma -ffp-contract=off -Wa,-muse-unaligned-vector-move -static -Wall -Wextra -Wl,--no-insert-timestamp"
echo Flags: %FLAGS%
g++ %FLAGS% "-DBUILD_FLAGS=\"%FLAGS%\"" -I include src\switch_check\switch_check.cpp -o build\switch_check.exe
if errorlevel 1 (
    echo The build of build\switch_check.exe failed.
    popd
    exit /b 1
)
echo Built build\switch_check.exe
popd
exit /b 0
