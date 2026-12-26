@echo off
rem Builds build\scan_figure.exe, the scans for the figure, with GCC 16.2.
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
if exist build\scan_figure.exe del build\scan_figure.exe
if exist build\scan_figure.exe (
    echo The old build\scan_figure.exe could not be deleted. Nothing was built.
    popd
    exit /b 1
)
set "FLAGS=-std=c++26 -freflection -fcontracts -fcontract-evaluation-semantic=ignore -O2 -mavx2 -mfma -ffp-contract=off -Wa,-muse-unaligned-vector-move -static -Wall -Wextra -Wl,--no-insert-timestamp"
echo Flags: %FLAGS%
g++ %FLAGS% "-DBUILD_FLAGS=\"%FLAGS%\"" -I include src\scan_figure\scan_figure.cpp -o build\scan_figure.exe -lstdc++exp
if errorlevel 1 (
    echo The build of build\scan_figure.exe failed.
    popd
    exit /b 1
)
echo Built build\scan_figure.exe
popd
exit /b 0
