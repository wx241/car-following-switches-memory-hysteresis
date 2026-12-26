@echo off
rem Builds build\refine_test.exe, the refinement test, with GCC 16.2.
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
if exist build\refine_test.exe del build\refine_test.exe
if exist build\refine_test.exe (
    echo The old build\refine_test.exe could not be deleted. Nothing was built.
    popd
    exit /b 1
)
set "FLAGS=-std=c++26 -freflection -fcontracts -fcontract-evaluation-semantic=ignore -O2 -mavx2 -mfma -ffp-contract=off -Wa,-muse-unaligned-vector-move -static -Wall -Wextra -Wl,--no-insert-timestamp"
echo Flags: %FLAGS%
g++ %FLAGS% "-DBUILD_FLAGS=\"%FLAGS%\"" -I include -I src src\refine_test\refine_test.cpp -o build\refine_test.exe -lstdc++exp
if errorlevel 1 (
    echo The build of build\refine_test.exe failed.
    popd
    exit /b 1
)
echo Built build\refine_test.exe
popd
exit /b 0
