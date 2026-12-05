@echo off
rem Build Strata 0.2.14's engine for the q4_lite shape (Qwen4-35B-A3B) on Windows with CUDA.
rem Needs: Visual Studio 2022 Build Tools (C++), CUDA Toolkit 12.x/13.x, CMake, Ninja, git.
rem Edit the three lines below, then run this from any folder.
set STRATA_SRC=C:\path\to\Strata-0.2.14-qwen4
set VCVARS="C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
rem 89 = RTX 40 series. 86 = RTX 30, 75 = RTX 20, 120 = RTX 50. Several: "86;89"
set CUDA_ARCH=89

setlocal
call %VCVARS% || exit /b 1
cd /d %STRATA_SRC% || exit /b 1
cmake -S . -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% -DSTRATA_GEOMETRY=q4_lite ^
  -DSTRATA_BUILD_TESTS=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON || exit /b 1
cmake --build build-q4lite --target strata -j 12 || exit /b 1
build-q4lite\strata.exe --geometry
echo BUILD OK - the line above must say q4_lite
