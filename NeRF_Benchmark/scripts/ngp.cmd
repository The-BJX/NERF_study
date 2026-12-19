@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44
set CUDA_HOME=%CD%\environments\cuda\Library
set CUDA_PATH=%CUDA_HOME%
set LIB=%CUDA_HOME%\lib;%LIB%
set PATH=%CD%\environments\core\Scripts;%CUDA_HOME%\bin;%PATH%
set TORCH_CUDA_ARCH_LIST=12.0
set MAX_JOBS=1
set DISTUTILS_USE_SDK=1
set VSCMD_SKIP_SENDTELEMETRY=1
set NVCC_PREPEND_FLAGS=-allow-unsupported-compiler -Xcompiler=/utf-8
set CL=/utf-8
set ROOT=%CD%
set TEMP=%CD%\environments\tmp
set TMP=%CD%\environments\tmp
set TCNN_CUDA_ARCHITECTURES=120
set CUDACXX=%CUDA_HOME%\bin\nvcc.exe
set CUDAToolkit_ROOT=%CUDA_HOME%
cmake -S repos/instant-ngp -B environments/ngp -G Ninja -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DCMAKE_BUILD_TYPE=Release -DNGP_BUILD_WITH_GUI=OFF -DNGP_BUILD_WITH_OPTIX=OFF -DNGP_BUILD_WITH_VULKAN=OFF -DNGP_BUILD_EXECUTABLE=OFF -DNGP_BUILD_WITH_RTC=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DPython_EXECUTABLE=%CD%/environments/core/Scripts/python.exe
if errorlevel 1 exit /b 1
cmake --build environments/ngp --target pyngp --parallel 1
