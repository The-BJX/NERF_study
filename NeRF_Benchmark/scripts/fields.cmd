@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44
set CUDA_HOME=%CD%\environments\cuda\Library
set CUDA_PATH=%CUDA_HOME%
set INCLUDE=%CUDA_HOME%\include\targets\x64;%INCLUDE%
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
pushd repos\instant-ngp\dependencies\tiny-cuda-nn\bindings\torch
python setup.py build_ext --build-temp "%ROOT%\environments\objtc" --build-lib "%ROOT%\environments\fields" > "%ROOT%\environments\tc.log" 2>&1
popd
python scripts\build_fields.py build_ext --build-temp environments\objrip --build-lib environments\fields > environments\rip.log 2>&1
pushd repos\nvdiffrast
python setup.py build_ext --build-temp "%ROOT%\environments\objnd" --build-lib "%ROOT%\environments\fields" > "%ROOT%\environments\nd.log" 2>&1
popd
