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
pushd repos\nvdiffrast
python setup.py egg_info --egg-base "%ROOT%\environments\fields"
popd
