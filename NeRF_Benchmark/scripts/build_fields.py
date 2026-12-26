from pathlib import Path as P
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
from setuptools import setup

p = P("repos/Rip-NeRF/neural_field/encoding/rip_encoding_internal/cuda/csrc")
import shutil

q = P("environments/rip_src")
shutil.copytree(p, q, dirs_exist_ok=True)
p = q
f = p / "interpolation.cu"
f.write_text(f.read_text().replace(".type()", ".scalar_type()"))
setup(
    name="tri_encoding_cuda",
    packages=[],
    ext_modules=[
        CUDAExtension(
            "tri_encoding_cuda", [str(p / "bindings.cpp"), str(p / "interpolation.cu")]
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
