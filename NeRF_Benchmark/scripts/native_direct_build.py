"""Generate a second isolated build with direct field queries and gradients."""
from pathlib import Path
code=Path('scripts/native_build.py').read_text(encoding='utf-8-sig').replace('environments/native_lab','environments/native_direct')
code=code.replace('float research_angle=0',r"""
// Fixed-size class batch. Marshal through checked host buffers.
std::string lab_field(Testbed& x,std::string input,std::string grad,bool infer) {
    const uint32_t n=4096, w=x.m_network->padded_output_width();
    if (input.size()!=n*7*sizeof(float) || x.m_network->input_width()!=7 || !w) throw std::runtime_error("Invalid field batch");
    GPUMatrix<float> u(7,n);
    GPUMatrix<network_precision_t> y(w,n);
    CUDA_CHECK_THROW(cudaMemcpy(u.data(),input.data(),input.size(),cudaMemcpyHostToDevice));
    cudaStream_t stream=x.m_stream.get();
    if(grad.empty()){
        x.m_network->inference_mixed_precision(stream,u,y,infer);
        CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
        std::string output(n*w*sizeof(network_precision_t),0);
        CUDA_CHECK_THROW(cudaMemcpy(&output[0],y.data(),output.size(),cudaMemcpyDeviceToHost));
        return output;
    }
    if(grad.size()!=n*w*sizeof(network_precision_t)) throw std::runtime_error("Invalid derivative size");
    CUDA_CHECK_THROW(cudaMemcpy(y.data(),grad.data(),grad.size(),cudaMemcpyHostToDevice));
    x.m_trainer->training_step(stream,u,{},nullptr,false,nullptr,false,GradientMode::Overwrite,&y);
    x.m_trainer->optimizer_step(stream,128.f);
    CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
    return {};
}
float research_angle=0""")
code=code.replace('extern float research_angle', 'std::string lab_field(Testbed&,std::string,std::string,bool);\nextern float research_angle')
code=code.replace('.def("lab_copy",&lab_copy)',r""".def("lab_copy",&lab_copy)
        .def("lab_field",[](Testbed& x,py::bytes u,py::bytes g,bool infer){return py::bytes(lab_field(x,u,g,infer));})
        .def("lab_scale",[](Testbed& x){return 128.f;})""")
code=code.replace('.def("lab_scale",[](Testbed& x){return 128.f;})','')
code=code.replace('std::string lab_field(Testbed& x,','float lab_scale(Testbed& x){return 128.f;}\nstd::string lab_field(Testbed& x,').replace('std::string lab_field(Testbed&,','float lab_scale(Testbed&);\nstd::string lab_field(Testbed&,').replace('.def("lab_field",','.def("lab_scale",&lab_scale)\n        .def("lab_field",')
exec(compile(code,'native_build_direct','exec'))
