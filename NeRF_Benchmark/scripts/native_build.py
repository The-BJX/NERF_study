"""Recompile two units and relink the local native release in an isolated directory."""
from pathlib import Path as P
import shutil,subprocess
old=P('environments/ngp').resolve()
new=P('environments/native_lab').resolve()
new.mkdir(exist_ok=True)
src=P('repos/instant-ngp').resolve()
for f in old.rglob('*'):
    if f.is_file() and f.suffix in ('.obj','.lib','.dll') and f.name not in ('ngp.lib','pyngp.lib','cmake_device_link.obj','python_api.cu.obj','testbed_nerf.cu.obj'):
        dst=new/f.relative_to(old)
        if not dst.exists():dst.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(f,dst)
def sub(x,a,b):
    assert x.count(a)==1,(a,x.count(a))
    return x.replace(a,b)
ad=(src/'dependencies/tiny-cuda-nn/include/tiny-cuda-nn/optimizers/adam.h').read_text()
(new/'research_adam.h').write_text(sub(ad,'private:','public: // expose moment buffers only within this compilation unit'))
s=(src/'src/testbed_nerf.cu').read_text(encoding='utf8')
s=s.replace('namespace ngp {\n','''#include "research_adam.h"
namespace ngp {
float research_angle=0, research_rows=0;
int research_penalty=0;
// Only the decoder prefix is shared. Never copy the encoding or occupancy grid.
void lab_copy(Testbed& dst, Testbed& src, bool state) {
    size_t count=dst.first_encoder_param();
    if (!count || count!=src.first_encoder_param() || dst.n_params()!=src.n_params()) throw std::runtime_error("Incompatible network");
    CUDA_CHECK_THROW(cudaDeviceSynchronize());
    auto d=dst.m_trainer, s=src.m_trainer;
    auto cp=[count](auto* a,auto* b){CUDA_CHECK_THROW(cudaMemcpy(a,b,count*sizeof(*a),cudaMemcpyDeviceToDevice));};
    if (state) {
        auto adam=[](Testbed& x){
            auto o=x.m_optimizer;
            while(o->n_nested())o=o->nested();
            auto a=dynamic_cast<tcnn::AdamOptimizer<network_precision_t>*>(o.get());
            if (!a) throw std::runtime_error("Expected Adam");
            return a;
        };
        auto a=adam(dst), b=adam(src);
        cp(a->m_first_moments.data(),b->m_first_moments.data());
        cp(a->m_second_moments.data(),b->m_second_moments.data());
        cp(a->m_param_steps.data(),b->m_param_steps.data());
        cp(d->params_full_precision(),s->params_full_precision());
        cp(d->params(),s->params());
    } else {
        std::vector<network_precision_t> h(count);
        CUDA_CHECK_THROW(cudaMemcpy(h.data(),s->params_inference(),count*sizeof(network_precision_t),cudaMemcpyDeviceToHost));
        std::vector<float> full(h.begin(),h.end());
        CUDA_CHECK_THROW(cudaMemcpy(d->params_full_precision(),full.data(),count*sizeof(float),cudaMemcpyHostToDevice));
        cp(d->params(),s->params_inference());
    }
    cp(d->params_inference(),s->params_inference());
}
std::string lab_block(Testbed& x,int part) {
    CUDA_CHECK_THROW(cudaDeviceSynchronize());
    size_t n=x.first_encoder_param(),start=part==2?n:0;
    size_t size=part==2?x.n_params()-n:n;
    std::string h(size*sizeof(network_precision_t),0);
    CUDA_CHECK_THROW(cudaMemcpy(&h[0],(part==0?x.m_trainer->params():x.m_trainer->params_inference())+start,h.size(),cudaMemcpyDeviceToHost));
    return h;
}
''',1)
for kernel,types,values in [('generate_training_samples_nerf','float lab_angle','research_angle'),('compute_loss_kernel_train_nerf','int lab_penalty, float lab_rows','research_penalty, research_rows')]:
    pat='void '+kernel+'(\n\tconst uint32_t n_rays,'
    s=sub(s,pat,pat+'\n\t'+types+',')
    pat=kernel+',\n\t\t\t0,\n\t\t\tstream,\n\t\t\tcounters.rays_per_batch,'
    s=sub(s,pat,pat+'\n\t\t\t'+values+',')
s=sub(s,'vec3 warped_dir = warp_direction(ray_d_normalized);','''vec3 color_dir=ray_d_normalized;
    if(lab_angle!=0.f){
        // Nerf coordinates (x,y,z) map to NGP (y,z,x).
        float az=atan2f(color_dir.x,color_dir.z);
        float el=fminf(1.5707963f,fmaxf(-1.5707963f,asinf(fminf(1.f,fmaxf(-1.f,color_dir.y)))+lab_angle));
        color_dir=vec3{cosf(el)*sinf(az),sinf(el),cosf(el)*cosf(az)};
    }
    vec3 warped_dir = warp_direction(color_dir);''')
s=sub(s,'float T = 1.f;','float T = 1.f, lab_tau=0.f;')
s=sub(s,'depth_ray += weight * cur_depth;', 'depth_ray += weight * cur_depth; lab_tau+=density*dt;')
s=sub(s,'lg.loss /= img_pdf * uv_pdf;','''float rw=1.f+lab_rows*(1.f-2.f*uv.y);
    lg.gradient*=rw;lg.loss*=rw;
    bool reliable=texsamp.a==0.f;
    if(lab_penalty>=2 && reliable){
        for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++){
            vec2 near_uv=uv+vec2{float(a)/resolution.x,float(b)/resolution.y};
            if(near_uv.x>=0 && near_uv.x<1 && near_uv.y>=0 && near_uv.y<1)
                reliable &= (read_rgba(near_uv,resolution,metadata[img].pixels,metadata[img].image_data_type).a==0.f);
        }
    }
    float diff=1.f-T-texsamp.a;
    float lab_grad=0.f,lab_loss=0.f;
    if(lab_penalty==1 || lab_penalty==2){
        lab_grad=.2f*diff*T;lab_loss=.1f*diff*diff;
    }
    if(lab_penalty>=2 && reliable){
        lab_grad=.1f;lab_loss=.1f*lab_tau;
    }
    lg.loss+=vec3(lab_loss);
    lg.loss /= img_pdf * uv_pdf;''')
s=sub(s,'dot(lg.gradient, T * rgb - suffix) + depth_supervision','dot(lg.gradient, T * rgb - suffix) + depth_supervision + lab_grad')
(new/'testbed_nerf.cu').write_text(s,encoding='utf8')
s=(src/'src/python_api.cu').read_text(encoding='utf8')
s=s.replace('namespace ngp {\n','''namespace ngp {
extern float research_angle,research_rows;
extern int research_penalty;
void lab_copy(Testbed&,Testbed&,bool);
std::string lab_block(Testbed&,int);
''',1)
s=sub(s,'.def("n_params",','''.def("lab_set",[](Testbed&,float a,int p,float r){research_angle=a;research_penalty=p;research_rows=r;})
        .def("lab_copy",&lab_copy)
        .def("lab_block",[](Testbed& x,int i){return py::bytes(lab_block(x,i));})
        .def("n_params",''')
(new/'python_api.cu').write_text(s,encoding='utf8')
commands=subprocess.check_output(['environments/core/Scripts/ninja.exe','-C',str(old),'-t','commands','pyngp'],text=True).splitlines()
import os
(new/'tmp').mkdir(exist_ok=True)
os.environ['TEMP']=os.environ['TMP']=str(new/'tmp')
for name in ([] if os.getenv('LAB_RELINK') else ['testbed_nerf','python_api']):
    (new/'CMakeFiles'/('ngp.dir' if name=='testbed_nerf' else 'pyngp.dir')/'src').mkdir(parents=True,exist_ok=True)
    c=next(c for c in commands if 'nvcc.exe' in c and ' -c '+str(src/'src'/(name+'.cu'))+' ' in c)
    c=c.replace(str(src/'src'/(name+'.cu')),str(new/(name+'.cu')))
    print(name,flush=True);subprocess.run(c,cwd=new,check=True)
for c in commands[-3:]:
    c=c.replace(str(old),str(new)).replace(old.as_posix(),new.as_posix())
    subprocess.run(c,cwd=new,check=True)
