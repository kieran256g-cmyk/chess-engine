// Warm-start training for the existing symmetric 32->16 chess value head.
// CSV rows: teacher centipawns, base centipawns, sample weight, 32 normalized inputs.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int Inputs=32, Width=16, Stride=Inputs+2, Params=Width*Stride, Batch=96;
using Weights=std::array<float,Params>;
struct Sample {float teacher, base, weight, x[Inputs];};
static_assert(sizeof(Sample)==(Inputs+3)*sizeof(float));
struct Metrics {double all, close; int close_count;};

void check(cudaError_t err,const char* op){
    if(err!=cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(err));
}
template<class T> struct DeviceBuffer {
    T* p=nullptr;
    explicit DeviceBuffer(size_t n){check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)),"cudaMalloc");}
    ~DeviceBuffer(){cudaFree(p);}
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
};
std::vector<Sample> read_data(const char* path){
    std::ifstream f(path);
    if(!f) throw std::runtime_error(std::string("Cannot read ")+path);
    std::vector<Sample> rows; std::string line;
    while(std::getline(f,line)){
        if(line.empty() || line[0]=='#') continue;
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream in(line); Sample r{};
        if(!(in>>r.teacher>>r.base>>r.weight) || r.weight<=0) throw std::runtime_error("Invalid CSV row");
        for(float& x:r.x) if(!(in>>x) || !std::isfinite(x)) throw std::runtime_error("Missing input");
        rows.push_back(r);
    }
    if(rows.empty()) throw std::runtime_error("Empty split");
    return rows;
}
Weights read_weights(const char* path){
    Weights w{}; std::ifstream f(path);
    for(float& x:w) if(!(f>>x) || !std::isfinite(x)) throw std::runtime_error("Invalid warm start");
    return w;
}

__host__ __device__ float clampf(float x,float lo,float hi){ return fminf(hi,fmaxf(lo,x)); }

__host__ __device__ float forward(const Sample& row,const float* weights,float plus[Width],float minus[Width]){
    float v=0;
    for(int n=0;n<Width;n++){
        const float* w=weights+n*Stride;
        float dot=-0.f;
        for(int i=3;i<Inputs;i++) dot+=w[i]*row.x[i];
        float fixed=w[Inputs]+w[2]*row.x[2];
        float term=(w[0]*row.x[0]+w[1]*row.x[1])+dot;
        plus[n]=fixed+term; minus[n]=fixed-term;
        v+=w[Inputs+1]*(clampf(plus[n],0,3)-clampf(minus[n],0,3));
    }
    return v;
}

__global__ void gradient(const Sample* data,const int* order,int offset,int batch,
                         const float* weights,float* accum){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=batch) return;
    const Sample& row=data[order[offset+i]];
    float plus[Width],minus[Width];
    float value=forward(row,weights,plus,minus);
    float goal=clampf((row.teacher-row.base)/300.f,-3.f,3.f);
    float err=clampf(value-goal,-.48f,.48f)*row.weight/batch;
    for(int n=0;n<Width;n++){
        const int off=n*Stride;
        float ap=(plus[n]>0 && plus[n]<3)?1.f:0.f;
        float am=(minus[n]>0 && minus[n]<3)?1.f:0.f;
        float common=err*weights[off+Inputs+1];
        for(int j=0;j<Inputs;j++){
            float sign=(j==2)?(ap-am):(ap+am);
            atomicAdd(accum+off+j,common*sign*row.x[j]);
        }
        atomicAdd(accum+off+Inputs,common*(ap-am));
        atomicAdd(accum+off+Inputs+1,err*(clampf(plus[n],0,3)-clampf(minus[n],0,3)));
    }
}

__global__ void adam(float* w,const float* prior,const float* grad,float* mean,float* var,
                     float rate,float bias1,float bias2,float reg){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=Params) return;
    float g=grad[i]+reg*(w[i]-prior[i]);
    float a=mean[i]=.9f*mean[i]+.1f*g;
    float b=var[i]=.999f*var[i]+.001f*g*g;
    w[i]-=rate*(a/bias1)/(sqrtf(b/bias2)+1e-8f);
}

Metrics score(const std::vector<Sample>& rows,const Weights& w,float blend){
    double all=0, close=0;
    int n=0;
    for(const auto& r:rows){
        float plus[Width],minus[Width];
        float extra=roundf(clampf((forward(r,w.data(),plus,minus)*blend)*300.f,-360,360));
        float error=std::abs(r.teacher-r.base-extra);
        all+=error;
        if(std::abs(r.teacher)<=150){ close+=error; ++n; }
    }
    return {all/rows.size(), n?close/n:all/rows.size(), n};
}

int main(int argc,char** argv){
    try{
        if(argc<5 || argc>7) throw std::runtime_error("train_value train.csv dev.csv prior.txt output.json [epochs] [seed]");
        int epochs=argc>5?std::stoi(argv[5]):36;
        if(epochs<1||epochs>200) throw std::runtime_error("epochs must be 1–200");
        auto train=read_data(argv[1]),dev=read_data(argv[2]);
        auto start=read_weights(argv[3]), w=start,best=start;
        cudaDeviceProp prop{}; check(cudaGetDeviceProperties(&prop,0),"cudaGetDeviceProperties");
        check(cudaSetDevice(0),"cudaSetDevice");
        DeviceBuffer<Sample> train_gpu(train.size());
        DeviceBuffer<int> order_gpu(train.size());
        DeviceBuffer<float> weight(Params), prior(Params), grad(Params), mean(Params), var(Params);
        const size_t weight_bytes=Params*sizeof(float);
        check(cudaMemcpy(train_gpu.p,train.data(),train.size()*sizeof(Sample),cudaMemcpyHostToDevice),"upload samples");
        check(cudaMemcpy(prior.p,start.data(),weight_bytes,cudaMemcpyHostToDevice),"upload prior");
        check(cudaMemcpy(weight.p,start.data(),weight_bytes,cudaMemcpyHostToDevice),"initialize weights");
        check(cudaMemset(mean.p,0,weight_bytes),"initialize mean");
        check(cudaMemset(var.p,0,weight_bytes),"initialize variance");
        std::vector<int> order(train.size());std::iota(order.begin(),order.end(),0);
        std::mt19937 rng(argc>6?static_cast<uint32_t>(std::stoul(argv[6])):4080);
        auto baseline=score(dev,start,1.f), selected=baseline;
        auto objective=[](Metrics m){return .55*m.all+.45*m.close;};
        double best_objective=objective(baseline); float blend=0.f;
        int step=0,best_epoch=0;
        auto t0=std::chrono::steady_clock::now();
        for(int epoch=1;epoch<=epochs;epoch++){
            std::shuffle(order.begin(),order.end(),rng);
            check(cudaMemcpy(order_gpu.p,order.data(),order.size()*sizeof(int),cudaMemcpyHostToDevice),"upload shuffle order");
            for(int offset=0;offset<static_cast<int>(order.size());offset+=Batch){
                int batch=std::min(Batch,static_cast<int>(order.size())-offset);
                ++step;
                check(cudaMemset(grad.p,0,weight_bytes),"clear gradient");
                gradient<<<(batch+63)/64,64>>>(train_gpu.p,order_gpu.p,offset,batch,weight.p,grad.p);
                adam<<<(Params+127)/128,128>>>(weight.p,prior.p,grad.p,mean.p,var.p,
                    .0024f,1.f-powf(.9f,(float)step),1.f-powf(.999f,(float)step),.008f);
                check(cudaGetLastError(),"training kernels");
            }
            check(cudaMemcpy(w.data(),weight.p,weight_bytes,cudaMemcpyDeviceToHost),"read trained weights");
            for(float candidate:{.25f,.5f,.75f,1.f}){
                Weights mixed{};
                for(int i=0;i<Params;i++)mixed[i]=start[i]+candidate*(w[i]-start[i]);
                auto m=score(dev,mixed,1.f);
                if(m.close<=baseline.close && objective(m)<best_objective){
                    best=mixed;selected=m;best_epoch=epoch;blend=candidate;best_objective=objective(m);
                }
            }
        }
        auto seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        std::ofstream f(argv[4]);
        if(!f) throw std::runtime_error("Cannot write model");
        f<<std::setprecision(9)<< "{\"version\":1,\"rich\":true,\"gain\":1.0,\"weights\":[";
        for(int n=0;n<Width;n++){if(n)f<<',';f<<'[';for(int i=0;i<Inputs;i++){if(i)f<<',';f<<best[n*Stride+i];}f<<']';}
        f<<"],\"bias\":[";
        for(int n=0;n<Width;n++){if(n)f<<',';f<<best[n*Stride+Inputs];}
        f<<"],\"output\":[";
        for(int n=0;n<Width;n++){if(n)f<<',';f<<best[n*Stride+Inputs+1];}
        f<<"],\"training\":{\"method\":\"CUDA warm-start Huber+Adam, offline Stockfish teacher\",\"positions\":"
         <<train.size()<<",\"selected_epoch\":"<<best_epoch<<",\"blend\":"<<blend<<",\"updates_on_gpu\":"<<step<<"}}\n";
        std::cout<<"DEVICE "<<prop.name<<" train "<<train.size()<<" dev "<<dev.size()<<" gpu_updates "<<step
                 <<" seconds "<<seconds<<" selected_epoch "<<best_epoch<<" blend "<<blend
                 <<" dev_mae "<<baseline.all<<" -> "<<selected.all
                 <<" dev_close_mae "<<baseline.close<<" -> "<<selected.close
                 <<" close_positions "<<baseline.close_count<<"\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}
}
