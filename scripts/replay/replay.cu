// An integer execution trace replay. No external dependency for the CPU path.
// A launch scores a population across matched scenario tapes. One lane per evaluation.
#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#define INLINE static inline
#endif
typedef long long I64;
INLINE int smaller(int a,int b){return a<b?a:b;}
INLINE int larger(int a,int b){return a>b?a:b;}
INLINE void run_one(const int* p, const int* init, const int* ev,
                    const int* world, int blocks, int ppm, I64* r) {
    const int base=init[0];
    int ctx=init[1], largest=init[7], cold=init[8];
    I64 input=I64(init[2])+init[3], fresh=init[2], output=init[4], requests=init[5], tools=init[6];
    int old=0, folds=0, failed=0, absent=0;
    I64 summary=0;
    for(int j=1;j<blocks;++j){
        const int* e=ev+14*j;
        const int* w=world+5*j;
        bool reset=w[0]!=0;
        if(ctx>=p[1] && j>p[2]){
            ++folds;
            reset=true;
            old=larger(0,j-p[2]);
            // Prefix sums include the growth of blocks 1..j-1. Block 0 is separate.
            int tail=ev[14*(j-1)+5]-(old ? ev[14*(old-1)+5] : 0);
            if(!old)tail+=init[1]-base;
            int total=0;
            for(int t=0;t<4;++t)total+=smaller(old,p[3]+p[4+t]);
            int mem=(total*p[8]+39)/40;
            ctx=base+tail+mem;
            summary+=mem;
        }
        // Only the evaluator accesses dependency labels. The policy never gets future references.
        int missing=0;
        for(int k=0;k<2;k++) {
            int t=w[1+2*k],kind=w[2+2*k];
            missing+=int(t>=p[3] && t<old-p[4+kind]);
        }
        failed+=int(missing!=0);absent+=missing;
        input+=I64(ctx)*e[3]+e[1];
        fresh+=I64(e[0])+3*e[3];
        if(reset||ctx<1027){
            fresh+=ctx-3;
            for(int k=0;k<8;++k){
                int before=ctx+e[6+k];
                if(before>=1027)break;
                fresh+=before-3;
            }
        }
        ctx+=e[0]; largest=larger(largest,ctx);
        requests+=e[3];tools+=e[4];output+=e[2];
        if(reset||ctx-e[0]<1027){
            ++cold;
            for(int k=0;k<8;++k){
                if(ctx-e[0]+e[6+k]>=1027)break;
                ++cold;
            }
        }
    }
    I64 shifted=((input-fresh-init[3])*ppm)/1000000;
    fresh+=shifted;
    r[0]=fresh;r[1]=input-fresh;r[2]=output;r[3]=requests;r[4]=tools;r[5]=folds;
    r[6]=failed;r[7]=absent;r[8]=largest;r[9]=ctx;r[10]=summary;r[11]=cold;
}
INLINE void run_index(int i,const int* p,const int* a,const int* tape,const int* context,
                      const int* ppm,int s,int b,I64* out){
    int k=i/s,t=i-k*s;
    const int* cfg=p+k*9;
    int arm=cfg[0];
    run_one(cfg,a+arm*9,tape+(arm*s+t)*b*14,context+t*b*5,b,ppm[t],out+i*12);
}
#ifdef __CUDACC__
extern "C" __global__ void replay(const int* p,const int* a,const int* tape,const int* context,
                       const int* ppm,int n,int s,int b,I64* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n*s)run_index(i,p,a,tape,context,ppm,s,b,out);
}
#else
extern "C" void serial(const int* p,const int* a,const int* tape,const int* context,
                       const int* ppm,int n,int s,int b,I64* out){
    for(int i=0;i<n*s;++i)run_index(i,p,a,tape,context,ppm,s,b,out);
}
#endif
