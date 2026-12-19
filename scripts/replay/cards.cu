// V5: identical cut points, four immutable records per ten turns.
// The archive is exact, records either already visible or appended at lookup time.
// Fully resolved structured keys and detectable unknowns only.
#ifdef __CUDACC__
#define INL __device__ __forceinline__
#else
#define INL static inline
#endif
typedef long long T;
INL void run_cards(int ix,const int* opts,const int* a,const int* src,
                   const int* rates,const int* tasks,int s,int n,int k,T* dest){
    const int w=ix%s;
    const int* p=opts+(ix/s)*2;
    const int* rate=rates+w*3;
    const int* b=src+w*n*14;
    T* y=dest+ix*19;
    const int width=p[0],fee=p[1],unit=rate[1];
    int cur=a[1],peak=a[7],shadow=cur,bound=0,left=0,paid=0,labels=0;
    unsigned int seen[125]={0};
    T gross=T(a[2])+a[3],fresh=a[2],output=a[4],calls=a[5],tools=a[6],folds=0;
    T cold=a[8],pre=0,fetch=0,newrows=0,fallback=0,added=0,old=0,above=0,signals=0,exposed=0;
    for(int j=1;j<n;j++){
        const int* e=b+j*14;
        const int* q=tasks+(w*n+j)*(1+4*k);
        bool fold=j>2 && shadow>=240000;
        if(fold){
            ++folds; bound=(j-2)*4;
            cur=a[0]+b[(j-1)*14+5]-b[(j-3)*14+5];
            shadow=cur+bound*unit;left=bound;paid=0;labels=0;
            for(int z=0;z<125;z++)seen[z]=0;
            if(!width){cur=shadow;pre+=bound*unit;paid=bound;left=0;}
        }
        const bool clear=fold||q[0];
        if(cur<1027){y[0]=-1;return;}
        gross+=T(cur)*e[3]+e[1];
        fresh+=T(e[0])+3*e[3];
        if(clear){fresh+=cur-3;++cold;}
        int added_now=0;
        for(int i=0;i<k;i++){
            const int* x=q+1+4*i;
            old+=int(x[0]<bound||x[1]<bound);
            if(!left)continue;
            int count=0;
            if(x[2]){count=left;++fallback;}
            else{
                for(int r=0;r<2;r++){
                    int id=x[r];
                    if(id>=bound)continue;
                    int bucket=id/width;
                    unsigned int mask=1u<<(bucket&31);
                    if(seen[bucket>>5]&mask)continue;
                    seen[bucket>>5]|=mask;
                    count+=width;
                }
                if(count){++signals;exposed+=count;}
            }
            if(count){
                ++fetch;newrows+=count;left-=count;paid+=count;
                const int charge=count*unit+fee;
                labels+=fee;added_now+=charge;
                gross+=T(charge)*x[3];fresh+=charge;
            }
        }
        cur+=e[0]+added_now;shadow+=e[0];added+=added_now;
        if(paid+left!=bound||left<0||shadow+labels-cur!=left*unit){y[0]=-2;return;}
        above+=cur>shadow;
        peak=cur>peak?cur:peak;
        output+=e[2];calls+=e[3];tools+=e[4];
    }
    T decay=((gross-fresh-a[3])*rate[0])/1000000;
    y[0]=fresh+decay;y[1]=gross-fresh-decay;y[2]=output;y[3]=calls;y[4]=tools;
    y[5]=folds;y[6]=peak;y[7]=cur;y[8]=pre;y[9]=cold;y[10]=fetch;y[11]=newrows;
    y[12]=fallback;y[13]=added;y[14]=folds*rate[2];y[15]=old;y[16]=above;y[17]=signals;y[18]=exposed;
}
#ifdef __CUDACC__
extern "C" __global__ void cards(const int* pol,const int* a,const int* src,const int* rates,
    const int* tasks,int np,int s,int n,int k,T* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<np*s)run_cards(i,pol,a,src,rates,tasks,s,n,k,out);
}
#else
extern "C" void cpu(const int* pol,const int* a,const int* src,const int* rates,
    const int* tasks,int np,int s,int n,int k,T* out){
    for(int i=0;i<np*s;i++)run_cards(i,pol,a,src,rates,tasks,s,n,k,out);
}
#endif
