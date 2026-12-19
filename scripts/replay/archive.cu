// Cost-only accounting. One thread handles one (policy, world). No future references.
#ifdef __CUDACC__
#define LOCAL __device__ __forceinline__
#else
#define LOCAL static inline
#endif
typedef long long I;
LOCAL int mn(int a,int b){return a<b?a:b;}
LOCAL int mx(int a,int b){return a>b?a:b;}
LOCAL void trace(int idx,const int* policies,const int* start,const int* src,const int* meta,
                 const int* task,int worlds,int blocks,I* ans){
    const int a=idx/worlds,w=idx%worlds;
    const int* p=policies+a*5;
    const int* s=start+p[0]*9;
    const int* b=src+(p[0]*worlds+w)*blocks*14;
    const int* q=task+w*blocks*6;
    const int* m=meta+w*5;
    // policy fields arm, normal limit, lower limit after previous resets, raw tail, type.
    // environment fields missed cache ppm, price/40, per row, envelope, residual per fold.
    int base=s[0],ctx=s[1],peak=s[7],covered=0,bound=0,interruptions=0;
    I input=I(s[2])+s[3],fresh=s[2],output=s[4],calls=s[5],tools=s[6],folds=0;
    I loaded=0,lookups=0,fallbacks=0,mem=0,extra=0,cold=s[8],seen=0,boost=0;
    for(int j=1;j<blocks;j++){
        const int* e=b+14*j;
        const int* now=q+6*j;
        // Only past interruptions have been observed. A reset in the current step is not visible yet.
        bool lower=interruptions>0 && interruptions*100>=j;
        int limit=lower?p[2]:p[1];
        bool fold=ctx>=limit && j>p[3];
        if(fold){
            ++folds;
            if(lower && p[2]<p[1])++boost;
            bound=j-p[3];
            int recent=b[(j-1)*14+5]-b[(bound-1)*14+5];
            covered=(p[4]==0 ? bound:0);
            int cards=(covered*4*m[1]+39)/40;
            mem+=cards;
            ctx=base+recent+cards;
        }
        int reset=now[0]||fold;
        interruptions+=now[0];
        // History request is the final call. Add only evidence visible at that request.
        int charge=0;
        if(bound && !covered){
            if(now[5]){ // The query cannot be mapped to an exact ID; send the old archive once.
                covered=bound;
                charge=(covered*4*m[1]+39)/40+m[3];
                ++fallbacks;
            }else{
                int same=now[1]==now[3]&&now[2]==now[4];
                int old=(now[1]<bound)+(!same && now[3]<bound);
                int distinct=2-same+(now[1]!=j||now[2]!=0?((now[3]!=j||now[4]!=0)?1:0):0);
                int items=p[4]==1?old:(p[4]==2 && !old?0:distinct);
                if(items){
                    loaded+=items;
                    ++lookups;
                    charge=m[3]+items*m[2];
                }
            }
        }
        if(now[1]<bound || now[3]<bound)++seen;
        int g=e[0]+charge;
        input+=I(ctx)*e[3]+e[1]+charge;
        fresh+=I(g)+3*e[3];
        if(reset||ctx<1027){
            fresh+=ctx-3;
            ++cold;
            for(int z=0;z<8;z++){
                int before=ctx+e[6+z];
                if(before>=1027)break;
                fresh+=before-3;++cold;
            }
        }
        extra+=charge;ctx+=g;peak=mx(peak,ctx);
        output+=e[2];calls+=e[3];tools+=e[4];
    }
    I moved=((input-fresh-s[3])*m[0])/1000000;
    I* out=ans+idx*17;
    out[0]=fresh+moved;out[1]=input-fresh-moved;out[2]=output;out[3]=calls;out[4]=tools;
    out[5]=folds;out[6]=peak;out[7]=ctx;out[8]=mem;out[9]=cold;out[10]=lookups;out[11]=loaded;
    out[12]=fallbacks;out[13]=extra;out[14]=folds*m[4];out[15]=seen;out[16]=boost;
}
#ifdef __CUDACC__
extern "C" __global__ void archive(const int* p,const int* s,const int* src,const int* meta,
                         const int* task,int count,int worlds,int blocks,I* ans){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<count*worlds)trace(idx,p,s,src,meta,task,worlds,blocks,ans);
}
#else
extern "C" void archive_cpu(const int* p,const int* s,const int* src,const int* meta,
                         const int* task,int count,int worlds,int blocks,I* ans){
    for(int idx=0;idx<count*worlds;idx++)trace(idx,p,s,src,meta,task,worlds,blocks,ans);
}
#endif
