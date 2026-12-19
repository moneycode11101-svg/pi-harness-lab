// V4. The reference and the delayed schedule have identical accounting boundaries.
// Instructions fixed for the whole run. Charge typed archive page once, at first use.
#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#define INLINE static inline
#endif
typedef long long L;
INLINE int top(int x,int y){return x>y?x:y;}
INLINE int low(int x,int y){return x<y?x:y;}
INLINE int volume(int n,int rate){return (n*rate+9)/10;}
INLINE void simulate(int index,const int* opts,const int* st,const int* src,const int* meta,
                     const int* task,int s,int n,L* dest){
    int who=index/s,world=index%s;
    const int* p=opts+who*5;
    const int* a=st;
    const int* b=src+world*n*14;
    const int* q=task+world*n*6;
    const int* m=meta+world*5;
    int ctx=a[1],peak=a[7],shadow=a[1],bound=0,paid=0,left=0,carry=0;
    L gross=L(a[2])+a[3],fresh=a[2],outputs=a[4],calls=a[5],tools=a[6],cuts=0;
    L upfront=0,cold=a[8],loads=0,pages=0,wide=0,cost=0,oldrefs=0,over=0;
    unsigned int loaded[32]={0};
    int ambiguous=0;
    for(int j=1;j<n;j++){
        const int* e=b+j*14;
        const int* ask=q+j*6;
        // No new question visible above the cut decision.
        bool fold=j>2 && shadow>=240000;
        if(fold){
            ++cuts;bound=j-2;
            int recent=b[(j-1)*14+5]-b[(bound-1)*14+5];
            ctx=a[0]+recent;
            int card=volume(bound,m[1]);
            shadow=ctx+card;
            left=card;paid=0;carry=0;
            for(int t=0;t<32;t++)loaded[t]=0u;
            if(p[0]==0 || (p[3] && ambiguous*100 >= p[3]*(j-1))){
                ctx+=left;upfront+=left;paid=left;left=0;
            }
        }
        int charge=0, before=left;
        int t0=ask[1],t1=ask[3];
        if(t0<bound||t1<bound)++oldrefs;
        if(left>0 && ask[5]){
            charge=left;paid+=left;left=0;++wide;
        }else if(left>0){
            for(int k=0;k<2;k++){
                int id=ask[1+2*k];
                if(id>=bound)continue;
                int ix=id/p[0],word=ix>>5;
                unsigned int mask=1u<<(ix&31);
                if(loaded[word]&mask)continue;
                loaded[word]|=mask;
                int first=ix*p[0],end=low(bound,first+p[0]);
                int debit=volume(end,m[1])-volume(first,m[1]);
                charge+=debit;paid+=debit;left-=debit;++pages;
            }
        }
        if(charge){
            ++loads;
            if(left>0 && p[2]>0 && (paid*100 >= p[2]*(paid+left) || carry+p[1]>p[4])){
                charge+=left;paid+=left;left=0;
            }
            // The fixed-size accounting experiment has p[1]=0. Other runs measure framing sensitivity.
            charge+=p[1];carry+=p[1];
        }
        if(left<0 || before<left || left+paid!=volume(bound,m[1])){dest[index*17]=-1;return;}
        ambiguous+=ask[5];
        bool clear=fold||ask[0];
        gross+=L(ctx)*e[3]+e[1]+charge;
        fresh+=L(e[0])+charge+3*e[3];
        if(clear || ctx<1027){
            fresh+=ctx-3;++cold;
            for(int k=0;k<8;k++){
                int v=ctx+e[6+k];
                if(v>=1027)break;
                fresh+=v-3;++cold;
            }
        }
        ctx+=e[0]+charge;shadow+=e[0];
        if(ctx>shadow+carry){dest[index*17]=-2;return;}
        if(ctx>shadow)++over;
        cost+=charge;peak=top(ctx,peak);
        outputs+=e[2];calls+=e[3];tools+=e[4];
    }
    L move=((gross-fresh-a[3])*m[0])/1000000;
    L* r=dest+index*17;
    r[0]=fresh+move;r[1]=gross-fresh-move;r[2]=outputs;r[3]=calls;r[4]=tools;r[5]=cuts;
    r[6]=peak;r[7]=ctx;r[8]=upfront;r[9]=cold;r[10]=loads;r[11]=pages;r[12]=wide;
    r[13]=cost;r[14]=cuts*m[4];r[15]=oldrefs;r[16]=over;
}
#ifdef __CUDACC__
extern "C" __global__ void pages(const int* p,const int* a,const int* ev,const int* m,const int* w,int count,int s,int n,L* out){
    int ix=blockIdx.x*blockDim.x+threadIdx.x;
    if(ix<count*s)simulate(ix,p,a,ev,m,w,s,n,out);
}
#else
extern "C" void pages_cpu(const int* p,const int* a,const int* ev,const int* m,const int* w,int count,int s,int n,L* out){
    for(int ix=0;ix<count*s;ix++)simulate(ix,p,a,ev,m,w,s,n,out);
}
#endif
