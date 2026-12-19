extern "C" __global__ void wire(
    const int* spec, const int* turn, const int* blocks, const int* draws, const int* data,
    const int* slices, const int prefix, const int count, long long* result) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    const int* task=spec+6*id;
    const int steps=task[0],period=task[1],cap=task[2],kind=task[3],seed=task[4],mode=task[5];
    const int base=prefix+(mode==0?0:mode==1?2:32);
    int hist[10]={0},carry=0,tail=base,visits=0,fold=0,peak=0;
    long long paid=0,hits=0,generated=0;
    for(int t=0;t<steps;t++){
        const int which=10*blocks[seed*1000+t/10]+t%10;
        const int* chunk=turn+4*which;
        int add=0;
        if((t+1)%period==0){
            int r=draws[seed*1000+visits++];
            int dataset=kind;
            if(kind==6){dataset=(r%2)?0:1;r/=2;}
            int pos=slices[2*dataset]+r%slices[2*dataset+1];
            int a=data[2*pos],b=data[2*pos+1];
            add=(mode==0)?a:(mode==1)?b:(a<b?a:b);
        }
        const int step=chunk[0]+add,n=chunk[1];
        bool cold=!t;
        if(tail+step>cap){
            tail=base+carry;
            ++fold;cold=true;
        }
        paid+=step+3*n+(cold?tail-3:0);
        hits+=(long long)(tail-3)*(n-(int)cold)+chunk[2]+(n-1)*add;
        generated+=chunk[3];
        carry+=step-hist[t%10];hist[t%10]=step;
        tail+=step;
        if(tail>peak)peak=tail;
    }
    long long* out=result+5*id;
    out[0]=paid;out[1]=hits;out[2]=generated;out[3]=fold;out[4]=peak;
}
