// Control decisions use only a previous clear, prior question signals, and configured costs.
// The fallback ceiling is independent of the current request. A block growth bound of
// 12,000 input tokens is checked against every tape before this kernel is run.
LOCAL int limiter(const int* p,const int* meta,int j,int seen_resets,int ambiguous,
                  int growth,int covered,int boundary,int base,int* using_lower){
    int n=mn(j-1,p[8]);
    int cap=p[1];
    if(n>0 && seen_resets>0){
        if(p[5]==1){
            if(100*seen_resets>=n)cap=p[2];
        }else if(p[5]>=2){
            // With R observable interruptions per block and d tokens added per block,
            // the leading variable charge is (B+F)*d/x + R*x/2 for size increment x.
            int d=mx(1,growth/(j-1));
            int old=(j*4*meta[1]+39)/40;
            bool wide=ambiguous>0 && 100*ambiguous>=p[7]*n;
            int b=base+(wide?old+meta[3]:0)+d*p[3];
            double x2=2.0*(b+meta[4])*d*n/seen_resets;
            int x=(int)(sqrt(x2)*p[6]/100.0);
            cap=mn(p[1],mx(p[2],b+x));
            if(wide && p[5]==3)cap=p[1];
        }
    }
    // Reserve enough room for the entire old ledger even on the first unknown ID.
    int liability=(!covered && boundary)?(boundary*4*meta[1]+39)/40+meta[3]:0;
    cap=mn(cap,260000-liability);
    *using_lower=cap<p[1];
    return cap;
}
