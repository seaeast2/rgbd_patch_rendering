// Pixel lists are sorted by the original double-precision (z,tie) outside
// this kernel. Costs are integer RGB sums; a hole costs 3 * lambda.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>
using namespace std;
using I = int32_t;
using L = int64_t;
using Clock = chrono::steady_clock;

extern "C" int sweep(I np, I no, I nc, I blocks, I hole, I reverse,
    const I* offsets, const I* obs, const I* point, const I* error,
    const I* reach, const I* pixels, const I* firstAction, const I* start,
    const I* cell, const I* option, I* chosen, I* winner, L* trace,
    L (*audit)(I*)) {
    vector<char> active(no,0), marked(np,0);
    vector<I> loss(np), touched;
    for (int i=0; i<nc; ++i) if(chosen[i]>=0) active[chosen[i]]=1;
    auto score = [&](I p, bool write) {
        I w=-1, value=hole;
        for(I i=offsets[p];i<offsets[p+1];++i) if(active[obs[i]]) {
            w=point[i]; value=error[i]; break;
        }
        if(write) { winner[p]=w; loss[p]=value; }
        return value;
    };
    L cost=0;
    for(I p=0;p<np;++p) {
        winner[p]=-1;
        if(offsets[p]!=offsets[p+1]) cost+=score(p,true);
    }
    trace[0]=cost;
    if(audit && audit(chosen)!=cost) return -1;
    auto touch = [&](I o) {
        if(o<0) return;
        for(I i=reach[o];i<reach[o+1];++i) {
            I p=pixels[i];
            if(!marked[p]) {marked[p]=1; touched.push_back(p);}
        }
    };
    auto trial = [&](I a,bool commit) -> L {
        for(I i=start[a];i<start[a+1];++i) {
            I old=chosen[cell[i]], next=option[i];
            if(old==next) continue;
            touch(old); touch(next);
            if(old>=0) active[old]=0;
            if(next>=0) active[next]=1;
        }
        L delta=0;
        for(I p:touched) {
            I before=loss[p];
            delta+=score(p,commit)-before;
            marked[p]=0;
        }
        touched.clear();
        for(I i=start[a];i<start[a+1];++i) {
            I old=chosen[cell[i]], next=option[i];
            if(commit) chosen[cell[i]]=next;
            else {
                if(next>=0) active[next]=0;
                if(old>=0) active[old]=1;
            }
        }
        return delta;
    };
    for(I pass=0;pass<5;++pass) {
        auto begin=Clock::now();
        I changed=0;
        for(I j=0;j<blocks;++j) {
            I b=reverse?blocks-1-j:j;
            if(firstAction[b+1]-firstAction[b]<2) continue;
            I best=-1;
            L diff=0;
            for(I a=firstAction[b]; a<firstAction[b+1]; ++a) {
                L value=trial(a,false);
                if(audit) {
                    vector<I> copy(chosen,chosen+nc);
                    for(I i=start[a];i<start[a+1];++i) copy[cell[i]]=option[i];
                    if(audit(copy.data())!=cost+value) return -2;
                }
                if(value<diff) { best=a; diff=value; }
            }
            if(best>=0) {
                if(trial(best,true)!=diff) return -3;
                cost+=diff; ++changed;
            }
        }
        trace[3*pass+1]=cost;
        trace[3*pass+2]=changed;
        trace[3*pass+3]=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-begin).count();
        if(!changed) return pass+1;
    }
    return 5;
}
