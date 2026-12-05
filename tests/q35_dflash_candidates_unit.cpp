#include "flash/dflash_q35_candidates.h"
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
using namespace q35_dflash;
static int cases=0;
static void check(bool ok) { if(!ok) {std::fputs("candidate test failed\n",stderr);std::exit(1);} }
template<class F> static void rejects(F fn) { bool bad=false; try {fn();} catch (const std::exception&) {bad=true;} check(bad); ++cases; }
static float bits(int id) {return std::bit_cast<float>(std::int32_t(id));}
int main() {
    std::mt19937 rng(1234);
    for(int nr=1;nr<=2;++nr) for(int rep=0;rep<100;++rep) {
        constexpr int V=128,R=7,K=64,G=16;
        std::vector<int> perm(V);std::iota(perm.begin(),perm.end(),0);std::shuffle(perm.begin(),perm.end(),rng);
        std::vector<std::vector<int>> maps(nr);
        for(int j=0;j<V;++j) maps[j%nr].push_back(perm[j]);
        validate_candidate_partition(maps,V);
        std::vector<std::vector<float>> ranks(nr,std::vector<float>(R*K*2));
        std::vector<std::vector<float>> scores(R,std::vector<float>(V));
        for(int r=0;r<R;++r) for(auto& x:scores[r]) x=float(rng()%13); // ties deliberately common
        for(int q=0;q<nr;++q) for(int r=0;r<R;++r) {
            std::vector<int> local(maps[q].size());std::iota(local.begin(),local.end(),0);
            std::sort(local.begin(),local.end(),[&](int a,int b){int x=maps[q][a],y=maps[q][b];return scores[r][x]>scores[r][y]||(scores[r][x]==scores[r][y]&&x<y);});
            for(int k=0;k<K;++k) {int l=local[k];ranks[q][(r*K+k)*2]=scores[r][maps[q][l]];ranks[q][(r*K+k)*2+1]=bits(l);}
        }
        auto out=merge_rank_candidates(ranks,maps,R,K,G,V);
        for(int r=0;r<R;++r) {
            std::vector<int> oracle(V);std::iota(oracle.begin(),oracle.end(),0);
            std::sort(oracle.begin(),oracle.end(),[&](int a,int b){return scores[r][a]>scores[r][b]||(scores[r][a]==scores[r][b]&&a<b);});
            for(int j=0;j<G;++j) {check(std::bit_cast<std::int32_t>(out[(r*G+j)*2+1])==oracle[j]);check(out[(r*G+j)*2]==scores[r][oracle[j]]);}
        }
        ++cases;
    }
    rejects([]{validate_candidate_partition({{0,1},{1,3}},4);});
    rejects([]{validate_candidate_partition({{0},{2}},3);});
    rejects([]{validate_candidate_partition({{0,2}},2);});
    rejects([]{validate_candidate_partition({{}},1);});
    const std::vector<std::vector<int>> map={{1,0},{3,2}};
    const std::vector<std::vector<float>> good={{3,bits(0),2,bits(1)},{4,bits(1),1,bits(0)}};
    auto out=merge_rank_candidates(good,map,1,2,2,4);
    check(std::bit_cast<std::int32_t>(out[1])==2 && std::bit_cast<std::int32_t>(out[3])==1);++cases;
    auto bad=good;bad[0][1]=bits(9);rejects([&]{merge_rank_candidates(bad,map,1,2,2,4);});
    bad=good;bad[0][0]=std::numeric_limits<float>::quiet_NaN();rejects([&]{merge_rank_candidates(bad,map,1,2,2,4);});
    bad=good;bad[0][3]=bad[0][1];rejects([&]{merge_rank_candidates(bad,map,1,2,2,4);});
    bad=good;bad[0].pop_back();rejects([&]{merge_rank_candidates(bad,map,1,2,2,4);});
    bad=good;bad[0][0]=-std::numeric_limits<float>::max();bad[0][1]=bits(-1);out=merge_rank_candidates(bad,map,1,2,2,4);check(std::bit_cast<std::int32_t>(out[1])==2 && std::bit_cast<std::int32_t>(out[3])==0);++cases;
    bad[0][2]=-std::numeric_limits<float>::infinity();bad[1][0]=-std::numeric_limits<float>::max();rejects([&]{merge_rank_candidates(bad,map,1,2,2,4);});
    std::printf("Q35 candidate merge: %d cases passed\n",cases);
}
