#include "flash/dflash_q35_precision.h"
#include <cstdio>
#include <cstdlib>
#include <utility>
using namespace q35_dflash;
static int cases=0;
static void check(bool ok) { if(!ok) {std::fputs("precision test failed\n",stderr);std::exit(1);} ++cases; }
int main() {
    check(parse_precision("bf16")==Precision::bf16);
    check(parse_precision("int8")==Precision::int8);
    check(std::string_view(precision_name(Precision::bf16))=="bf16");
    check(std::string_view(precision_name(Precision::int8))=="int8");
    for(auto name:{"", "INT8", "fp16", "int4", "auto"}) {
        bool failed=false; try{parse_precision(name);}catch(const std::invalid_argument&){failed=true;}
        check(failed);
    }
    // Derive each payload independently from the checkpoint tensor schema.
    constexpr int H=2048,I=6144,K=256,G=512,V=248320,R=256;
    constexpr std::pair<int,int> matrices[]={{H,H},{K,H},{K,H},{H,H},{I,H},{I,H},{H,I}};
    std::size_t dense=std::size_t(H)*5*H;
    for(auto [n,k]:matrices) {check(n%16==0 && k%128==0);dense+=5*std::size_t(n)*k;}
    const std::size_t fixed=2*H+std::size_t(R)*H+2*std::size_t(V)*R+
        5*(2*H+2*128+2*std::size_t(2)*2*H+2*std::size_t(G)*H);
    check(dense==kInt8Elements);
    check(2*(dense+fixed)==expected_weight_bytes(Precision::bf16));
    check(dense+2*(dense/128)+2*fixed==expected_weight_bytes(Precision::int8));
    check(expected_weight_bytes(Precision::bf16)-expected_weight_bytes(Precision::int8)==252887040);
    std::printf("Q35 precision accounting: %d cases passed\n",cases);
}
