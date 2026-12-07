// CPU proof for the K3.5 lane word sets of the fused MoE half-layer. Includes the REAL index header of the kernel.
// Oracle: the engine's own K3.5 format (exl3_dec.cu, Fmt<7>: send / wstart), read bit by bit, MSB first. For every weight of a tile the kernel's extraction
// (wrap + 4 own words -> k35_norm -> k35_words) must give the same 16-bit window. Also: lane sets cover the tile once, every load stays inside the tile and the
// matrix (native layout), and the K3.5 / K7 shapes have the expected sizes.
#include "exl3_moe_fused_idx.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
static long checks = 0;
static void check(bool ok, const char* what) { ++checks; if (!ok) { std::fprintf(stderr, "K3.5 CHECK FAILED: %s\n", what); std::exit(1); } }
// exl3_dec.cu Fmt<KB2 = 7>
static int send(int p) { return (p >> 4) * 56 + ((p & 15) + 1) * 3 + ((p & 15) + 1) / 2; }
static int wstart(int p) { return ((send(p) - 16) % 896 + 896) % 896; }
int main()
{
    constexpr int bits = mf::K35, tw = mf::tw(bits);
    check(tw == 28 && tw * 32 == 16 * 56, "tile words");
    std::mt19937 rng(35);
    for (int trial = 0; trial < 2000; ++trial)
    {
        uint32_t tile[tw];
        for (auto& x : tile) x = trial == 0 ? 0xffffffffu : trial == 1 ? 0u : (uint32_t) rng();
        int cover[tw] = {0};
        for (int g8 = 0; g8 < 8; ++g8)
        {
            const long own = mf::own_i(bits, g8, 0, 0), wrap = mf::wrp_i(bits, g8, 0, 0);
            check(own >= 0 && own + 4 <= tw && wrap >= 0 && wrap < tw, "lane load bounds");
            check(wrap == (own + tw - 1) % tw, "wrap word is the word before the own words");
            uint32_t w[5] = { tile[wrap], tile[own], tile[own + 1], tile[own + 2], tile[own + 3] };
            uint32_t u[4];
            for (int k = 0; k < 4; ++k) u[k] = mf::k35_norm(w[k], w[k + 1], mf::k35_shift(g8));
            // words the lane set's 112 bits start in: own words from floor(112 g8 / 32) up to the next set's
            for (int i = own; i < (g8 < 7 ? mf::own_off(bits, g8 + 1) : tw); ++i) cover[i]++;
            for (int t = 0; t < 4; ++t)
            {
                unsigned v[8];
                mf::k35_words(u, t, v);
                for (int n = 0; n < 8; ++n)
                {
                    const int p = 8 * (4 * g8 + t) + n;       // weight index in the tile, same order as every integer K
                    unsigned ref = 0;
                    for (int k = 0; k < 16; ++k) { const int b = (wstart(p) + k) % (tw * 32); ref = (ref << 1) | ((tile[b / 32] >> (31 - b % 32)) & 1u); }
                    check(v[n] == ref, "window of weight p equals the engine format");
                }
            }
        }
        for (int i = 0; i < tw; ++i) check(cover[i] == 1, "lane sets cover the tile once");
    }
    using DM = mf::Dm<mf::QwenK35S7>;
    check(DM::EXPERT_U32 == 3L * 160 * 40 * 28 && DM::SHARED_U32 == 3L * 160 * 40 * 56, "matrix sizes");
    check(DM::GU_GRP == DM::KSG * 56 && DM::DN_GRP == DM::KSD * 56, "group words");
    for (int pr = 0; pr < 2; ++pr)
    {
        const int ks = pr ? 40 : 160, nt = pr ? 160 : 40;
        const long size = mf::mat_words(bits, ks, nt);
        check(size == (long) ks * nt * 56 / 2, "size in u32 words equals the int16 trellis [ks, nt, 56]");
        for (int tile = 0; tile < nt; ++tile) for (int s = 0; s < ks; ++s) for (int g8 = 0; g8 < 8; ++g8)
        {
            const long base = mf::tile_off(true, bits, ks, nt, tile), ss = mf::tile_ss(true, bits, nt);
            const long own = base + mf::own_i(bits, g8, s, ss), wrap = base + mf::wrp_i(bits, g8, s, ss);
            check(own >= 0 && own + 4 <= size && wrap >= 0 && wrap < size, "matrix load bounds");
        }
    }
    // the integer widths keep their old sizes and offsets
    for (int b = 2; b <= 8; ++b)
    {
        check(mf::tw(b) == 8 * b, "integer tile words");
        for (int g8 = 0; g8 < 8; ++g8) check(mf::own_i(b, g8, 0, 0) == b * g8 && mf::wrp_i(b, g8, 0, 0) == (g8 ? b * g8 - 1 : 8 * b - 1), "integer offsets");
    }
    std::printf("K3.5 CHECK OK (%ld checks)\n", checks);
}
