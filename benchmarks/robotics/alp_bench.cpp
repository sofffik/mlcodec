// ALP / ALP-RD (reference code, github.com/cwida/ALP) on one raw float file: compressed bytes, exact check, speed.
//   alp_bench f32|f64 CHANNELS FILE [ROUNDS]      FILE = channel-major values, equal channel lengths
// Every channel is a column of its own: row groups of 100 vectors of 1,024 values; the scheme (ALP or ALP-RD) is chosen
// per row group by the reference sampler. The last vector of a channel is padded with its last value, and the
// padding is charged in proportion (bits of the vector x real values / 1024), which favours ALP slightly.
// Counted: packed integers, 16-bit positions + values of exceptions, 1024-vector headers (bit width, exponent,
// factor, exception count, frame base) and the row-group dictionary.
#include "alp.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
template <class PT> struct Vec {
	using UT = typename alp::inner_t<PT>::ut; using ST = typename alp::inner_t<PT>::st;
	alignas(64) UT packed[1024]; alignas(64) uint16_t left[1024];
	PT exc[1024]; uint16_t rdexc[1024], pos[1024], n_exc; uint8_t fac, exp, bw; ST base; bool rd; size_t group;
};
template <class PT> int run(size_t ch, const char* file, int rounds) {
	using UT = typename alp::inner_t<PT>::ut; using ST = typename alp::inner_t<PT>::st;
	std::ifstream f(file, std::ios::binary); std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
	size_t n = b.size() / sizeof(PT) / ch, pad = (n + 1023) / 1024 * 1024; std::vector<PT> x(pad * ch);
	for (size_t c = 0; c < ch; c++) { memcpy(&x[c * pad], b.data() + c * n * sizeof(PT), n * sizeof(PT)); for (size_t i = n; i < pad; i++) x[c * pad + i] = x[c * pad + n - 1]; }
	double bits = 0, te = 1e9, td = 1e9; std::vector<PT> y(x.size()); size_t rds = 0, groups = 0;
	for (int r = 0; r < rounds; r++) {
		std::vector<Vec<PT>> v(x.size() / 1024); std::vector<alp::state<PT>> st; bits = 0; rds = groups = 0;
		static PT smp[alp::config::ROWGROUP_SIZE]; alignas(64) ST enc[1024]; alignas(64) UT right[1024]; alignas(64) uint16_t left[1024];
		auto t0 = std::chrono::steady_clock::now(); size_t k = 0;
		for (size_t c = 0; c < ch; c++) for (size_t g = 0; g < pad; g += alp::config::ROWGROUP_SIZE) {
			alp::state<PT> s; const PT* col = &x[c * pad]; alp::encoder<PT>::init(col, g, pad, smp, s);
			if (s.scheme == alp::Scheme::ALP_RD) { alp::rd_encoder<PT>::init(col, g, pad, smp, s); rds++; bits += 16.0 * s.actual_dictionary_size + 16; }
			groups++;
			for (size_t i = g; i < std::min(pad, g + alp::config::ROWGROUP_SIZE); i += 1024) {
				auto& q = v[k++]; double vb; q.group = st.size(); q.rd = s.scheme == alp::Scheme::ALP_RD;
				if (q.rd) {
					alp::rd_encoder<PT>::encode(col + i, q.rdexc, q.pos, &q.n_exc, right, left, s);
					ffor::ffor(right, q.packed, s.right_bit_width, &s.right_for_base); ffor::ffor(left, q.left, s.left_bit_width, &s.left_for_base);
					vb = 1024.0 * (s.right_bit_width + s.left_bit_width) + q.n_exc * 32.0 + 16;
				} else {
					alp::encoder<PT>::encode(col + i, q.exc, q.pos, &q.n_exc, enc, s); q.fac = s.fac; q.exp = s.exp;
					alp::encoder<PT>::analyze_ffor(enc, q.bw, &q.base); ffor::ffor(enc, reinterpret_cast<ST*>(q.packed), q.bw, &q.base);
					vb = 1024.0 * q.bw + q.n_exc * (16.0 + 8 * sizeof(PT)) + 16 + 24 + 8 * sizeof(PT);
				}
				bits += vb * std::min<size_t>(1024, n - i) / 1024;
			}
			st.push_back(s);
		}
		te = std::min(te, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
		t0 = std::chrono::steady_clock::now();
		for (size_t i = 0; i < v.size(); i++) {
			auto& q = v[i]; auto& s = st[q.group]; PT* o = &y[i * 1024];
			if (q.rd) { unffor::unffor(q.packed, right, s.right_bit_width, &s.right_for_base); unffor::unffor(q.left, left, s.left_bit_width, &s.left_for_base);
				alp::rd_encoder<PT>::decode(o, right, left, q.rdexc, q.pos, &q.n_exc, s); }
			else { unffor::unffor(reinterpret_cast<const ST*>(q.packed), enc, q.bw, &q.base); alp::decoder<PT>::decode(enc, q.fac, q.exp, o); alp::decoder<PT>::patch_exceptions(o, q.exc, q.pos, &q.n_exc); }
		}
		td = std::min(td, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
	}
	bool ok = memcmp(x.data(), y.data(), x.size() * sizeof(PT)) == 0; double raw = double(n * ch * sizeof(PT));
	printf("{\"bytes\": %.0f, \"exact\": %s, \"encode_MBps\": %.1f, \"decode_MBps\": %.1f, \"rowgroups\": %zu, \"rowgroups_rd\": %zu}\n", bits / 8, ok ? "true" : "false", raw / te / 1e6, raw / td / 1e6, groups, rds);
	return ok ? 0 : 1;
}
int main(int a, char** v) { size_t ch = atol(v[2]); int r = a > 4 ? atoi(v[4]) : 5; return strcmp(v[1], "f32") ? run<double>(ch, v[3], r) : run<float>(ch, v[3], r); }
