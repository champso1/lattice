#pragma once

#include <cmath>
#include <vector>
#include <random>
#include <complex>
#include <array>
#include <ranges>
#include <print>
#include <iostream>
#include <sstream>
#include <iterator>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <execution>
#include <type_traits>
#include <utility>

#include <Eigen/Eigen>

namespace lattice
{
	namespace
	{
		inline constexpr size_t N = 20; // lattice size
		inline constexpr double a = 1.0/2.0; // lattice spacing
		inline constexpr double eps = 1.4; // acceptance parameter
		inline constexpr size_t N_cor = 50; // number of iterations between measuring
		inline constexpr size_t N_cf = 100; // number of configurations/paths
		inline constexpr size_t N_bootstrap = 100; // number of bootstrap configurations
		inline constexpr double m = 1.0;
		inline constexpr double w0 = 1.0;
		inline constexpr double c = 2.05;
		
		inline constexpr char const* ANSI_COLOR_RED =         "\x1b[31m";
		inline constexpr char const* ANSI_COLOR_GREEN =       "\x1b[32m";
		inline constexpr char const* ANSI_COLOR_YELLOW =      "\x1b[33m";
		inline constexpr char const* ANSI_COLOR_BLUE =        "\x1b[34m";
		inline constexpr char const* ANSI_COLOR_MAGENTA =     "\x1b[35m";
		inline constexpr char const* ANSI_COLOR_CYAN =        "\x1b[36m";
		inline constexpr char const* ANSI_COLOR_RESET =       "\x1b[0m";
		inline constexpr char const* ANSI_LINEFEED_CLEAR =    "\033[2K";
		inline constexpr std::string_view loading_block("█");
	}

	using dvec = std::vector<double>;
	using dvec2 = std::vector<dvec>;
	using cd   = std::complex<double>;
	using Mat3 = Eigen::Matrix3cd;
	using Mat3vec = std::vector<Eigen::Matrix3cd>;
	using Mat3vec2 = std::vector<Mat3vec>;
	
	template <typename T, size_t... N>
	inline constexpr T _power_impl(T in, std::integer_sequence<size_t,N...>)
	{
		return (((void)N, in) * ...);
	}

	template <size_t N, typename T>
	inline constexpr T power(T in)
	{
		if constexpr (N == 0)
			return T(1);
		else if constexpr (N == 1)
			return in;
		else 
			return _power_impl(in, std::make_integer_sequence<size_t,N>{});
	}

	void log_iterations(size_t val, size_t end, std::string_view name);
	inline void finish_log_iterations()
	{
		std::cout << std::endl << std::flush;
	}


	inline std::mt19937 gen(std::random_device{}());
	
	// generates random double uniformly between min-max
	inline double gen_rand_uniform(double min, double max)
	{
		static std::uniform_real_distribution<> uniform_dist(0.,1.);
		return min + (max-min)*uniform_dist(gen);
	}

	// generates random double between 0-1 normal distribution
	inline double gen_rand_normal()
	{
		static std::normal_distribution<> normal_dist(0.,1.);
		return normal_dist(gen);
	}

	// computes mean of array of values
	double row_mean(dvec const& v);
	// computes std of array of values
	double row_std(dvec const& v);
	// computes the mean over the columns of a 2D array, similar to np.mean(G, axis=0)
	dvec column_mean(dvec2 const& G);
	// computes the standard deviation over the columns of a 2D array, similar to np.std(G, axis=0)
	dvec column_std(dvec2 const& G);
	// computes the dE array from the G_avg array
	// dE is an array of size N-1 since we avoid the endpoint
	dvec compute_dE(dvec const& G_mean);

	
	// propagators
	double compute_G(dvec const& x, int n); // sink/source = x
	double compute_G2(dvec const& x, int n); // sink/source = x^3

	// actions
	double S1(int j, dvec const& x);
	double S2(int j, dvec const& x);
	double S3(int j, dvec const& x);
	double S4(int j, dvec const& x);

	// updates the path x
	template <typename TCallableS>
	void update(dvec& x, TCallableS&& Sfunc);

	// actual algorithm to compute the expectation value of the propagator G
	template <typename TCallableG, typename TCallableS>
	dvec2 MCaverage(TCallableG&& Gfunc, TCallableS&& Sfunc);


	// ==============================
	// gluon stuff
	// ==============================

	namespace
	{
		inline constexpr size_t N_random_matrices = 50;
		inline constexpr double eps_su3 = 0.3;
		
		// give a lattice with 8 points and total size of 2fm, L/a=8 gives a=0.25fm
		// 4d grid of length 8 for the sites
		// each site has two directions for the links (1d can go right or left),
		// but negative is same as positive from "previous" site,
		// so each dimension adds a new positive direction each site has for links
		inline constexpr size_t Lsize = 8;
		inline constexpr size_t N_dim_grid = 4;
		inline constexpr size_t N_dim_dirs = 4;
		inline constexpr size_t grid_size = power<4>(Lsize);
		inline constexpr size_t num_links = power<4>(Lsize)*N_dim_dirs;
		inline constexpr std::array<size_t, N_dim_grid> grid_strides{
			N_dim_dirs*power<3>(Lsize),
			N_dim_dirs*power<2>(Lsize),
			N_dim_dirs*power<1>(Lsize),
			N_dim_dirs};
		
		inline constexpr double beta_mu0 = 5.5;
		inline constexpr size_t N_hits = 10; // number of times to update a link before moving on (not = 1 unlike 1d)
	}

	static_assert(Lsize % 2 == 0, "checkerboard update requires an even lattice size");

	// links are stored as x[link_idx(site_index, mu)], with site_index = ((x*L + y)*L + z)*L + t
	inline constexpr size_t link_idx(size_t site_index, size_t mu) { return site_index*N_dim_dirs + mu; }

	struct Site final
	{
		size_t x{}, y{}, z{}, t{};

		constexpr size_t index() const { return ((x*Lsize + y)*Lsize + z)*Lsize + t; }
		constexpr int to_idx(int mu) const { return static_cast<int>(link_idx(index(), mu)); }
		static constexpr Site from_index(size_t s)
		{
			return Site{s/power<3>(Lsize), (s/power<2>(Lsize))%Lsize, (s/Lsize)%Lsize, s%Lsize};
		}
		constexpr Site plus1(int mu) const
		{
			Site r = *this;
			size_t& c = (mu == 0 ? r.x : mu == 1 ? r.y : mu == 2 ? r.z : r.t);
			c = (c+1)%Lsize;
			return r;
		}
		constexpr Site minus1(int mu) const
		{
			Site r = *this;
			size_t& c = (mu == 0 ? r.x : mu == 1 ? r.y : mu == 2 ? r.z : r.t);
			c = (c+Lsize-1)%Lsize;
			return r;
		}
	};

	// precomputed nearest-neighbour tables (built at compile time):
	// site_up[s][mu] = index of site s + mu-hat, site_dn[s][mu] = index of site s - mu-hat
	using NeighbourTable = std::array<std::array<uint32_t, N_dim_dirs>, grid_size>;
	inline constexpr NeighbourTable make_neighbour_table(bool up)
	{
		NeighbourTable tab{};
		for (size_t s=0; s<grid_size; ++s) {
			Site site = Site::from_index(s);
			for (size_t mu=0; mu<N_dim_dirs; ++mu)
				tab[s][mu] = static_cast<uint32_t>((up ? site.plus1(mu) : site.minus1(mu)).index());
		}
		return tab;
	}
	inline constexpr NeighbourTable site_up = make_neighbour_table(true);
	inline constexpr NeighbourTable site_dn = make_neighbour_table(false);

	// site indices split by parity (x+y+z+t even/odd) for the checkerboard update
	inline constexpr std::array<std::array<uint32_t, grid_size/2>, 2> sites_by_parity = []{
		std::array<std::array<uint32_t, grid_size/2>, 2> res{};
		std::array<size_t, 2> n{0, 0};
		for (size_t s=0; s<grid_size; ++s) {
			Site site = Site::from_index(s);
			size_t p = (site.x + site.y + site.z + site.t) % 2;
			res[p][n[p]++] = static_cast<uint32_t>(s);
		}
		return res;
	}();

	// small, fast, high-quality PRNG (xoshiro256**). Each lattice site gets its own
	// independent stream so the parallel update is thread-safe, and the result for a
	// given seed doesn't depend on the number of threads
	struct Xoshiro256ss final
	{
		using result_type = uint64_t;
		std::array<uint64_t, 4> s{};

		static constexpr result_type min() { return 0; }
		static constexpr result_type max() { return ~uint64_t{0}; }

		explicit Xoshiro256ss(uint64_t seed = 0x9E3779B97F4A7C15ull)
		{
			for (auto& w : s) { // splitmix64 seeding
				uint64_t z = (seed += 0x9E3779B97F4A7C15ull);
				z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
				z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
				w = z ^ (z >> 31);
			}
		}

		result_type operator()()
		{
			const uint64_t result = std::rotl(s[1]*5, 7)*9;
			const uint64_t t = s[1] << 17;
			s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
			s[2] ^= t;
			s[3] = std::rotl(s[3], 45);
			return result;
		}

		// advances the stream by 2^128 steps, used to make non-overlapping per-site streams
		void jump()
		{
			static constexpr std::array<uint64_t, 4> J{
				0x180ec6d33cfd0abaull, 0xd5a61266f0c9392cull, 0xa9582618e03fc9aaull, 0x39abdc4529b1661cull};
			std::array<uint64_t, 4> t{};
			for (uint64_t j : J) {
				for (int b=0; b<64; ++b) {
					if (j & (uint64_t{1} << b))
						for (int k=0; k<4; ++k)
							t[k] ^= s[k];
					(*this)();
				}
			}
			s = t;
		}

		// uniform double in [0,1)
		double uniform() { return static_cast<double>((*this)() >> 11) * 0x1.0p-53; }
		// uniform integer in [0,n)
		size_t bounded(size_t n) { return static_cast<size_t>(uniform()*static_cast<double>(n)); }
	};

	inline std::vector<Xoshiro256ss> make_site_rngs(uint64_t seed)
	{
		std::vector<Xoshiro256ss> rngs;
		rngs.reserve(grid_size);
		Xoshiro256ss r(seed);
		for (size_t s=0; s<grid_size; ++s) {
			rngs.push_back(r);
			r.jump();
		}
		return rngs;
	}
	inline std::vector<Xoshiro256ss> site_rngs = make_site_rngs(gen());
	inline void seed_site_rngs(uint64_t seed) { site_rngs = make_site_rngs(seed); }

	// returns the 8 gell-mann matrices (SU(3) algebra)
	constexpr std::array<Mat3, 8> gell_mann();

	// generates a random SU(3) matrix by exponentiating the algebra
	Mat3 random_su3(double eps, std::array<Mat3, 8> const& lam);

	// generates them, 2nd function grabs one at random
	void generate_su3_matrices();
    Mat3 const& get_random_su3_matrix();
	// the full pool of generated matrices (and their adjoints)
	Mat3vec const& su3_matrix_pool();

	// ----- hand-written 3x3 complex kernels
	// Eigen's generic path is slow for tiny complex products involving adjoints
	// (A*B.adjoint() is ~15x slower than A*B), so the hot loops use these instead.
	// They work on the raw (column-major, interleaved re/im) storage of Mat3.

	// C = op(A)*op(B) (or C += ... when Accumulate), where op is the adjoint if AdjA/AdjB
	template <bool AdjA, bool AdjB, bool Accumulate = false>
	inline void su3_mul(Mat3& C, Mat3 const& A, Mat3 const& B)
	{
		// C must not alias A or B (lets the compiler freely reorder loads and stores)
		const double* __restrict a = reinterpret_cast<const double*>(A.data());
		const double* __restrict b = reinterpret_cast<const double*>(B.data());
		double* __restrict c = reinterpret_cast<double*>(C.data());
		// element (i,j) of op(M), as (re, im)
		auto elem = [](const double* m, int i, int j, auto adj) {
			if constexpr (decltype(adj)::value)
				return std::pair{m[2*(j+3*i)], -m[2*(j+3*i)+1]};
			else
				return std::pair{m[2*(i+3*j)], m[2*(i+3*j)+1]};
		};
		for (int j=0; j<3; ++j) {
			for (int i=0; i<3; ++i) {
				double re = 0.0, im = 0.0;
				for (int k=0; k<3; ++k) {
					auto [ar, ai] = elem(a, i, k, std::bool_constant<AdjA>{});
					auto [br, bi] = elem(b, k, j, std::bool_constant<AdjB>{});
					re += ar*br - ai*bi;
					im += ar*bi + ai*br;
				}
				if constexpr (Accumulate) {
					c[2*(i+3*j)] += re;
					c[2*(i+3*j)+1] += im;
				} else {
					c[2*(i+3*j)] = re;
					c[2*(i+3*j)+1] = im;
				}
			}
		}
	}

	// Re tr(A*B), without forming the full product
	inline double re_trace_prod(Mat3 const& A, Mat3 const& B)
	{
		const double* a = reinterpret_cast<const double*>(A.data());
		const double* b = reinterpret_cast<const double*>(B.data());
		double res = 0.0;
		for (int i=0; i<3; ++i)
			for (int k=0; k<3; ++k)
				res += a[2*(i+3*k)]*b[2*(k+3*i)] - a[2*(i+3*k)+1]*b[2*(k+3*i)+1];
		return res;
	}

	// Re tr(A*B^dag) = Re sum_ij A_ij conj(B_ij), i.e. just a real dot product
	inline double re_trace_prod_adj(Mat3 const& A, Mat3 const& B)
	{
		const double* a = reinterpret_cast<const double*>(A.data());
		const double* b = reinterpret_cast<const double*>(B.data());
		double res = 0.0;
		for (int i=0; i<18; ++i)
			res += a[i]*b[i];
		return res;
	}

	// Metropolis test for dS > 0: reject if exp(-dS) < u. Uses the exact bounds
	// 1 - dS <= exp(-dS) <= 1/(1 + dS) to skip the exp() call in most cases;
	// the decision is identical to computing exp(-dS) directly
	inline bool metropolis_reject(double dS, double u)
	{
		if (u <= 1.0 - dS)
			return false; // u <= 1 - dS <= exp(-dS)
		if (u*(1.0 + dS) > 1.0)
			return true;  // u > 1/(1+dS) >= exp(-dS)
		return std::exp(-dS) < u;
	}

	// ----- things to compute
	// computes the local part of the action for U_mu at a site
	double S(Mat3vec const& x, Site const& site);
	// compute an average over wilson loops for the entire grid for the configuration
	double wilson_loop(Mat3vec const& x);

	// ----- things that compute
	// calculates the other mu-independent of the various plaquettes
	// needed for computation of local change in action (the sum of staples)
	// s is the site index (Site::index())
	inline Mat3 calc_gamma(Mat3vec const& x, size_t s, size_t mu)
	{
		const size_t s_pmu = site_up[s][mu];
		Mat3 gamma = Mat3::Zero();
		Mat3 tmp;
		for (size_t nu=0; nu<N_dim_dirs; ++nu) {
			if (nu == mu)
				continue;
			const size_t s_pnu = site_up[s][nu];
			const size_t s_mnu = site_dn[s][nu];
			const size_t s_pmu_mnu = site_dn[s_pmu][nu];
			// upper staple: U_nu(s+mu) U_mu(s+nu)^dag U_nu(s)^dag
			su3_mul<false, true>(tmp, x[link_idx(s_pmu,nu)], x[link_idx(s_pnu,mu)]);
			su3_mul<false, true, true>(gamma, tmp, x[link_idx(s,nu)]);
			// lower staple: U_nu(s+mu-nu)^dag U_mu(s-nu)^dag U_nu(s-nu) = (U_mu(s-nu) U_nu(s+mu-nu))^dag U_nu(s-nu)
			su3_mul<false, false>(tmp, x[link_idx(s_mnu,mu)], x[link_idx(s_pmu_mnu,nu)]);
			su3_mul<true, false, true>(gamma, tmp, x[link_idx(s_mnu,nu)]);
		}
		return gamma;
	}
	// updates the path x according to some change in action dictated by this gamma
	// for basically "coefficient" of local piece of action of U_mu(x)
	template <typename TCallableGammafunc>
	double update_gluon(Mat3vec& x, TCallableGammafunc&& Gammafunc);
	
	// actual algorithm to compute the expectation value of the wilson loop W
	template <typename TCallableW>
	dvec mcaverage_gluon(TCallableW&& Wfunc);
	
}



template <typename TCallableS>
void lattice::update(lattice::dvec& x, TCallableS&& S)
{
	for (size_t j=0; j<N; ++j) {
		auto oldx = x[j];
		auto oldSj = S(j,x);
		x[j] += gen_rand_uniform(-eps,eps);
		auto dS = S(j,x) - oldSj;
		if (dS>0.0 and std::exp(-dS)<gen_rand_uniform(0.0,1.0))
			x[j] = oldx;
	}
}


template <typename TCallableG, typename TCallableS>
lattice::dvec2 lattice::MCaverage(TCallableG&& Gfunc, TCallableS&& Sfunc)
{
	dvec x(N, 0.0);

	for ([[maybe_unused]] size_t j=0; j<5*N_cor; ++j)
		update(x, S);

	dvec2 G(N_cf, dvec(N, 0.0));
	for (size_t alpha=0; alpha<N_cf; ++alpha) {
		for ([[maybe_unused]] size_t j=0; j<N_cor; ++j)
			update(x, Sfunc);

		for (size_t n=0; n<N; ++n)
			G[alpha][n] = Gfunc(x, n);
	}

	return G;
}


template <typename TCallableGammafunc>
double lattice::update_gluon(lattice::Mat3vec& x, TCallableGammafunc&& Gammafunc)
{
	// checkerboard ordering: for a fixed direction mu, the staples of U_mu(s) only involve
	// U_mu on sites of the opposite parity plus links in other directions, so all of the
	// U_mu links on sites of one parity are independent and can be updated in parallel
	Mat3vec const& mats = su3_matrix_pool();
	const size_t n_mats = mats.size();
	static constexpr double beta3 = beta_mu0/3.0;

	std::vector<uint32_t> num_accept(grid_size, 0);

	for (size_t mu=0; mu<N_dim_dirs; ++mu) {
		for (auto const& sites : sites_by_parity) {
			std::for_each(std::execution::par, sites.begin(), sites.end(), [&](uint32_t s) {
				const size_t j = link_idx(s, mu);
				const Mat3 gamma = Gammafunc(x, s, mu);
				Xoshiro256ss rng = site_rngs[s];

				// dS = -beta/3 Re tr((MU - U) gamma) = -beta/3 (Re tr(M Y) - Re tr(Y)) with Y = U gamma,
				// so a proposal only costs a trace of a product; the full products are only done on accept
				Mat3 U = x[j];
				Mat3 Y;
				su3_mul<false, false>(Y, U, gamma);
				double reTrY = Y.trace().real();
				uint32_t acc = 0;

				for (size_t h=0; h<N_hits; ++h) {
					Mat3 const& M = mats[rng.bounded(n_mats)]; // grab random su(3) matrix
					double dS = -beta3 * (re_trace_prod(M, Y) - reTrY);
					if (dS>0.0 and metropolis_reject(dS, rng.uniform()))
						continue;
					// U -> MU, and Y = U gamma -> M Y. Updating Y from the old Y (rather than
					// from the new U) keeps the two products independent of each other
					Mat3 tmp;
					su3_mul<false, false>(tmp, M, U);
					U = tmp;
					su3_mul<false, false>(tmp, M, Y);
					Y = tmp;
					reTrY = Y.trace().real();
					++acc;
				}

				x[j] = U;
				site_rngs[s] = rng;
				num_accept[s] += acc;
			});
		}
	}

	size_t total_accept = 0;
	for (auto n : num_accept)
		total_accept += n;
	double acceptance_percent = static_cast<double>(total_accept)/static_cast<double>(num_links*N_hits) * 100.0;
	return acceptance_percent;
}

template <typename TCallableW>
lattice::dvec lattice::mcaverage_gluon(TCallableW&& Wfunc)
{
	auto vec_to_str = [](auto&& vec, std::string const& delim = ", ") {
		std::ostringstream ss{};
		std::ranges::copy(vec, std::ostream_iterator<double>(ss, delim.c_str()));
		return ss.str();
	};
	
	generate_su3_matrices();
	seed_site_rngs(gen());

	// initialize to identity
	Mat3vec x(num_links, Mat3vec::value_type::Identity());

	dvec acceptance_percents{};

	for (size_t i=0; i<5*N_cor; ++i) {
		log_iterations(i+1, 5*N_cor, "thermalizing");
		acceptance_percents.emplace_back(update_gluon(x, calc_gamma));
	}
	finish_log_iterations();

	// std::println("for thermalization, the acceptance ratios were found to be: ");
	// std::println("{}", vec_to_str(acceptance_percents));
	
	dvec W(N_cf, 0.0);
	for (size_t alpha=0; alpha<N_cf; ++alpha) {
		log_iterations(alpha+1, N_cf, "configuration loops");
		
		for (size_t i=0; i<N_cor; ++i)
			update_gluon(x, calc_gamma);
		
		W[alpha] = Wfunc(x);
	}
	finish_log_iterations();
	
	return W;
}
