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

	struct Site final
	{
		size_t x{}, y{}, z{}, t{};
		
		int to_idx(int mu) const;
		Site plus1(int mu) const;
		Site minus1(int mu) const;
	};
	
	// returns the 8 gell-mann matrices (SU(3) algebra)
	constexpr std::array<Mat3, 8> gell_mann();

	// generates a random SU(3) matrix by exponentiating the algebra
	Mat3 random_su3(double eps, std::array<Mat3, 8> const& lam);

	// generates them, 2nd function grabs one at random
	void generate_su3_matrices();
    Mat3 const& get_random_su3_matrix();

	// ----- things to compute
	// computes the local part of the action for U_mu at a site
	double S(Mat3vec const& x, Site const& site);
	// compute an average over wilson loops for the entire grid for the configuration
	double wilson_loop(Mat3vec const& x);

	// ----- things that compute
	// calculates the other mu-independent of the various plaquettes
	// needed for computation of local change in action
	Mat3 calc_gamma(Mat3vec const& x, Site const& site, int mu);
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
	namespace rv = std::views;

	// gp for grid points
	auto gp = rv::iota(size_t{0}, Lsize);

	size_t num_accept = 0;
	size_t num_reject = 0;
	
	for (auto [xx,yy,zz,tt] : rv::cartesian_product(gp,gp,gp,gp)) {
		for (size_t mu=0; mu<4; ++mu) {
			Site site{xx,yy,zz,tt};
			size_t j = site.to_idx(mu);
			
			Mat3 gamma = Gammafunc(x, site, mu);
			
			for (size_t h=0; h<N_hits; ++h) {
				Mat3 oldU = x[j]; // store old

				Mat3 proposed_su3_matrix = get_random_su3_matrix(); // grab random su(3) matrix
				x[j] = proposed_su3_matrix*x[j]; // go ahead and update U -> MU

				double dS = -beta_mu0/3 * ((x[j]-oldU)*gamma).trace().real();
				if (dS>0.0 and std::exp(-dS)<gen_rand_uniform(0.0,1.0)) {
					x[j] = oldU;
					++num_reject;
				} else {
					++num_accept;
				}
			}
		}
	}
	double acceptance_percent = static_cast<double>(num_accept)/static_cast<double>(num_accept+num_reject) * 100.0;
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
