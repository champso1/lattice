#pragma once

#include <cmath>
#include <vector>
#include <random>
#include <complex>
#include <array>
#include <ranges>
#include <print>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <iomanip>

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

	template <typename TContainer>
	concept RangeContainer = std::ranges::range<TContainer> || std::ranges::view<TContainer>;
	
	template <RangeContainer TContainer>
	std::string vec_to_str(TContainer const& vec, std::string const& delim=", ")
	{
	    std::ostringstream ss{};
		auto it = std::ranges::begin(vec);
		auto end = std::ranges::end(vec);

		ss << std::setprecision(10) << std::scientific;
		if (it != end) {
			ss << *it;
			++it;
		}

		for (; it != end; ++it)
			ss << delim << *it;

		return ss.str();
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

		inline constexpr double beta = 1.719;
		inline constexpr double mu0 = 0.797;
		inline constexpr double a_gluon = 0.25;
		inline constexpr size_t smear_n = 4;
		inline constexpr double smear_eps = 1./12.;

		inline constexpr size_t DIM_T = 3;
	}

	struct Site final
	{
		size_t x{}, y{}, z{}, t{};
		
		int to_idx(int mu) const;
		Site plus(int amount, int mu) const;
		Site minus(int amount, int mu) const;
	};

	struct SaveConfigurationOptions final
	{
		bool save{false};
		std::string filename{};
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
	// compute an average over a x a wilson loops for the entire grid for the configuration
	double wilson_loop(Mat3vec const& x);
	// compute an average over 2a x a wilson loops for the entire grid for the configuration
	double wilson_loop_rect(Mat3vec const& x);

	// ----- things that compute
	// calculates the other mu-independent of the various plaquettes
	// needed for computation of local change in action
	Mat3 calc_gamma(Mat3vec const& x, Site const& site, int mu);
	// calculates the other mu-independent of the various plaquettes/rectanges
	// needed for computation of local change in improved action
	Mat3 calc_gamma_improved(Mat3vec const& x, Site const& site, int mu);
	// updates the path x according to some change in action
	void update_gluon(Mat3vec& x);
	// updates the path x according to some change in improved action
	void update_gluon_improved(Mat3vec& x);

	// saves all configurations to disk to be loaded easier
	template <typename TCallable>
	void save_configurations(TCallable&& updater, std::filesystem::path const& file);

	// smears configurations originally saved before
	void smear_configurations(std::filesystem::path const& old_file, std::filesystem::path const& new_file);
	
	// actual algorithm to compute the expectation value of a x a and 2a x a wilson loops
	template <typename TCallable>
	std::pair<dvec,dvec> mcaverage_gluon(TCallable&& updator);

	// does what mcaverage_gluon does, but instead of generating the configurations every time
	// it grabs them from a file
	std::pair<dvec,dvec> mcaverage_gluon_from_file(std::filesystem::path const& file);

	// calculates W(r,t) (returns also the rvals at which W(r,t) is at)
    std::pair<dvec,dvec2> calc_wrt(Mat3vec const& x);
	
	// calculates the static quark-antiquark potential from the configurations in file
	std::pair<dvec,std::vector<dvec2>> potential(std::filesystem::path const& file);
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

template <typename TCallable>
std::pair<lattice::dvec,lattice::dvec> lattice::mcaverage_gluon(TCallable&& updator)
{
	[[maybe_unused]] static bool matrices_generated = (generate_su3_matrices(),true);
	
	// initialize to identity
	Mat3vec x(num_links, Mat3::Identity());

	for (size_t i=0; i<5*N_cor; ++i) {
		log_iterations(i+1, 5*N_cor, "thermalizing");
		updator(x);
	}
	finish_log_iterations();

	dvec W_plaq(N_cf, 0.0), W_rect(N_cf, 0.0);
	for (size_t alpha=0; alpha<N_cf; ++alpha) {
		log_iterations(alpha+1, N_cf, "configuration loops");
		
		for (size_t i=0; i<N_cor; ++i)
			updator(x);
		
		W_plaq[alpha] = wilson_loop(x);
		W_rect[alpha] = wilson_loop_rect(x);
	}
	finish_log_iterations();
	
	return std::make_pair(W_plaq, W_rect);
}


// saves all configurations to disk to be loaded easier
template <typename TCallable>
void lattice::save_configurations(TCallable&& updator, std::filesystem::path const& file)
{
	if (file.empty())
		throw std::runtime_error("need a filepath");

	[[maybe_unused]] static bool matrices_generated = (generate_su3_matrices(),true);

	std::ofstream outfile(file, std::ios::binary);
	outfile.write(reinterpret_cast<char const*>(&N_cf), sizeof N_cf);

	static constexpr size_t bytes_per_mat = sizeof(std::complex<double>) * 9;
	
	// initialize to identity
	Mat3vec x(num_links, Mat3::Identity());

	for (size_t i=0; i<5*N_cor; ++i) {
		log_iterations(i+1, 5*N_cor, "thermalizing");
		updator(x);
	}
	finish_log_iterations();

	for (size_t alpha=0; alpha<N_cf; ++alpha) {
		log_iterations(alpha+1, N_cf, "configuration loops");
		
		for (size_t i=0; i<N_cor; ++i)
			updator(x);

		for (Mat3& mat : x)
			outfile.write(reinterpret_cast<char const*>(mat.data()), bytes_per_mat);
	}
	finish_log_iterations();

	std::println("configurations saved.");
}
