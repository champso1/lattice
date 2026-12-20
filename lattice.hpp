#pragma once

#include "utils.hpp"

#include <cmath>
#include <complex>
#include <array>
#include <print>
#include <fstream>
#include <filesystem>

#include <Eigen/Eigen>

namespace lattice
{
	// 1D constants
	namespace consts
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
	}

	// 4D gluon constants
	namespace consts_gluon
	{
		inline constexpr size_t N = 20; // lattice size
		inline constexpr double a = 0.25; // lattice spacing
		inline constexpr double eps = 1.4; // acceptance parameter
		inline constexpr size_t N_cor = 50; // number of iterations between measuring
		inline constexpr size_t N_cf = 100; // number of configurations/paths
		inline constexpr size_t N_bootstrap = 100; // number of bootstrap configurations
		inline constexpr size_t N_hits = 10; // number of times to update a link before moving on (not = 1 unlike 1d)
		
		inline constexpr size_t N_random_matrices = 50;
		inline constexpr double eps_su3 = 0.3; // acceptance parameter for the generation of the random SU(3) matrices

		// we want a 4D lattice with spacing ~0.25fm
		// 8 sides, each dim of total length 2fm achieves this
		// each site has four "owned" links, one for each direction
		// would ordinarily have a positive and negative link for each dir,
		// but the negative one is the positive from another site
		// total number of SU(3) matrices therefore is: 8^4*4.
		
		inline constexpr size_t Lsize = 8;
		inline constexpr size_t N_dim_grid = 4; // number of dimensions for the lattice
		inline constexpr size_t N_dim_dirs = 4; // number of links each site "owns"x
		inline constexpr size_t grid_size = power<4>(Lsize); // total size of the grid
		inline constexpr size_t num_links = power<4>(Lsize)*N_dim_dirs; // total number of links
		inline constexpr std::array<size_t, N_dim_grid> grid_strides{
			N_dim_dirs*power<3>(Lsize),
			N_dim_dirs*power<2>(Lsize),
			N_dim_dirs*power<1>(Lsize),
			N_dim_dirs};
		
		inline constexpr double beta_mu0 = 5.5;
		inline constexpr double beta = 1.719;
		inline constexpr double mu0 = 0.797;
		inline constexpr size_t smear_n = 4; // number of times to smear
		inline constexpr double smear_eps = 1./12.;

		enum DimIndices : size_t
		{
			DIM_X,
			DIM_Y,
			DIM_Z,
			DIM_T,
		};

	}
}



// utils
namespace lattice
{
	// computes mean of array of values
	double row_mean(dvec const& v);
	// computes std of array of values
	double row_std(dvec const& v);
	// computes the mean over the columns of a 2D array, similar to np.mean(G, axis=0)
	dvec column_mean(dvec2 const& G);
	// computes the standard deviation over the columns of a 2D array, similar to np.std(G, axis=0)
	dvec column_std(dvec2 const& G);
}


// ==============================
// 1D stuff
// ==============================
namespace lattice
{
	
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
}



// ==============================
// gluon/4D stuff
// ==============================
namespace lattice
{
	/*
	 *  this struct essentially handles the conversion
	 *  between {x,y,z,t}, which is looped over,
	 *  and an index into the array of SU(3) matrices
	 *  for the link variables
	 *  it also has a few convenience methods for going from
	 *  one site to another by some number of units
	 *  along some specified direction
	 */
	struct Site final
	{
		size_t x{}, y{}, z{}, t{};
		
		int to_idx(int mu) const;
		Site plus(int amount, int mu) const;
		Site minus(int amount, int mu) const;
	};
	
	// returns the 8 gell-mann matrices (SU(3) algebra)
	constexpr std::array<Mat3, 8> gell_mann();

	/*
	 *  generates a random SU(3) matrix by exponentiating the algebra
	 *  eps is essentially an acceptance parameter
	 *  lam are the gell_mann lambda matrices
	 */
	Mat3 random_su3(double eps, std::array<Mat3, 8> const& lam);

	// generates all SU(3) matrices
	void generate_su3_matrices();
	// returns a random SU(3) matrix from the pre-generated list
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
	using namespace consts;
	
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
	using namespace consts;

	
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
	using namespace consts_gluon;
	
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



template <typename TCallable>
void lattice::save_configurations(TCallable&& updator, std::filesystem::path const& file)
{
	using namespace consts_gluon;
	
	namespace fs = std::filesystem;
	
	if (file.empty())
		throw std::runtime_error("need a filepath");
	auto datafile_parent_path = file.parent_path();
	if (!fs::exists(datafile_parent_path)) {
		std::println("{} doesn't exist. creating it...", datafile_parent_path.string());
		if (!fs::create_directory(datafile_parent_path)) {
			std::println("{} doesn't exist. creating it...", datafile_parent_path.string());
			throw std::runtime_error("failed to create the datafile directory");
		}
	}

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
