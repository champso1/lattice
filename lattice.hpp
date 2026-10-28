#pragma once

#include <cmath>
#include <vector>
#include <random>
#include <complex>
#include <array>

#include <Eigen/Eigen>

namespace lattice
{
	namespace
	{
		constexpr size_t N = 20; // lattice size
		constexpr double a = 1.0/2.0; // lattice spacing
		constexpr double eps = 1.4; // acceptance parameter
		constexpr size_t N_cor = 50; // number of iterations between measuring
		constexpr size_t N_cf = 10000; // number of configurations/paths
		constexpr size_t N_bootstrap = 100; // number of bootstrap configurations
		constexpr double m = 1.0;
		constexpr double w0 = 1.0;
		constexpr double c = 2.05;

		std::mt19937 gen(std::random_device{}());
	}

	using dvec = std::vector<double>;
	using dvec2 = std::vector<dvec>;
	using cd   = std::complex<double>;
	using Mat3 = Eigen::Matrix3cd;
	
	template <typename T, size_t... N>
	inline constexpr T _power_impl(T in, std::integer_sequence<size_t,N...>)
	{
		return (((void)N, in) * ...);
	}

	template <size_t N, typename T>
	inline constexpr T power(T in)
	{
		if constexpr (N == 1)
			return in;
		return _power_impl(in, std::make_integer_sequence<size_t,N>{});
	}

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
	void update(dvec& x, TCallableS&& S);

	// actual algorithm to compute the expectation value of the propagator G
	template <typename TCallableG, typename TCallableS>
	dvec2 MCaverage(TCallableG&& G, TCallableS&& S);


	// returns the 8 gell-mann matrices (SU(3) algebra)
	std::array<Mat3, 8> gellMann();

	// generates a random SU(3) matrix by exponentiating the algebra
	Mat3 random_su3_exp(double eps, std::array<Mat3, 8> const& lam);
	// generates a random SU(3) matrix by QR of Gaussian matrix
	Mat3 random_su3_haar();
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
lattice::dvec2 lattice::MCaverage(TCallableG&& Gfunc, TCallableS&& S)
{
	std::vector<double> x(N, 0.0);

	for ([[maybe_unused]] size_t j=0; j<5*N_cor; ++j)
		update(x, S);

	std::vector<std::vector<double>> G(N_cf, std::vector<double>(N, 0.0));
	for (size_t alpha=0; alpha<N_cf; ++alpha) {
		for ([[maybe_unused]] size_t j=0; j<N_cor; ++j)
			update(x, S);

		for (size_t n=0; n<N; ++n)
			G[alpha][n] = Gfunc(x, n);
	}

	return G;
}
