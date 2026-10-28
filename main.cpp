#include "lattice.hpp"
using namespace lattice;

#include <fstream>
#include <limits>
#include <iomanip>
#include <ranges>
#include <iostream>
namespace rv = std::views;

template <typename TCallableG, typename TCallableS>
static void simulate(TCallableG&& G, TCallableS&& S);

int main()
{
	// simulate(compute_G, S1);

	auto lam = gellMann();
	Mat3 U1 = random_su3_exp(0.3, lam);
    Mat3 U2 = random_su3_haar();

	std::cout << "U1 from SU(3) exp:\n"  << U1 << '\n';
	std::cout << "U2 from harr thing:\n" << U2 << '\n';
}



template <typename TCallableG, typename TCallableS>
static void simulate(TCallableG&& G, TCallableS&& S)
{
	auto G_vals = MCaverage(G, S);
	auto G_mean = column_mean(G_vals);
	auto dE = compute_dE(G_mean);

	dvec2 dE_bt(N_bootstrap, dvec(N-1, 0.0));
	for (size_t i=0; i<N_bootstrap; ++i) {
	    dvec2 G_bt(N_cf, dvec(N, 0.0));
		for (size_t j=0; j<N_cf; ++j)
			std::ranges::copy(G[std::floor(gen_rand_uniform(0, N_cf))], G_bt[j].begin());
		auto G_bt_mean = column_mean(G_bt);
		auto dE_bt_i = compute_dE(G_bt_mean);
		std::ranges::copy(dE_bt_i, dE_bt[i].begin());
	}
	auto dE_errors = column_std(dE_bt);

	auto X = rv::iota(size_t{1}, dE_errors.size()-1) | rv::transform([](size_t x){ return a*x; });
	std::span<double> y(dE.begin()+1, dE.end()-1);
	std::span<double> yerr(dE_errors.begin()+1, dE_errors.end()-1);

	std::ofstream outfile("data.dat");
	outfile << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10);
	for (size_t i=0; i<X.size(); ++i)
		outfile << X[i] << ' ' << y[i] << ' ' << yerr[i] << '\n';
}
