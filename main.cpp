#include "lattice.hpp"
#include <filesystem>
using namespace lattice;

#include <fstream>
#include <limits>
#include <iomanip>
#include <ranges>
#include <iostream>
#include <print>
namespace rv = std::views;

template <typename TCallableG, typename TCallableS>
static void simulate(TCallableG&& G, TCallableS&& S);

int main()
{
	if constexpr (false) {
		auto [W_plaq, W_rect] = mcaverage_gluon(update_gluon);

		std::println("average for a x a wilson loops:  {} +- {}", row_mean(W_plaq), row_std(W_plaq));
		std::println("average for 2a x a wilson loops: {} +- {}", row_mean(W_rect), row_std(W_rect));
	}
	if constexpr (false) {
		auto [W_plaq, W_rect] = mcaverage_gluon(update_gluon_improved);

		std::println("average for a x a wilson loops (improved action):  {} +- {}", row_mean(W_plaq), row_std(W_plaq));
		std::println("average for 2a x a wilson loops (improved action): {} +- {}", row_mean(W_rect), row_std(W_rect));
	}
	if constexpr (false) {
		auto datapath = std::filesystem::current_path()/"data"/"improved_action.bin";
		// save_configurations(update_gluon_improved, datapath);
		auto [W_plaq, W_rect] = mcaverage_gluon_from_file(datapath);

		std::println("average for a x a wilson loops (improved action):  {} +- {}", row_mean(W_plaq), row_std(W_plaq));
		std::println("average for 2a x a wilson loops (improved action): {} +- {}", row_mean(W_rect), row_std(W_rect));
	}
	{
		auto datapath = std::filesystem::current_path()/"data"/"improved_action.bin";
		auto bruh = potential(datapath);
	}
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
