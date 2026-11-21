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

#include <matplot/matplot.h>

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
		{
			std::println("saving configurations for the regular action...");
			auto datapath = std::filesystem::current_path()/"data"/"regular_action.bin";
			save_configurations(update_gluon, datapath);
		}
	    {
			std::println("saving configurations for the improved action...");
			auto datapath = std::filesystem::current_path()/"data"/"improved_action.bin";
			save_configurations(update_gluon_improved, datapath);
		}
	}
	if constexpr (false) {
		{
			auto datapath = std::filesystem::current_path()/"data"/"regular_action.bin";
			auto [W_plaq, W_rect] = mcaverage_gluon_from_file(datapath);

			std::println("average for a x a wilson loops (regular action):  {} +- {}", row_mean(W_plaq), row_std(W_plaq));
			std::println("average for 2a x a wilson loops (regular action): {} +- {}", row_mean(W_rect), row_std(W_rect));
		}
		{
			auto datapath = std::filesystem::current_path()/"data"/"improved_action.bin";
			auto [W_plaq, W_rect] = mcaverage_gluon_from_file(datapath);

			std::println("average for a x a wilson loops (improved action):  {} +- {}", row_mean(W_plaq), row_std(W_plaq));
			std::println("average for 2a x a wilson loops (improved action): {} +- {}", row_mean(W_rect), row_std(W_rect));
		}
	}
	if constexpr (true) {
		std::println("saving configurations for the regular action...");
	}
	if constexpr (false) {

		{
			auto flatten = [](std::vector<dvec2> const& vec) -> dvec2 {
				auto dim1size = vec.size();
				auto dim2size = vec[0].size();
				auto dim3size = vec[0][0].size();
				auto new_dim2size = dim2size*dim3size;
				
				dvec2 new_vec(vec.size(), dvec(new_dim2size, 0.0));
				for (size_t i=0; i<dim1size; ++i) {
					for (size_t j=0; j<dim2size; ++j) {
						for (size_t k=0; k<dim3size; ++k) {
							new_vec[i][j*dim3size + k] = vec[i][j][k];
						}
					}
				}
				return new_vec;
			};

			auto unflatten = [](dvec const& vec, size_t dim2size) -> dvec2 {
			    auto dim1size = vec.size()/dim2size;
				
				dvec2 new_vec(dim1size, dvec(dim2size, 0.0));
				for (size_t i=0; i<dim1size; ++i) {
					for (size_t j=0; j<dim2size; ++j) {
						new_vec[i][j] = vec[i*dim2size + j];
					}
				}
				return new_vec;
			};
			
			auto datapath = std::filesystem::current_path()/"data"/"improved_action.bin";
			auto wrts = potential(datapath);
			auto wrts_flat = flatten(wrts);
			auto wrts_flat_mean = column_mean(wrts_flat);
			auto wrts_mean = unflatten(wrts_flat_mean, wrts[0][0].size());
			
			std::println("attempt at a verification of the plaquettes (won't be the same if smearing): {}",
				([&wrts]() -> double {
					double val = 0.0;
					for (size_t i=0; i<wrts.size(); ++i)
						val += wrts[i][0][0];
					return val/wrts.size();
				})());

			dvec wr(wrts_mean.size(), 0.0);
			for (size_t r=0; r<wrts_mean.size(); ++r)
				wr[r] = std::log(wrts_mean[r][2]/wrts_mean[r][3]);

			auto X = rv::iota(size_t{1}, wr.size()+1) | std::ranges::to<dvec>();
			auto l = matplot::scatter(X, wr);
			l->marker_face(true);
			matplot::xlim({0, 4.5});
			matplot::ylim({0., 2.5});
			matplot::show();
		}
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
