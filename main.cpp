#include "lattice.hpp"
using namespace lattice;

#include <fstream>
#include <limits>
#include <iomanip>
#include <ranges>
#include <iostream>
#include <print>
namespace rv = std::views;

#include <gsl/gsl_rng.h>
#include <gsl/gsl_randist.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_multifit_nlinear.h>

template <typename TCallableG, typename TCallableS>
static void simulate(TCallableG&& G, TCallableS&& S);

struct FitData final
{
	size_t n;
	double* r;
	double* y;
};

static int fit_fn(gsl_vector const* x, void* data, gsl_vector* f);
static int fit_fn_fdf(gsl_vector const* x, void* data, gsl_matrix* J);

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
	if constexpr (true) {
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
		std::println("smearing configurations to help calculate W(r,t)...");
	 {
			std::println("smearing regular action configurations to help calculate W(r,t)...");
			auto datapath = std::filesystem::current_path()/"data"/"regular_action.bin";
			auto datapath_smeared = std::filesystem::current_path()/"data"/"regular_action_smeared.bin";
		    smear_configurations(datapath, datapath_smeared);
		}
		{
			std::println("smearing improved action configurations to help calculate W(r,t)...");
			auto datapath = std::filesystem::current_path()/"data"/"improved_action.bin";
			auto datapath_smeared = std::filesystem::current_path()/"data"/"improved_action_smeared.bin";
		    smear_configurations(datapath, datapath_smeared);
		}
	}
	if constexpr (true) {
		using namespace consts_gluon;
		
		std::println("running V(r) calculation...");
		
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
			
		auto datapath = std::filesystem::current_path()/"data"/"improved_action_smeared.bin";
		auto [rvals,wrts] = potential(datapath);
		auto wrts_flat = flatten(wrts);
		auto wrts_flat_mean = column_mean(wrts_flat);
		auto wrts_mean = unflatten(wrts_flat_mean, wrts[0][0].size());

		auto num_rvals = rvals.size();
		auto num_tvals = wrts_mean.front().size();

		dvec2 wr_bt(N_bootstrap);
		for (size_t b=0; b<N_bootstrap; ++b) {
				
			std::vector<dvec2> wrts_bt(N_cf, dvec2(num_rvals, dvec(num_tvals, 0.0)));
			for (size_t j=0; j<N_cf; ++j)
				std::ranges::copy(wrts[std::floor(gen_rand_uniform(0, N_cf))], wrts_bt[j].begin());

			auto wrts_bt_flat_i = flatten(wrts_bt);
			auto wrts_bt_flat_mean_i = column_mean(wrts_bt_flat_i);
			auto wrts_bt_mean_i = unflatten(wrts_bt_flat_mean_i, num_tvals);

			dvec wr_bt_i(wrts_bt_mean_i.size(), 0.0);
			for (size_t r=0; r<wrts_bt_mean_i.size(); ++r)
				wr_bt_i[r] = std::log(wrts_bt_mean_i[r][1]/wrts_bt_mean_i[r][2]);

			wr_bt[b].resize(wr_bt_i.size());
			std::ranges::copy(wr_bt_i, wr_bt[b].begin());
		}
		auto wr_errors = column_std(wr_bt);
			
		std::println("attempt at a verification of the plaquettes (won't be the same if smearing): {}",
			([&wrts]() -> double {
				double val = 0.0;
				for (size_t i=0; i<wrts.size(); ++i)
					val += wrts[i][0][0];
				return val/wrts.size();
			})());

		dvec wr(wrts_mean.size(), 0.0);
		for (size_t r=0; r<wrts_mean.size(); ++r)
			wr[r] = std::log(wrts_mean[r][1]/wrts_mean[r][2]);

		// now we do the mother fucking fit bro
		gsl_multifit_nlinear_type const* T = gsl_multifit_nlinear_trust;
		gsl_multifit_nlinear_workspace* w;
		gsl_multifit_nlinear_fdf fdf;
		gsl_multifit_nlinear_parameters fdf_params = gsl_multifit_nlinear_default_parameters();
		gsl_rng* r;
		gsl_rng_env_setup();
		r = gsl_rng_alloc(gsl_rng_default);
		size_t n = rvals.size();
		constexpr size_t p = 3;

		gsl_vector* f;
		gsl_matrix* J;
		gsl_matrix* covar = gsl_matrix_alloc(p,p);
		FitData fit_data{n, rvals.data(), wr.data()};

		fdf.f = fit_fn;
		fdf.df = fit_fn_fdf;
		fdf.fvv = NULL;
		fdf.n = n;
		fdf.p = p;
		fdf.params = reinterpret_cast<void*>(&fit_data);

		std::vector<double> x_init{1.0,1.0,0.0};
		gsl_vector_view x = gsl_vector_view_array(x_init.data(), p);
		double chisq, chisq0;
		int status, info;
		size_t i;

		w = gsl_multifit_nlinear_alloc(T, &fdf_params, n, p);
		gsl_multifit_nlinear_init(&x.vector, &fdf, w);

		f = gsl_multifit_nlinear_residual(w);
		gsl_blas_ddot(f, f, &chisq0);

		status = gsl_multifit_nlinear_driver(100, 1e-8, 1e-8, 0.0, NULL, NULL, &info, w);

		J = gsl_multifit_nlinear_jac(w);
		gsl_multifit_nlinear_covar(J, 0.0, covar);

		gsl_blas_ddot(f, f, &chisq);

		auto fit = [&w](int i){ return gsl_vector_get(w->x, i); };
		auto err = [&covar](int i){ return std::sqrt(gsl_matrix_get(covar, i, i)); };

		auto func = [&](double rval){
			double sigma = gsl_vector_get(w->x, 0);
			double b = gsl_vector_get(w->x, 1);
			double c = gsl_vector_get(w->x, 2);

			return sigma*rval - b/rval + c;
		};

		auto all_data =
			rv::iota(size_t{0}) | rv::take(rvals.size())
			| rv::transform([&](size_t i){ return std::make_tuple(rvals[i], wr[i], wr_errors[i]); })
			| std::ranges::to<std::vector<std::tuple<double,double,double>>>();
		std::ranges::sort(all_data, [](auto&& tuple1, auto&& tuple2){
			return std::get<0>(tuple1) < std::get<0>(tuple2);
		});

		std::ofstream outfile("out.dat");
		outfile << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10);
		for (auto [rval, wr_val, err] : all_data)
			outfile << rval << ' ' << wr_val << ' ' << err << '\n';

		double rmin = 0.2;
		double rmax = rvals.back();
		size_t fit_count = 100;
		auto fit_rvals =
			rv::iota(size_t{0}) |
			rv::take(fit_count) |
			rv::transform([&](size_t i){ return rmin + (rmax-rmin)*i/(fit_count-1); }) |
			std::ranges::to<std::vector<double>>();

		std::ofstream fit_outfile("fit.dat");
		fit_outfile << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10);
		for (auto rval : fit_rvals)
			fit_outfile << rval << ' ' << func(rval) << '\n';

		gsl_multifit_nlinear_free(w);
		gsl_matrix_free(covar);
		gsl_rng_free(r);	
	}
}


static int fit_fn(gsl_vector const* x, void* data, gsl_vector* f)
{
	double sigma = gsl_vector_get(x, 0);
	double b = gsl_vector_get(x, 1);
	double c = gsl_vector_get(x, 2);

	FitData* fit_data = reinterpret_cast<FitData*>(data);
	size_t n = fit_data->n;
	double* r = fit_data->r;
	double* y = fit_data->y;

	for (size_t i=0; i<n; ++i) {
		double yi = sigma*r[i] - b/r[i] + c;
		gsl_vector_set(f, i, yi-y[i]);
	}

	return GSL_SUCCESS;
}

static int fit_fn_fdf([[maybe_unused]] gsl_vector const* x, void* data, gsl_matrix* J)
{
	FitData* fit_data = reinterpret_cast<FitData*>(data);
	size_t n = fit_data->n;
	double* r = fit_data->r;

	for (size_t i=0; i<n; ++i) {
		gsl_matrix_set(J, i, 0, r[i]);
		gsl_matrix_set(J, i, 1, -1.0/r[i]);
		gsl_matrix_set(J, i, 2, 1.0);
	}

	return GSL_SUCCESS;
}


template <typename TCallableG, typename TCallableS>
static void simulate(TCallableG&& G, TCallableS&& S)
{
	using namespace consts;
	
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
