#include <array>
#include <numbers>
#include <ranges>
#include <fstream>
#include <vector>
#include <cmath>
#include <print>
#include <iterator>
#include <sstream>

#include "gsl/gsl_monte.h"
#include "gsl/gsl_monte_vegas.h"
#include "gsl/gsl_rng.h"
#include "gsl/gsl_integration.h"
#include "gsl/gsl_spline.h"

constexpr int N = 8;
constexpr double a = 0.5;
constexpr int CALLS = 500000;
constexpr double E0 = 0.5;
constexpr double T = 4.0;
constexpr double m = 1.0;
double A = std::pow(m/(2.0*std::numbers::pi*a), static_cast<double>(N)/2.0);
double expfac = std::exp(-E0*T);
constexpr uint num_calc = 50;
constexpr double int_min = -5.0;
constexpr double int_max = 5.0;

constexpr auto Vfunc =  [](double x){ return x*x/2.0; };

double func(double* x, [[maybe_unused]] size_t dim, [[maybe_unused]] void* params)
{
    double x0 = *reinterpret_cast<double*>(params);
	
	auto summation_integrand = [&](double xi, double xf){
		double U = m/(2.0*a)*(xf-xi)*(xf-xi);
		double V = a*Vfunc(xi);
		return U+V;
	};
	
	double res{};
	for (int j=0; j<=N-1; ++j) {
		if (j == 0) {
			res += summation_integrand(x0, x[0]);
		} else if (j == N-1) {
			res += summation_integrand(x[N-2], x0);
		} else {
			res += summation_integrand(x[j-1], x[j]);
		}
	}
	
	return std::exp(-res);
}

double matrixelement_exact(double x) {
    double wf = std::exp(-x*x/2.0)/std::pow(std::numbers::pi, 0.25);
	return wf*wf*expfac;
}
double wf_exact(double x) {
    return std::exp(-x*x/2.0)/std::pow(std::numbers::pi, 0.25);
}

template <typename Callable>
void print_datafile(double min, double max, Callable&& func, std::vector<double> X_calced, std::vector<double> y_calced, std::string_view outfile_name)
{
	int count = 100;
    double dcount = count;
	auto vals =
		std::views::iota(int{0}, count)
		| std::views::transform(
			[&](int i) {
				double x = min + (max-min)*i/(dcount-1.0);
				double val = func(x);
				return std::make_pair(x, val);
			});

	{
		std::ofstream outfile(std::format("{}-exact.dat", outfile_name));
		for (auto [x,val] : vals)
			outfile << x << ' ' << val << '\n';
	}
	{
		auto vals =
			std::views::iota(uint{0}, num_calc)
			| std::views::filter([&](uint i){ return X_calced[i]>=min && X_calced[i] <= max; })
			| std::views::transform([&](uint i){ return std::make_pair(X_calced[i], y_calced[i]); });
		std::ofstream outfile(std::format("{}-calced.dat", outfile_name));
		for (auto [x,y] : vals)
			outfile << x << ' ' << y << '\n';
	}
}

int main()
{
	gsl_rng_env_setup();
	gsl_rng* r = gsl_rng_alloc(gsl_rng_default);
	gsl_monte_vegas_state* s = gsl_monte_vegas_alloc(N-1);
	gsl_monte_function f{ &func, N-1, nullptr };

	gsl_integration_glfixed_table *gltable = gsl_integration_glfixed_table_alloc(num_calc);
	std::array<double,num_calc> Xi{}, Wi{};
	for (uint i=0; i<num_calc; ++i)
		gsl_integration_glfixed_point(-5.0, 5.0, i, &Xi[i], &Wi[i], gltable);

	gsl_interp_accel* acc = gsl_interp_accel_alloc();
	gsl_spline* spline = gsl_spline_alloc(gsl_interp_cspline, num_calc);

	std::array<double,N-1> xl{}, xu{};
	std::ranges::fill(xl, int_min);
	std::ranges::fill(xu, int_max);
    
	double dpoints = num_calc;
	std::vector<double> X(num_calc), y(num_calc);
	for (uint i=0; i<num_calc; ++i) {
		double x = int_min + (int_max-int_min)*i/(dpoints-1.0);
		f.params = reinterpret_cast<void*>(&x);
		double res{}, err{};
		gsl_monte_vegas_integrate(&f, xl.data(), xu.data(), N-1, 10000, r, s, &res, &err);
		do {
			gsl_monte_vegas_integrate(&f, xl.data(), xu.data(), N-1, CALLS/5, r, s, &res, &err);
		} while (std::abs(gsl_monte_vegas_chisq(s) - 1.0) > 0.5);

		X[i] = x;
		y[i] = A*res;
	}

	gsl_spline_init(spline, X.data(), y.data(), num_calc);
	double integrated = 0;
	for (uint i=0; i<num_calc; ++i)
	    integrated += Wi[i]*gsl_spline_eval(spline, Xi[i], acc);

	double E0_calced = -(1.0/T)*std::log(integrated);
	std::println("E0(expected) = {}", E0);
	std::println("E0(calced)   = {}", E0_calced);

	std::vector<double> wf(num_calc);
	for (uint i=0; i<num_calc; ++i)
		wf[i] = std::sqrt(y[i]/integrated);

	gsl_rng_free(r);
	gsl_monte_vegas_free(s);

	gsl_integration_glfixed_table_free(gltable);

	gsl_interp_accel_free(acc);
	gsl_spline_free(spline);

	
	print_datafile(0.0, 2.0, matrixelement_exact, X, y, "matrixelement");
	print_datafile(0.0, 2.0, wf_exact, X, wf, "wf");
}
