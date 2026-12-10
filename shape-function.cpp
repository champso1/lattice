#include <Candia-v2/AlphaS.hpp>
using namespace Candia2;

#include "gnuplot.hpp"
using namespace gp;

#include <gsl/gsl_sf_gamma.h>
#include <gsl/gsl_integration.h>

#include <print>

namespace
{
	constexpr double CF = 4.0/3.0;
	constexpr double PI = std::numbers::pi;
	constexpr double E = std::numbers::e;
	constexpr double PI2 = PI*PI;
	constexpr double mui = 1.5;
	constexpr double as_mui = 0.35;
	constexpr double A = 0.685;
	constexpr double b = 2.93;
	constexpr double mB = 5.28;
	constexpr double mb = 4.78;
	constexpr double mc = 1.67;
	double as_mB{};
	double as_mb{};
	double as_mc{};
	constexpr double Gamma0 = 16.0/3.0;
	constexpr double Gamma1 = 304.0/3.0 - 16.0/3.0*PI2;
	constexpr double gamma0 = -8.0/3.0;
	double beta0{};
	double beta1{};

	double VS(double mu0, double muf, double as_mu0, double as_muf)
	{
		double r2 = as_mu0/as_muf;
		double logr2 = std::log(r2);
		return Gamma0/(2.0*beta0*beta0)*(-4.0*PI/as_mu0*(r2 - 1. - logr2) + beta1/(2.0*beta0)*logr2*logr2 + (Gamma1/Gamma0 - beta1/beta0)*(1.0 - 1.0/r2 - logr2)) - Gamma0/beta0*std::numbers::egamma*logr2 - gamma0/beta0*logr2;
	}

	double ShatHQET(double omega)
	{
		double N = (1.0-(as_mui*CF/PI*(PI2/24.0 - 0.25)))*std::pow(b,b)/gsl_sf_gamma(b);
		double res = N/A*std::pow(omega/A, b-1)*std::exp(-b*omega/A);
		if (omega-A-mui/std::sqrt(E) > 0.0)
			res -= as_mui*CF/PI/(omega-A)*(2*std::log((omega-A)/mui)+1);
		return res;
	}

	struct GSLIntParams final
	{
		double omega;
		double mu0;
		double eta;
	};
	double gsl_integration_func(double x, void* _params)
	{
		GSLIntParams* params = reinterpret_cast<GSLIntParams*>(_params);
		double omega = params->omega;
		double mu0 = params->mu0;
		double eta = params->eta;

		return ShatHQET(x)/std::pow(mu0, eta);
	}

	std::vector<double> evolve(std::vector<double> const& omega, std::vector<double> const& S, double mu0, double as_mu0, double muf, double as_muf)
	{
		double r2 = as_mu0/as_muf;
		double eta = Gamma0/beta0*std::log(r2);
		double vs = VS(mu0, muf, as_mu0, as_muf);
		double prefac = std::exp(vs)*1.0/gsl_sf_gamma(eta);

		gsl_integration_workspace* w = gsl_integration_workspace_alloc(1000);
		gsl_integration_qaws_table* t = gsl_integration_qaws_table_alloc(0.0, eta-1.0, 0.0, 0.0);

		std::println("r2 = {}", r2);
		std::println("eta = {}", eta);
		std::println("vs = {}", vs);
		std::println("prefac = {}", prefac);

		std::vector<double> Snew(S.size(), 0.0);
		for (size_t i=0; i<S.size(); ++i) {
			GSLIntParams params{
				omega[i],
				mu0,
				eta
			};
			gsl_function f{
				.function = gsl_integration_func,
				.params = reinterpret_cast<void*>(&params)
			};
			
			
			double b = omega[i];
			double eps = 1e-5;
			double abserr, result;
			gsl_integration_qaws(&f, 0.0, b, t, eps, eps, 1000, w, &result, &abserr);
			Snew[i] = prefac*result;
		}

		gsl_integration_workspace_free(w);
		gsl_integration_qaws_table_free(t);
		
		return Snew;
	}
}


int main()
{
	namespace rv = std::views;
	
	AlphaS alphas(2, mui, mb, as_mui, 1.0);
	alphas.setVFNS({0, 0, 0, mui, mc, mb, 0.0, 0.0}, 3, 5);
	alphas.update(4);
	beta0 = alphas.beta0();
	beta1 = alphas.beta1();
	as_mc = alphas.pre(4);
	as_mb = alphas.pre(5);
	as_mB = alphas.evaluate(mb, mB, alphas.post(5));
	
	std::println("as(mui={})={}", mui, as_mui);
	std::println("as(mc={}) ={}", mc, as_mc);
	std::println("as(mb={}) ={}", mb, as_mb);
	std::println("as(mB={}) ={}", mB, as_mB);
	std::println("beta0(nf=4) = {}", beta0);
	std::println("beta1(nf=4) = {}", beta1);

	double min = 1e-5;
	double max = 1.0-1e-5;
	size_t count = 100;
	auto yvals =
		rv::iota(size_t{0}) |
		rv::take(count) |
		rv::transform([&](size_t i){ return min + (max-min)*i/(count-1); }) |
		std::ranges::to<std::vector>();
	auto omegavals = yvals | rv::transform([&](double y){ return (1.0-y)*mB; }) |
		std::ranges::to<std::vector>();
	auto Svals = omegavals | rv::transform([&](double omega){ return mB*ShatHQET(omega); }) | std::ranges::to<std::vector>();
	auto Snewvals = evolve(omegavals, Svals, mui, as_mui, mb, as_mb) | rv::transform([&](double val){ return mB*val; }) | std::ranges::to<std::vector>();
	
	Plotter plotter;
	plotter
		.set_title("ShatHQET at mu=1.5")
		.plot(yvals, Svals, "mu=1.5")
		.plot(yvals, Snewvals, "evolved mu=mb")
		.save("plot.pdf");
	
}
