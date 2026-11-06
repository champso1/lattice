#include "lattice.hpp"
using namespace lattice;

#include <chrono>
#include <print>

Mat3 calc_gamma_improved_old(Mat3vec const& x, Site const& site, int mu)
{
	auto calc_plaq_contribs = [&x](int mu, int nu, Site const& site) -> Mat3 {
		Mat3 plaq_contribs = Mat3::Zero();

		plaq_contribs += // plaquette above
			x[site.plus(1,mu).to_idx(nu)] *
			x[site.plus(1,nu).to_idx(mu)].adjoint() *
			x[site.to_idx(nu)].adjoint();
		plaq_contribs += // plaquette below
			x[site.plus(1,mu).minus(1,nu).to_idx(nu)].adjoint() *
			x[site.minus(1,nu).to_idx(mu)].adjoint() *
			x[site.minus(1,nu).to_idx(nu)];

		return plaq_contribs;
	};
	auto calc_rect_contribs = [&x](int mu, int nu, Site const& site) -> Mat3 {
		Mat3 rect_contribs = Mat3::Zero();
			
		rect_contribs += // rectangle above
			x[site.plus(1,mu).to_idx(nu)] *
			x[site.plus(1,mu).plus(1,nu).to_idx(nu)] *
			x[site.plus(2,nu).to_idx(mu)].adjoint() *
			x[site.plus(1,nu).to_idx(nu)].adjoint() *
			x[site.to_idx(nu)].adjoint();
		rect_contribs += // rectangle below
			x[site.plus(1,mu).minus(1,nu).to_idx(nu)].adjoint() *
			x[site.plus(1,mu).minus(2,nu).to_idx(nu)].adjoint() *
			x[site.minus(2,nu).to_idx(mu)].adjoint() *
			x[site.minus(2,nu).to_idx(nu)] *
			x[site.minus(1,nu).to_idx(nu)];
		rect_contribs += // top left of rectangle
			x[site.plus(1, mu).to_idx(mu)] *
			x[site.plus(2, mu).minus(1, nu).to_idx(nu)].adjoint() *
			x[site.plus(1, mu).minus(1, nu).to_idx(mu)].adjoint() *
			x[site.minus(1, nu).to_idx(mu)].adjoint() *
			x[site.minus(1, nu).to_idx(nu)];
		rect_contribs += // top right of rectangle
			x[site.plus(1, mu).minus(1, nu).to_idx(nu)].adjoint() *
			x[site.minus(1, nu).to_idx(mu)].adjoint() *
			x[site.minus(1, mu).minus(1, nu).to_idx(mu)].adjoint() *
			x[site.minus(1, mu).minus(1, nu).to_idx(nu)] *
			x[site.minus(1, mu).to_idx(mu)];
		rect_contribs += // bottom left of rectangle
			x[site.plus(1, mu).to_idx(mu)] *
			x[site.plus(2, mu).to_idx(nu)] *
			x[site.plus(1, mu).plus(1, nu).to_idx(mu)].adjoint() *
			x[site.plus(1, nu).to_idx(mu)].adjoint() *
			x[site.to_idx(nu)].adjoint();
		rect_contribs += // bottom right of rectangle
			x[site.plus(1, mu).to_idx(nu)] *
			x[site.plus(1, nu).to_idx(mu)].adjoint() *
			x[site.minus(1, mu).plus(1, nu).to_idx(mu)].adjoint() *
			x[site.minus(1, mu).to_idx(nu)].adjoint() *
			x[site.minus(1, mu).to_idx(mu)];
			
		return rect_contribs;
	};
		
	Mat3 gamma = Mat3::Zero();
	for (size_t nu=0; nu<N_dim_dirs; ++nu) {
		if (nu == static_cast<size_t>(mu))
			continue;
		gamma += (5./3.)*calc_plaq_contribs(mu, nu, site)/power<4>(mu0);
		gamma -= (1./12.)*(calc_rect_contribs(mu, nu, site))/power<6>(mu0);
				
	}
	return gamma;
}

int main()
{
	{
		Mat3vec x(num_links, Mat3::Zero());
		Site site{1, 2, 3, 4};
		auto t0 = std::chrono::high_resolution_clock::now();
		for (size_t i=0; i<100000; ++i)
			calc_gamma_improved_old(x, site, 1);
		auto tf = std::chrono::high_resolution_clock::now();
		std::chrono::duration<double, std::milli> millisecs = tf-t0;

		std::println("Time for 100000 calls of old function: {}", millisecs.count());
	}
	{
		Mat3vec x(num_links, Mat3::Zero());
		Site site{1, 2, 3, 4};
		auto t0 = std::chrono::high_resolution_clock::now();
		for (size_t i=0; i<100000; ++i)
			calc_gamma_improved(x, site, 1);
		auto tf = std::chrono::high_resolution_clock::now();
		std::chrono::duration<double, std::milli> millisecs = tf-t0;

		std::println("Time for 100000 calls of new function: {}", millisecs.count());
	}
}
