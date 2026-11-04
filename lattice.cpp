#include "lattice.hpp"

#include <algorithm>
#include <cstdlib>
#include <execution>
#include <random>
#include <ranges>
#include <stdexcept>
namespace rv = std::views;

namespace lattice
{
	namespace
	{
		Mat3vec random_matrices{};
	}

	void log_iterations(size_t val, size_t end, std::string_view name)
	{
	    double ratio = static_cast<double>(val)/static_cast<double>(end);
		int num_blocks = static_cast<int>(ratio*50.0);
		std::string blocks{};
		for (int i=0; i<num_blocks; ++i)
			blocks += loading_block;

		std::string all_text = std::format("\r{}: Iteration {:0>2}/{} ({: >3}%) [{: <50}]",
			name,
			val, end, static_cast<size_t>(ratio*100.0),
			blocks);
		std::cout << all_text << std::flush;
	}


	double row_mean(dvec const& v)
	{
		double m = 0.0;
		for (double _v : v)
			m += _v;
		return m/v.size();
	}
	
	double row_std(dvec const& v)
	{
		double m = row_mean(v);
		double var = 0.0;
		for (size_t i=0; i<v.size(); ++i)
			var += power<2>(v[i] - m);
		return std::sqrt(var/v.size());
	}
	

	// computes the mean over the columns of a 2D array, similar to np.mean(G, axis=0)
	dvec column_mean(dvec2 const& G) {
		auto cols = G.front().size();
	
		dvec sum(cols, 0.0);
		for (auto const& row : G) {
			for (size_t j=0; j<cols; ++j)
				sum[j] += row[j];
		}
		auto rows = G.size();
		std::for_each(std::execution::par,
			sum.begin(), sum.end(),
			[rows](double& x){ x /= rows; });
    
		return sum;
	}

	// computes the standard deviation over the columns of a 2D array, similar to np.std(G, axis=0)
	dvec column_std(dvec2 const& G) {
		auto rows = G.size();
		auto cols = G.front().size();
	
		auto G_mean = column_mean(G);

		dvec var(cols, 0.0);
		for (const auto& row : G) {
			for (std::size_t j=0; j<cols; ++j) {
				double d = row[j] - G_mean[j];
				var[j] += power<2>(d);
			}
		}
	
		dvec sd(cols, 0.0);
		for (std::size_t j=0; j<cols; ++j)
			sd[j] = std::sqrt(var[j]/rows);
		return sd;
	}

	// computes the dE array from the G_avg array
	// dE is an array of size N-1 since we avoid the endpoint
	dvec compute_dE(std::vector<double> const& G_mean) {
	
		return G_mean
			| rv::adjacent_transform<2>(
				[](double g0, double g1) {
					return std::log(std::abs(g0/g1))/a;
				})
			| std::ranges::to<dvec>();
	}




	double S1(int j, dvec const& x)
	{
		auto jp = (j+1)%N;
		auto jm = (j+N-1)%N;
		return a*x[j]*x[j]/2.0 + x[j]*(x[j] - x[jp] - x[jm])/a;
	}
	double S2(int j, dvec const& x)
	{
		auto jp1 = (j+1)%N;
		auto jm1 = (j+N-1)%N;
		auto jp2 = (j+2)%N;
		auto jm2 = (j+N-2)%N;
		return ((30.0 + 12.0*a*a)*power<2>(x[j]) + x[j]*(2.0*x[jp2] - 32.0*x[jp1] - 32.0*x[jm1] + 2.0*x[jm2]))/(24.0*a);
	}

	double S3(int j, dvec const& x)
	{
		auto jp = (j+1)%N;
		auto jm = (j+N-1)%N;
		return m*x[j]*(-24.*x[jm] + (24. + 12.*a*a*w0*w0 + power<4>(a)*power<4>(w0))*x[j] - 24.*x[jp])/(24.*a);
	}
	double S4(int j, dvec const& x)
	{
		auto jp = (j+1)%N;
		auto jm = (j+N-1)%N;
		return (m*x[j]*(-96.*x[jm] + 4.*(24. + a*a*w0*w0*(12. + a*w0*(-6.*c + a*w0)))*x[j] + a*a*c*m*power<3>(w0)*(48. + a*a*w0*w0*(16. + 3*a*c*w0))*power<3>(x[j]) + 16.*power<4>(a)*c*c*m*m*power<6>(w0)*power<5>(x[j]) - 96.*x[jp]))/(96.*a);
	}


	double compute_G(dvec const& x, int n)
	{
		double res{};
		for (size_t j=0; j<N; ++j)
			res += x[j]*x[(j+n)%N];
		return res/N;
	}
	double compute_G2(dvec const& x, int n)
	{
		double res{};
		for (size_t j=0; j<N; ++j)
			res += power<3>(x[j])*power<3>(x[(j+n)%N]);
		return res/N;
	}
	

	constexpr std::array<Mat3, 8> gell_mann() {
		
		const cd I(0, 1);
		std::array<Mat3, 8> l;
		for (auto& m : l)
			m.setZero();
		
		l[0](0,1) = 1;   l[0](1,0) = 1;
		l[1](0,1) = -I;  l[1](1,0) = I;
		l[2](0,0) = 1;   l[2](1,1) = -1;
		l[3](0,2) = 1;   l[3](2,0) = 1;
		l[4](0,2) = -I;  l[4](2,0) = I;
		l[5](1,2) = 1;   l[5](2,1) = 1;
		l[6](1,2) = -I;  l[6](2,1) = I;
		
		double s = 1.0 / std::sqrt(3.0);
		
		l[7](0,0) = s;
		l[7](1,1) = s;
		l[7](2,2) = -2 * s;
		
		return l;
	}

	Mat3 random_su3(double eps, std::array<Mat3, 8> const& lam)
	{
		Mat3 H = Mat3::Zero();
		for (int a=0; a<8; ++a) {
			H += eps*gen_rand_normal()*0.5*lam[a];
		}

		// eigendecomposition (exactly unitary to rounding)
		Eigen::SelfAdjointEigenSolver<Mat3> es(H);
		Eigen::Vector3cd phase;
		for (int k=0; k<3; ++k)
			phase(k) = std::exp(cd(0, es.eigenvalues()(k)));
		return es.eigenvectors() * phase.asDiagonal() * es.eigenvectors().adjoint();
	}


	void generate_su3_matrices()
	{
		auto lam = gell_mann();
		for ([[maybe_unused]] size_t i=0; i<N_random_matrices; ++i) {
			random_matrices.emplace_back(random_su3(eps_su3, lam));
		}
		for (size_t i=0; i<N_random_matrices; ++i) {
			random_matrices.emplace_back(random_matrices[i].adjoint());
		}
	}
	
	Mat3vec const& su3_matrix_pool()
	{
		return random_matrices;
	}

	Mat3 const& get_random_su3_matrix()
	{
		static std::uniform_int_distribution<size_t> dist(0, random_matrices.size()-1);
		return random_matrices[dist(gen)];
	}

	double wilson_loop(Mat3vec const& x)
	{
		static constexpr double norm_fac = grid_size*6;

		// per-site sums followed by a serial reduction, so the result doesn't depend on thread scheduling
		std::vector<double> w_site(grid_size, 0.0);
		auto sites = rv::iota(size_t{0}, grid_size);
		std::for_each(std::execution::par, sites.begin(), sites.end(), [&](size_t s) {
			double w = 0.0;
			Mat3 lower, upper;
			for (size_t mu=0; mu<N_dim_dirs; ++mu) {
				for (size_t nu=mu+1; nu<N_dim_dirs; ++nu) {
					// tr(U_mu(s) U_nu(s+mu) U_mu(s+nu)^dag U_nu(s)^dag) = tr(lower * upper^dag)
					su3_mul<false, false>(lower, x[link_idx(s,mu)], x[link_idx(site_up[s][mu],nu)]);
					su3_mul<false, false>(upper, x[link_idx(s,nu)], x[link_idx(site_up[s][nu],mu)]);
					w += re_trace_prod_adj(lower, upper);
				}
			}
			w_site[s] = w;
		});

		double w = 0.0;
		for (double ws : w_site)
			w += ws;
		return (1.0/3.0)*w/norm_fac;
	}
}

