#include "lattice.hpp"

#include <algorithm>
#include <cstdlib>
#include <execution>
#include <random>
#include <filesystem>
#include <stdexcept>
#include <ranges>
namespace rv = std::views;

// utils
namespace lattice
{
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
		return std::sqrt(var/(v.size()-1))/std::sqrt(v.size());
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

}

namespace lattice
{

	// computes the dE array from the G_avg array
	// dE is an array of size N-1 since we avoid the endpoint
	dvec compute_dE(std::vector<double> const& G_mean) {
		using namespace consts;
		
		return G_mean
			| rv::adjacent_transform<2>(
				[](double g0, double g1) {
					return std::log(std::abs(g0/g1))/a;
				})
			| std::ranges::to<dvec>();
	}

	double S1(int j, dvec const& x)
	{
		using namespace consts;
		
		auto jp = (j+1)%N;
		auto jm = (j+N-1)%N;
		return a*x[j]*x[j]/2.0 + x[j]*(x[j] - x[jp] - x[jm])/a;
	}
	double S2(int j, dvec const& x)
	{
		using namespace consts;
		
		auto jp1 = (j+1)%N;
		auto jm1 = (j+N-1)%N;
		auto jp2 = (j+2)%N;
		auto jm2 = (j+N-2)%N;
		return ((30.0 + 12.0*a*a)*power<2>(x[j]) + x[j]*(2.0*x[jp2] - 32.0*x[jp1] - 32.0*x[jm1] + 2.0*x[jm2]))/(24.0*a);
	}

	double S3(int j, dvec const& x)
	{
		using namespace consts;
		
		auto jp = (j+1)%N;
		auto jm = (j+N-1)%N;
		return m*x[j]*(-24.*x[jm] + (24. + 12.*a*a*w0*w0 + power<4>(a)*power<4>(w0))*x[j] - 24.*x[jp])/(24.*a);
	}
	double S4(int j, dvec const& x)
	{
		using namespace consts;
		
		auto jp = (j+1)%N;
		auto jm = (j+N-1)%N;
		return (m*x[j]*(-96.*x[jm] + 4.*(24. + a*a*w0*w0*(12. + a*w0*(-6.*c + a*w0)))*x[j] + a*a*c*m*power<3>(w0)*(48. + a*a*w0*w0*(16. + 3*a*c*w0))*power<3>(x[j]) + 16.*power<4>(a)*c*c*m*m*power<6>(w0)*power<5>(x[j]) - 96.*x[jp]))/(96.*a);
	}


	double compute_G(dvec const& x, int n)
	{
		using namespace consts;
		
		double res{};
		for (size_t j=0; j<N; ++j)
			res += x[j]*x[(j+n)%N];
		return res/N;
	}
	double compute_G2(dvec const& x, int n)
	{
		using namespace consts;
		
		double res{};
		for (size_t j=0; j<N; ++j)
			res += power<3>(x[j])*power<3>(x[(j+n)%N]);
		return res/N;
	}
}	


namespace lattice
{
	namespace
	{
		Mat3vec random_matrices{};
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
			H += eps*gen_rand_uniform(-1.0,1.0)*0.5*lam[a];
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
		using namespace consts_gluon;
		
		auto lam = gell_mann();
		for ([[maybe_unused]] size_t i=0; i<N_random_matrices; ++i) {
			random_matrices.emplace_back(random_su3(eps_su3, lam));
		}
		for (size_t i=0; i<N_random_matrices; ++i) {
			random_matrices.emplace_back(random_matrices[i].adjoint());
		}
	}
	
	Mat3 const& get_random_su3_matrix()
	{
		static std::uniform_int_distribution<size_t> dist(0, random_matrices.size()-1);
		return random_matrices[dist(gen)];
	}

	int Site::to_idx(int mu) const
	{
		using namespace consts_gluon;
		
		size_t idx = 0;
		std::array<size_t, N_dim_grid> points{x, y, z, t};
		for (size_t i=0; i<N_dim_grid; ++i)
			idx += points[i]*grid_strides[i];
		return idx+mu;
	}
	
	Site Site::plus(int amount, int mu) const
	{
		using namespace consts_gluon;
		
		switch (mu)
		{
			case 0: return Site{(x+amount)%Lsize, y, z, t}; break;
			case 1: return Site{x, (y+amount)%Lsize, z, t}; break;
			case 2: return Site{x, y, (z+amount)%Lsize, t}; break;
			case 3: return Site{x, y, z, (t+amount)%Lsize}; break;
			default:
				throw std::runtime_error("mu/nu must be between 0-3");
		}
	}
	
	Site Site::minus(int amount, int mu) const
	{
		using namespace consts_gluon;
		
		switch (mu)
		{
			case 0: return Site{(x+Lsize-amount)%Lsize, y, z, t}; break;
			case 1: return Site{x, (y+Lsize-amount)%Lsize, z, t}; break;
			case 2: return Site{x, y, (z+Lsize-amount)%Lsize, t}; break;
			case 3: return Site{x, y, z, (t+Lsize-amount)%Lsize}; break;
			default:
				throw std::runtime_error("mu/nu must be between 0-3");
		}
	}

	double wilson_loop(Mat3vec const& x)
	{
		using namespace consts_gluon;
		
		static constexpr double norm_fac = grid_size*6;
			
	    auto gp = rv::iota(size_t{0}, Lsize);

		double w = 0;
		for (auto [xx,yy,zz,tt] : rv::cartesian_product(gp,gp,gp,gp)) {
			Site site{xx,yy,zz,tt};
			for (size_t mu=0; mu<N_dim_dirs; ++mu) {
				for (size_t nu=mu+1;nu<N_dim_dirs; ++nu) {
					Mat3 mat =
						x[site.to_idx(mu)] *
						x[site.plus(1,mu).to_idx(nu)] *
						x[site.plus(1,nu).to_idx(mu)].adjoint().eval() *
						x[site.to_idx(nu)].adjoint().eval();
					w += (mat).trace().real();
				}
			}
		}
		return (1.0/3.0)*w/norm_fac;
	}

	double wilson_loop_rect(Mat3vec const& x)
	{
		using namespace consts_gluon;
		
		static constexpr double norm_fac = grid_size*6;
			
	    auto gp = rv::iota(size_t{0}, Lsize);

		double w = 0;
		for (auto [xx,yy,zz,tt] : rv::cartesian_product(gp,gp,gp,gp)) {
			Site site{xx,yy,zz,tt};
			for (size_t mu=0; mu<N_dim_dirs; ++mu) {
				for (size_t nu=mu+1;nu<N_dim_dirs; ++nu) {
					Mat3 mat =
						x[site.to_idx(mu)] *
						x[site.plus(1,mu).to_idx(mu)] *
						x[site.plus(1,mu).plus(1,mu).to_idx(nu)] *
						x[site.plus(1,nu).plus(1,mu).to_idx(mu)].adjoint().eval() *
						x[site.plus(1,nu).to_idx(mu)].adjoint().eval() *
						x[site.to_idx(nu)].adjoint().eval();
					w += (mat).trace().real();
				}
			}
		}
		return (1.0/3.0)*w/norm_fac;
	}
	

	Mat3 calc_gamma(Mat3vec const& x, Site const& site, int mu)
	{
		using namespace consts_gluon;
		
		Mat3 gamma = Mat3::Zero();
		for (size_t nu=0; nu<N_dim_dirs; ++nu) {
			if (nu == static_cast<size_t>(mu))
				continue;
			gamma +=
				x[site.plus(1,mu).to_idx(nu)] *
				x[site.plus(1,nu).to_idx(mu)].adjoint().eval() *
				x[site.to_idx(nu)].adjoint()
				+
				x[site.plus(1,mu).minus(1,nu).to_idx(nu)].adjoint() *
				x[site.minus(1,nu).to_idx(mu)].adjoint().eval() *
				x[site.minus(1,nu).to_idx(nu)];
		}
		return gamma;
	}

	Mat3 calc_gamma_improved(Mat3vec const& x, Site const& site, int mu)
	{
		using namespace consts_gluon;
		
		auto calc_plaq_contribs = [&x](int mu, int nu, Site const& site) -> Mat3 {
			Mat3 plaq_contribs = Mat3::Zero();

			plaq_contribs += // plaquette above
				x[site.plus(1,mu).to_idx(nu)] *
				x[site.plus(1,nu).to_idx(mu)].adjoint().eval() *
				x[site.to_idx(nu)].adjoint();
			plaq_contribs += // plaquette below
				x[site.plus(1,mu).minus(1,nu).to_idx(nu)].adjoint() *
				x[site.minus(1,nu).to_idx(mu)].adjoint().eval() *
				x[site.minus(1,nu).to_idx(nu)];

			return plaq_contribs;
		};
		auto calc_rect_contribs = [&x](int mu, int nu, Site const& site) -> Mat3 {
			Mat3 rect_contribs = Mat3::Zero();
			
			rect_contribs += // rectangle above
				x[site.plus(1,mu).to_idx(nu)] *
				x[site.plus(1,mu).plus(1,nu).to_idx(nu)] *
				x[site.plus(2,nu).to_idx(mu)].adjoint().eval() *
				x[site.plus(1,nu).to_idx(nu)].adjoint().eval() *
				x[site.to_idx(nu)].adjoint().eval();
			rect_contribs += // rectangle below
				x[site.plus(1,mu).minus(1,nu).to_idx(nu)].adjoint() *
				x[site.plus(1,mu).minus(2,nu).to_idx(nu)].adjoint().eval() *
				x[site.minus(2,nu).to_idx(mu)].adjoint().eval() *
				x[site.minus(2,nu).to_idx(nu)] *
				x[site.minus(1,nu).to_idx(nu)];
			rect_contribs += // top left of rectangle
				x[site.plus(1, mu).to_idx(mu)] *
				x[site.plus(2, mu).minus(1, nu).to_idx(nu)].adjoint().eval() *
				x[site.plus(1, mu).minus(1, nu).to_idx(mu)].adjoint().eval() *
				x[site.minus(1, nu).to_idx(mu)].adjoint().eval() *
				x[site.minus(1, nu).to_idx(nu)];
			rect_contribs += // top right of rectangle
				x[site.plus(1, mu).minus(1, nu).to_idx(nu)].adjoint() *
				x[site.minus(1, nu).to_idx(mu)].adjoint().eval() *
				x[site.minus(1, mu).minus(1, nu).to_idx(mu)].adjoint().eval() *
				x[site.minus(1, mu).minus(1, nu).to_idx(nu)] *
				x[site.minus(1, mu).to_idx(mu)];
			rect_contribs += // bottom left of rectangle
			    x[site.plus(1, mu).to_idx(mu)] *
				x[site.plus(2, mu).to_idx(nu)] *
				x[site.plus(1, mu).plus(1, nu).to_idx(mu)].adjoint().eval() *
				x[site.plus(1, nu).to_idx(mu)].adjoint().eval() *
				x[site.to_idx(nu)].adjoint().eval();
			rect_contribs += // bottom right of rectangle
				x[site.plus(1, mu).to_idx(nu)] *
				x[site.plus(1, nu).to_idx(mu)].adjoint().eval() *
				x[site.minus(1, mu).plus(1, nu).to_idx(mu)].adjoint().eval() *
				x[site.minus(1, mu).to_idx(nu)].adjoint().eval() *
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

	void update_gluon(Mat3vec& x)
	{
		using namespace consts_gluon;
		namespace rv = std::views;

		// gp for grid points
		auto gp = rv::iota(size_t{0}, Lsize);

		for (auto [xx,yy,zz,tt] : rv::cartesian_product(gp,gp,gp,gp)) {
			for (size_t mu=0; mu<4; ++mu) {
				Site site{xx,yy,zz,tt};
				size_t j = site.to_idx(mu);
			
				Mat3 gamma = calc_gamma(x, site, mu);
			
				for (size_t h=0; h<N_hits; ++h) {
					Mat3 oldU = x[j]; // store old

					Mat3 proposed_su3_matrix = get_random_su3_matrix(); // grab random su(3) matrix
					x[j] = proposed_su3_matrix*x[j]; // go ahead and update U -> MU

					double dS = -beta_mu0/3 * ((x[j]-oldU)*gamma).trace().real();
					if (dS>0.0 and std::exp(-dS)<gen_rand_uniform(0.0,1.0))
						x[j] = oldU;
				}
			}
		}
	}

	void update_gluon_improved(Mat3vec& x)
	{
		using namespace consts_gluon;
		namespace rv = std::views;

		// gp for grid points
		auto gp = rv::iota(size_t{0}, Lsize);

		for (auto [xx,yy,zz,tt] : rv::cartesian_product(gp,gp,gp,gp)) {
			for (size_t mu=0; mu<4; ++mu) {
				Site site{xx,yy,zz,tt};
				size_t j = site.to_idx(mu);
			
				Mat3 gamma = calc_gamma_improved(x, site, mu);
			
				for (size_t h=0; h<N_hits; ++h) {
					Mat3 oldU = x[j]; // store old

					Mat3 proposed_su3_matrix = get_random_su3_matrix(); // grab random su(3) matrix
					x[j] = proposed_su3_matrix*x[j]; // go ahead and update U -> MU

					double dS = -beta/3 * ((x[j]-oldU)*gamma).trace().real();
					if (dS>0.0 and std::exp(-dS)<gen_rand_uniform(0.0,1.0))
						x[j] = oldU;
				}
			}
		}
	}

	std::pair<dvec,dvec> mcaverage_gluon_from_file(std::filesystem::path const& file)
	{
		using namespace consts_gluon;
		namespace fs = std::filesystem;
		
		if (file.empty())
			throw std::runtime_error("file cannot be empty");
		if (!fs::exists(file))
			throw std::runtime_error("file must exist");
		
		std::ifstream infile(file, std::ios::binary);
		size_t n_configs;
		infile.read(reinterpret_cast<char*>(&n_configs), sizeof n_configs);

		static constexpr size_t bytes_per_mat = sizeof(std::complex<double>) * 9;
		
		auto read_next_config = [&infile]() {
			Mat3vec x(num_links, Mat3::Zero());
			for (Mat3& mat : x)
				infile.read(reinterpret_cast<char*>(mat.data()), bytes_per_mat);
			return x;
		};
		
		dvec W_plaq(n_configs, 0.0), W_rect(n_configs, 0.0);
		for (size_t alpha=0; alpha<n_configs; ++alpha) {
			log_iterations(alpha+1, n_configs, "configuration loops");

			// should actually grab this from file though
			Mat3vec x = read_next_config();
			
			W_plaq[alpha] = wilson_loop(x);
			W_rect[alpha] = wilson_loop_rect(x);
		}
		finish_log_iterations();
	
		return std::make_pair(W_plaq, W_rect);
	}

	std::pair<dvec,dvec2> calc_wrt(Mat3vec const& x)
	{
		using namespace consts_gluon;
		
		using rconfig_type = std::tuple<size_t,size_t,size_t>;
		
		auto [rvals,rconfigs] = ([]() -> std::pair<dvec,std::vector<rconfig_type>> {
			auto rs = rv::iota(size_t{0},Lsize/2+1);
			dvec rvals{};
			std::vector<rconfig_type> rconfigs{};
			for (auto [rx,ry,rz] : rv::cartesian_product(rs,rs,rs) | rv::drop(1)) {
				double r = std::sqrt(rx*rx + ry*ry + rz*rz);
				if (r > 4.0)
					continue;
				rconfigs.emplace_back(std::make_tuple(rx,ry,rz));
				rvals.emplace_back(r);
			}
			return std::make_pair(rvals, rconfigs);
		})();
		auto rsize = rvals.size();
		auto tsize = Lsize/2;
		
		dvec2 wrts(rsize, dvec(tsize, 0.0));

		auto gen_R = [&x](Site site, rconfig_type rconfig) -> Mat3 {
		    Mat3 R = Mat3::Identity();
			// TODO: find some perhaps templated way to write this
			// so that it can be unrolled by the compiler
			// and not look disgusting like this
			for (size_t r=0; r<std::get<0>(rconfig); ++r) {
				R = R*x[site.to_idx(0)];
				site = site.plus(1,0);
			}
			for (size_t r=0; r<std::get<1>(rconfig); ++r) {
				R = R*x[site.to_idx(1)];
				site = site.plus(1,1);
			}
			for (size_t r=0; r<std::get<2>(rconfig); ++r) {
				R = R*x[site.to_idx(2)];
				site = site.plus(1,2);
			}
		    
			return R;
		};
		auto gen_T = [&x](Site site, size_t t) -> Mat3 {
			Mat3 T = Mat3::Identity();
			for (size_t i=0; i<t; ++i) {
				T = T*x[site.to_idx(3)];
				site = site.plus(1,3);
			}
			return T;
		};
		auto gp = rv::iota(size_t{0}, Lsize);
		auto tvals = rv::iota(size_t{1}) | rv::take(tsize);
		for (auto [xx,yy,zz,tt] : rv::cartesian_product(gp,gp,gp,gp)) {
			Site site{xx,yy,zz,tt};
			for (auto [r,rconfig] : rv::enumerate(rconfigs)) {
				for (auto [t,tval] : rv::enumerate(tvals)) {
					Mat3 mat = Mat3::Identity();
					auto [rx,ry,rz] = rconfig;
					Site rsite = site.plus(rx,0).plus(ry,1).plus(rz,2);
						
					mat *= gen_R(site, rconfig);
				    mat *= gen_T(rsite, tval);
					mat *= gen_R(site.plus(tval,3), rconfig).adjoint();
					mat *= gen_T(site, tval).adjoint();

					// bruh...
					auto r_idx = static_cast<std::size_t>(r);
					auto t_idx = static_cast<std::size_t>(t);
					wrts[r_idx][t_idx] += (1./3.)*mat.real().trace();
				}
			}
		}

		for (auto& row : wrts) {
			for (double& val : row)
				val /= grid_size;
		}

		return std::make_pair(rvals,wrts);
	}

	std::pair<dvec,std::vector<dvec2>> potential(std::filesystem::path const& file)
	{
		using namespace consts_gluon;
		namespace fs = std::filesystem;
		
		if (file.empty())
			throw std::runtime_error("file cannot be empty");
		if (!fs::exists(file))
			throw std::runtime_error("file must exist");

		std::ifstream infile(file, std::ios::binary);
		size_t n_configs;
		infile.read(reinterpret_cast<char*>(&n_configs), sizeof n_configs);

		static constexpr size_t bytes_per_mat = sizeof(std::complex<double>) * 9;
		
		auto read_next_config = [&infile]() {
			Mat3vec x(num_links, Mat3::Zero());
			for (Mat3& mat : x)
				infile.read(reinterpret_cast<char*>(mat.data()), bytes_per_mat);
			return x;
		};

		dvec rvals{};
		std::vector<dvec2> wrts{};
		
		for (size_t alpha=0; alpha<n_configs; ++alpha) {
			log_iterations(alpha+1, n_configs, "configuration loops");

			Mat3vec x = read_next_config();

			auto [_rvals,wrt] = calc_wrt(x);
			rvals = _rvals;
			wrts.emplace_back(wrt);
		}
		finish_log_iterations();

		return std::make_pair(rvals,wrts);
	}


	void smear_configurations(std::filesystem::path const& old_file, std::filesystem::path const& new_file)
	{
		using namespace consts_gluon;
		namespace fs = std::filesystem;
		
		if (old_file.empty())
			throw std::runtime_error("file cannot be empty");
		if (!fs::exists(old_file))
			throw std::runtime_error("file must exist");

		std::ifstream infile(old_file, std::ios::binary);
		size_t n_configs;
		infile.read(reinterpret_cast<char*>(&n_configs), sizeof n_configs);

		static constexpr size_t bytes_per_mat = sizeof(std::complex<double>) * 9;
		
		auto read_next_config = [&infile]() {
			Mat3vec x(num_links, Mat3::Zero());
			for (Mat3& mat : x)
				infile.read(reinterpret_cast<char*>(mat.data()), bytes_per_mat);
			return x;
		};

		std::ofstream outfile(new_file, std::ios::binary);
		outfile.write(reinterpret_cast<char const*>(&n_configs), sizeof n_configs);

		auto gp = rv::iota(size_t{0}, Lsize);
		for (size_t alpha=0; alpha<n_configs; ++alpha) {
			log_iterations(alpha+1, n_configs, "smearing configurations");
			Mat3vec x = read_next_config();

		    for (size_t i=0; i<smear_n; ++i) {
				Mat3vec x_smeared = x;

				for (auto [xx,yy,zz,tt] : rv::cartesian_product(gp,gp,gp,gp)) {
					Site site{xx,yy,zz,tt};
					for (size_t mu=0; mu<3; ++mu) {
						Mat3 smeared = Mat3::Zero();
						for (size_t rho=0; rho<3; ++rho) {
							if (rho == mu)
								continue;
							
							smeared +=
								x[site.to_idx(rho)] *
								x[site.plus(1,rho).to_idx(mu)] *
								x[site.plus(1, mu).to_idx(rho)].adjoint().eval()
							
								- 2.0*mu0*mu0*x[site.to_idx(mu)] +
							
								x[site.minus(1, rho).to_idx(rho)].adjoint() *
								x[site.minus(1, rho).to_idx(mu)]*
								x[site.minus(1, rho).plus(1, mu).to_idx(rho)];
						}
							
						x_smeared[site.to_idx(mu)] = x[site.to_idx(mu)] + smear_eps/(mu0*mu0)*smeared;
					}
				}
				x = std::move(x_smeared);
			}

			for (Mat3& mat : x)
				outfile.write(reinterpret_cast<char const*>(mat.data()), bytes_per_mat);
		}
		finish_log_iterations();
	}
}
