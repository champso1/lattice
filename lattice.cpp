#include <random>
#include <print>
#include <execution>
#include <ranges>
#include <fstream>
#include <iomanip>
#include <limits>

constexpr size_t N = 20; // lattice size
constexpr double a = 1.0/2.0; // lattice spacing
constexpr double eps = 1.4; // acceptance parameter
constexpr size_t N_cor = 50; // number of iterations between measuring
constexpr size_t N_cf = 10000; // number of configurations/paths
constexpr size_t N_bootstrap = 100; // number of bootstrap configurations

using grid_type = std::vector<double>;
using G_type = std::vector<grid_type>;
namespace rv = std::views;

template <typename T, size_t... N>
constexpr T _power_impl(T in, std::integer_sequence<size_t,N...>)
{
	return (((void)N, in) * ...);
}

template <size_t N, typename T>
constexpr T power(T in)
{
	if constexpr (N == 1)
		return in;
	return _power_impl(in, std::make_integer_sequence<size_t,N>{});
 }

static std::random_device rd;
static std::mt19937 gen(rd());
static std::uniform_real_distribution<> uniform_dist(0.,1.);
static double gen_rand(double min, double max)
{
	return min + (max-min)*uniform_dist(gen);
}

// returns the value of S for the path x at index j
static double S(int j, grid_type const& x);

// updates the path x
static void update(grid_type& x);

// propagators
static double compute_G(grid_type const& x, int n); // sink/source = x

// actual algorithm to compute the expectation value of the propagator G
template <typename TCallable>
static G_type MCaverage(TCallable&& G);


// computes the mean over the columns of a 2D array, similar to np.mean(G, axis=0)
static std::vector<double> column_mean(std::vector<std::vector<double>> const& G) {
	auto cols = G.front().size();
	
	std::vector<double> sum(cols, 0.0);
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
static std::vector<double> column_std(std::vector<std::vector<double>> const& G) {
	auto rows = G.size();
	auto cols = G.front().size();
	
	auto G_mean = column_mean(G);

	std::vector<double> var(cols, 0.0);
    for (const auto& row : G) {
        for (std::size_t j=0; j<cols; ++j) {
            double d = row[j] - G_mean[j];
            var[j] += power<2>(d);
        }
	}
	
	std::vector<double> sd(cols, 0.0);
    for (std::size_t j=0; j<cols; ++j)
        sd[j] = std::sqrt(var[j]/rows);
    return sd;
}

// computes the dE array from the G_avg array
// dE is an array of size N-1 since we avoid the endpoint
std::vector<double> compute_dE(std::vector<double> const& G_mean) {
	
    return G_mean
		| rv::adjacent_transform<2>(
			[](double g0, double g1) {
				return std::log(std::abs(g0/g1))/a;
			})
		| std::ranges::to<std::vector>();
}

int main()
{
	auto G = MCaverage(compute_G);
	auto G_mean = column_mean(G);
	auto dE = compute_dE(G_mean);

	G_type dE_bt(N_bootstrap, std::vector<double>(N-1, 0.0));
	for (size_t i=0; i<N_bootstrap; ++i) {
	    G_type G_bt(N_cf, std::vector<double>(N, 0.0));
		for (size_t j=0; j<N_cf; ++j)
			std::ranges::copy(G[std::floor(gen_rand(0, N_cf))], G_bt[j].begin());
		auto G_bt_mean = column_mean(G_bt);
		auto dE_bt_i = compute_dE(G_bt_mean);
		std::ranges::copy(dE_bt_i, dE_bt[i].begin());
	}
	auto dE_errors = column_std(dE_bt);

	std::print("N={}, N_cf={}, N_bootstrap={}\n", N, N_cf, N_bootstrap);
	std::print("G size: ({},{})\n",      G.size(), G.front().size());
	std::print("G_mean size: ({})\n",    G_mean.size());
	std::print("dE size: ({})\n",        dE.size());
	std::print("dE_bt size: ({},{})\n",  dE_bt.size(), dE_bt.front().size());
	std::print("dE_errors size: ({})\n", dE_errors.size());

	auto X = rv::iota(size_t{1}, dE_errors.size()-1) | rv::transform([](size_t x){ return a*x; });
	std::span<double> y(dE.begin()+1, dE.end()-1);
	std::span<double> yerr(dE_errors.begin()+1, dE_errors.end()-1);

	std::ofstream outfile("data.dat");
	outfile << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10);
	for (size_t i=0; i<X.size(); ++i)
		outfile << X[i] << ' ' << y[i] << ' ' << yerr[i] << '\n';
}

static double S(int j, grid_type const& x)
{
	auto jp = (j+1)%N;
	auto jm = (j+N-1)%N;
	return a*x[j]*x[j]/2.0 + x[j]*(x[j] - x[jp] - x[jm])/a;
}

static void update(grid_type& x)
{
	for (size_t j=0; j<N; ++j) {
		auto oldx = x[j];
		auto oldSj = S(j,x);
		x[j] += gen_rand(-eps,eps);
		auto dS = S(j,x) - oldSj;
		if (dS>0.0 and std::exp(-dS)<gen_rand(0.0,1.0))
			x[j] = oldx;
	}
}

static double compute_G(grid_type const& x, int n)
{
	double res{};
	for (size_t j=0; j<N; ++j)
		res += x[j]*x[(j+n)%N];
	return res/N;
}

template <typename TCallable>
static G_type MCaverage(TCallable&& Gfunc)
{
	std::vector<double> x(N, 0.0);

	for ([[maybe_unused]] size_t j=0; j<5*N_cor; ++j)
		update(x);

	std::vector<std::vector<double>> G(N_cf, std::vector<double>(N, 0.0));
	for (size_t alpha=0; alpha<N_cf; ++alpha) {
		for ([[maybe_unused]] size_t j=0; j<N_cor; ++j)
			update(x);

		for (size_t n=0; n<N; ++n)
			G[alpha][n] = Gfunc(x, n);
	}

	return G;
}
