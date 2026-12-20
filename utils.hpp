#include <string_view>
#include <vector>
#include <random>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <ranges>

#include <Eigen/Eigen>

namespace lattice
{
	namespace
	{
		inline constexpr char const* ANSI_COLOR_RED =         "\x1b[31m";
		inline constexpr char const* ANSI_COLOR_GREEN =       "\x1b[32m";
		inline constexpr char const* ANSI_COLOR_YELLOW =      "\x1b[33m";
		inline constexpr char const* ANSI_COLOR_BLUE =        "\x1b[34m";
		inline constexpr char const* ANSI_COLOR_MAGENTA =     "\x1b[35m";
		inline constexpr char const* ANSI_COLOR_CYAN =        "\x1b[36m";
		inline constexpr char const* ANSI_COLOR_RESET =       "\x1b[0m";
		inline constexpr char const* ANSI_LINEFEED_CLEAR =    "\033[2K";
		inline constexpr std::string_view loading_block("█");
	}
	
	using dvec = std::vector<double>;
	using dvec2 = std::vector<dvec>;
	using cd   = std::complex<double>;
	using Mat3 = Eigen::Matrix3cd;
	using Mat3vec = std::vector<Eigen::Matrix3cd>;
	using Mat3vec2 = std::vector<Mat3vec>;
	
	template <typename T, size_t... N>
	inline constexpr T _power_impl(T in, std::integer_sequence<size_t,N...>)
	{
		return (((void)N, in) * ...);
	}

	template <size_t N, typename T>
	inline constexpr T power(T in)
	{
		if constexpr (N == 0)
			return T(1);
		else if constexpr (N == 1)
			return in;
		else 
			return _power_impl(in, std::make_integer_sequence<size_t,N>{});
	}

	void log_iterations(size_t val, size_t end, std::string_view name);
	inline void finish_log_iterations()
	{
		std::cout << std::endl << std::flush;
	}

	template <typename TContainer>
	concept RangeContainer = std::ranges::range<TContainer> || std::ranges::view<TContainer>;
	
	template <RangeContainer TContainer>
	std::string vec_to_str(TContainer const& vec, std::string const& delim=", ")
	{
	    std::ostringstream ss{};
		auto it = std::ranges::begin(vec);
		auto end = std::ranges::end(vec);

		ss << std::setprecision(10) << std::scientific;
		if (it != end) {
			ss << *it;
			++it;
		}

		for (; it != end; ++it)
			ss << delim << *it;

		return ss.str();
	}


	inline std::mt19937 gen(std::random_device{}());
	
	// generates random double uniformly between min-max
	inline double gen_rand_uniform(double min, double max)
	{
		static std::uniform_real_distribution<> uniform_dist(0.,1.);
		return min + (max-min)*uniform_dist(gen);
	}

	// generates random double between 0-1 normal distribution
	inline double gen_rand_normal()
	{
		static std::normal_distribution<> normal_dist(0.,1.);
		return normal_dist(gen);
	}
}
