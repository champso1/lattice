/**
 *  @file gnuplot.hpp
 */

#pragma once

#include <concepts>
#include <cstdio>
#include <filesystem>
#include <format>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
  #define popen _popen
  #define pclose _pclose
#endif

namespace gp
{
	/**
	 *  @brief Represents any iterable container of "numeric" values
	 */
	template <typename R>
	concept NumericRange =
		std::ranges::forward_range<R> &&
		std::convertible_to<std::ranges::range_value_t<R>, double>;

	/**
	 *  @brief Quotes a string for gnuplot to handle other characters
	 */
	inline std::string quote(std::string_view s)
	{
		std::string out{"'"};
		for (char c : s) {
			if (c == '\'')
				out += '\'';
			out += c;
		}
		out += '\'';
		return out;
	}

	/**
	 *  @brief Represents info about one set of axis.
	 */
	struct Axis final
	{
		enum class Scale
		{
			UNSET,
			LINEAR,
			LOG
		};

		// An unset bound is left to gnuplot's autoscaling ('*').
		std::optional<double> min{}, max{};
		Scale scale{Scale::UNSET};

		bool has_range() const { return min.has_value() || max.has_value(); }
	};

	struct Plot final
	{
	public:
		enum class Type
		{
			SCATTER,
			PLOT,
			HISTO
		};

		Type plot_type;
		std::string title;
		std::vector<double> X, y;

		/**
		 *  @brief This plot's element of a `plot` command, e.g. `'-' with points title 'foo'`
		 */
		std::string get_plot_spec() const
		{
			std::string_view style{};
			switch (plot_type) {
				case Type::SCATTER: style = "points"; break;
				case Type::PLOT:    style = "lines";  break;
				case Type::HISTO:   style = "boxes";  break;
			}
			return std::format("'-' with {} {}",
				style,
				title.empty() ? std::string{"notitle"} : "title " + quote(title));
		}
		std::pair<std::vector<double> const&,std::vector<double> const&> get_plot_data() const { return {X, y}; }

		/**
		 *  @brief The inline data for this plot: one `x y` pair per line, terminated by `e`
		 */
		std::string get_data_block() const
		{
			std::string data{};
			for (std::size_t i=0; i<X.size(); ++i)
				std::format_to(std::back_inserter(data), "{} {}\n", X[i], y[i]);
			data += 'e';
			return data;
		}
	};

	/**
	 *  @brief Class to handle opening/closing gnuplot pipe and send commands
	 */
	class GnuplotPipe final
	{
	private:
		struct Deleter final
		{
			void operator()(FILE* fp){ if (fp) pclose(fp); }
		};
		std::unique_ptr<FILE, Deleter> _pipe;

	public:
		GnuplotPipe()
			: _pipe(popen("gnuplot -persist", "w"))
		{
			if (!_pipe)
				throw std::runtime_error("failed to open a pipe to gnuplot");
		}

		/**
		 *  @brief Sends a command (or line of data) verbatim, followed by a newline
		 */
		void run_command(std::string_view cmd) {
			std::fwrite(cmd.data(), 1, cmd.size(), _pipe.get());
			std::fputc('\n', _pipe.get());
			std::fflush(_pipe.get());
		}
	};

	class Plotter final
	{
	private:
		std::pair<Axis,Axis> _axes{};
		std::string _title{};
		std::vector<Plot> _plots{};
		std::string _outfile{};
		GnuplotPipe _gp_pipe{};

		static std::string format_range(Axis const& axis)
		{
			auto bound = [](std::optional<double> const& b) {
				return b ? std::format("{}", *b) : std::string{"*"};
			};
			return std::format("[{}:{}]", bound(axis.min), bound(axis.max));
		}

		static void add_axis_commands(std::vector<std::string>& cmds, Axis const& axis, char name)
		{
			if (axis.scale == Axis::Scale::LOG)
				cmds.emplace_back(std::format("set logscale {}", name));
			else if (axis.scale == Axis::Scale::LINEAR)
				cmds.emplace_back(std::format("unset logscale {}", name));
			if (axis.has_range())
				cmds.emplace_back(std::format("set {}range {}", name, format_range(axis)));
		}

	public:
		inline std::pair<Axis,Axis>& get_axes() { return _axes; }
		inline Axis& get_xaxis() { return _axes.first; }
		inline Axis& get_yaxis() { return _axes.second; }

		inline Plotter& set_xmin(double min) { _axes.first.min = min; return *this; }
		inline Plotter& set_xmax(double max) { _axes.first.max = max; return *this; }
		inline Plotter& set_ymin(double min) { _axes.second.min = min; return *this; }
		inline Plotter& set_ymax(double max) { _axes.second.max = max; return *this; }

		inline Plotter& set_xrange(std::pair<double,double> r) { return set_xmin(r.first).set_xmax(r.second); }
		inline Plotter& set_yrange(std::pair<double,double> r) { return set_ymin(r.first).set_ymax(r.second); }

		inline Plotter& set_logscale_x() { _axes.first.scale = Axis::Scale::LOG; return *this; }
		inline Plotter& set_logscale_y() { _axes.second.scale = Axis::Scale::LOG; return *this; }
		inline Plotter& set_linscale_x() { _axes.first.scale = Axis::Scale::LINEAR; return *this; }
		inline Plotter& set_linscale_y() { _axes.second.scale = Axis::Scale::LINEAR; return *this; }

		inline Plotter& set_title(std::string const& title) { _title = title; return *this; }

		std::vector<std::string> get_setup_commands() const
		{
			std::vector<std::string> cmds{};
			if (_outfile.empty())
				throw std::runtime_error("need an output file");
			cmds.emplace_back("set terminal pdfcairo enhanced notransparent");
			cmds.emplace_back(std::format("set output {}", quote(_outfile)));
			cmds.emplace_back(std::format("set title {}", quote(_title)));

			add_axis_commands(cmds, _axes.first, 'x');
			add_axis_commands(cmds, _axes.second, 'y');

			return cmds;
		}

		template <NumericRange RX, NumericRange RY>
		Plotter& scatter(RX&& X, RY&& y, std::string const& title="")
		{
			auto xs = std::ranges::to<std::vector<double>>(std::forward<RX>(X));
			auto ys = std::ranges::to<std::vector<double>>(std::forward<RY>(y));
			if (xs.size() != ys.size())
				throw std::invalid_argument(std::format(
					"scatter: X and y have different sizes ({} vs {})", xs.size(), ys.size()));

			_plots.emplace_back(Plot::Type::SCATTER, title, std::move(xs), std::move(ys));
			return *this;
		}

		template <NumericRange RX, NumericRange RY>
		Plotter& plot(RX&& X, RY&& y, std::string const& title="")
		{
			auto xs = std::ranges::to<std::vector<double>>(std::forward<RX>(X));
			auto ys = std::ranges::to<std::vector<double>>(std::forward<RY>(y));
			if (xs.size() != ys.size())
				throw std::invalid_argument(std::format(
					"plot: X and y have different sizes ({} vs {})", xs.size(), ys.size()));

			_plots.emplace_back(Plot::Type::PLOT, title, std::move(xs), std::move(ys));
			return *this;
		}


		/**
		 *  @brief Sets output as pdf, runs plot command
		 */
		void save(std::filesystem::path const& path)
		{
			if (_plots.empty())
				throw std::runtime_error("cannot save with no plots");

			_outfile = path.string();

			for (std::string const& cmd : get_setup_commands()) {
				_gp_pipe.run_command(cmd);
			}

			// A single `plot` command with one '-' per series puts them all on the same
			// axes (each separate `plot` would start a new pdf page). Gnuplot then reads
			// the inline data blocks in the same order as the '-' entries.
			std::string plot_cmd{"plot "};
			for (std::size_t i=0; i<_plots.size(); ++i) {
				if (i > 0)
					plot_cmd += ", ";
				plot_cmd += _plots[i].get_plot_spec();
			}
			_gp_pipe.run_command(plot_cmd);

			for (Plot const& plot : _plots)
				_gp_pipe.run_command(plot.get_data_block());

			_gp_pipe.run_command("unset output");
		}
	};
}
