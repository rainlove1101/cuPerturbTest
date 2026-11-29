#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <omp.h>
#include "../python/cuperturbtest/score_comparison.h"

namespace {

std::string unquote(std::string value) {
  if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
    return value.substr(1, value.size() - 2);
  }
  return value;
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream stream(line);
  std::string field;
  while (std::getline(stream, field, ',')) fields.push_back(unquote(field));
  return fields;
}

std::unordered_map<std::string, std::string> read_metadata(const std::string& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot open metadata: " + path);
  std::string header_line, value_line;
  std::getline(input, header_line);
  std::getline(input, value_line);
  const auto header = split_csv(header_line);
  const auto values = split_csv(value_line);
  if (header.size() != values.size()) throw std::runtime_error("Malformed metadata CSV");
  std::unordered_map<std::string, std::string> result;
  for (std::size_t index = 0; index < header.size(); ++index) result[header[index]] = values[index];
  return result;
}

template <typename T>
std::vector<T> read_binary(const std::string& path, std::size_t expected = 0) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("Cannot open binary input: " + path);
  const auto bytes = static_cast<std::size_t>(input.tellg());
  if (bytes % sizeof(T) != 0) throw std::runtime_error("Invalid binary size: " + path);
  std::vector<T> result(bytes / sizeof(T));
  input.seekg(0);
  input.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(bytes));
  if (!input) throw std::runtime_error("Cannot read binary input: " + path);
  if (expected && result.size() != expected) throw std::runtime_error("Unexpected element count: " + path);
  return result;
}

inline std::uint32_t philox_word0(std::uint64_t seed, std::uint64_t sample, std::uint64_t item) {
  std::uint32_t c0 = static_cast<std::uint32_t>(item);
  std::uint32_t c1 = static_cast<std::uint32_t>(item >> 32);
  std::uint32_t c2 = static_cast<std::uint32_t>(sample);
  std::uint32_t c3 = static_cast<std::uint32_t>(sample >> 32);
  std::uint32_t k0 = static_cast<std::uint32_t>(seed);
  std::uint32_t k1 = static_cast<std::uint32_t>(seed >> 32);
  for (int round = 0; round < 10; ++round) {
    const std::uint64_t p0 = 0xD2511F53ULL * c0;
    const std::uint64_t p1 = 0xCD9E8D57ULL * c2;
    const std::uint32_t next0 = static_cast<std::uint32_t>(p1 >> 32) ^ c1 ^ k0;
    const std::uint32_t next1 = static_cast<std::uint32_t>(p1);
    const std::uint32_t next2 = static_cast<std::uint32_t>(p0 >> 32) ^ c3 ^ k1;
    const std::uint32_t next3 = static_cast<std::uint32_t>(p0);
    c0 = next0; c1 = next1; c2 = next2; c3 = next3;
    k0 += 0x9E3779B9U;
    k1 += 0xBB67AE85U;
  }
  return c0;
}

inline std::uint32_t bounded(std::uint64_t seed, std::uint64_t sample,
                             std::uint64_t item, std::uint32_t bound) {
  const std::uint32_t threshold = static_cast<std::uint32_t>(-bound) % bound;
  for (std::uint64_t attempt = 0;; ++attempt) {
    const auto word = philox_word0(seed + attempt * 0x9E3779B97F4A7C15ULL, sample, item);
    const std::uint64_t product = static_cast<std::uint64_t>(word) * bound;
    if (static_cast<std::uint32_t>(product) >= threshold) {
      return static_cast<std::uint32_t>(product >> 32);
    }
  }
}

struct Inputs {
  int genes;
  int cells;
  int covariates;
  std::vector<double> a;
  std::vector<double> w;
  std::vector<double> D;
  std::vector<std::int32_t> observed_indices;
  std::vector<double> probabilities;
};

Inputs load_inputs(const std::string& directory, const std::string& mode) {
  const auto metadata = read_metadata(directory + "/metadata.csv");
  Inputs x;
  x.genes = std::stoi(metadata.at("n_genes"));
  x.cells = std::stoi(metadata.at("n_cells"));
  x.covariates = std::stoi(metadata.at("n_covariates"));
  const auto matrix_size = static_cast<std::size_t>(x.genes) * x.cells;
  x.a = read_binary<double>(directory + "/a-row-major.f64", matrix_size);
  x.w = read_binary<double>(directory + "/w-row-major.f64", matrix_size);
  x.D = read_binary<double>(directory + "/D-row-major.f64", matrix_size * x.covariates);
  x.observed_indices = read_binary<std::int32_t>(directory + "/observed-zero-based.i32");
  std::vector<bool> treated(x.cells, false);
  for (const auto cell : x.observed_indices) {
    if (cell < 0 || cell >= x.cells || treated[cell]) {
      throw std::runtime_error("Observed indices must be unique valid cell positions");
    }
    treated[cell] = true;
  }
  if (mode == "high") {
    x.probabilities = read_binary<double>(directory + "/probabilities.f64", x.cells);
    for (int cell = 0; cell < x.cells; ++cell) {
      const auto p = x.probabilities[cell];
      if (!std::isfinite(p) || p < 0 || p > 1) {
        throw std::runtime_error("Probabilities must be finite and lie in [0, 1]");
      }
      if ((treated[cell] && p == 0) || (!treated[cell] && p == 1)) {
        throw std::runtime_error("Observed assignment is outside the support of the supplied probabilities");
      }
    }
  }
  return x;
}

void accumulate_cell(const Inputs& x, int cell, std::vector<double>& numerator,
                     std::vector<double>& mass, std::vector<double>& coordinates) {
  for (int gene = 0; gene < x.genes; ++gene) {
    const auto base = static_cast<std::size_t>(gene) * x.cells + cell;
    numerator[gene] += x.a[base];
    mass[gene] += x.w[base];
    for (int q = 0; q < x.covariates; ++q) {
      coordinates[static_cast<std::size_t>(gene) * x.covariates + q] +=
          x.D[(static_cast<std::size_t>(gene) * x.covariates + q) * x.cells + cell];
    }
  }
}

std::vector<double> score_indices(const Inputs& x, const std::vector<std::int32_t>& indices,
                                  std::vector<double>& denominators) {
  std::vector<double> numerator(x.genes), mass(x.genes);
  std::vector<double> coordinates(static_cast<std::size_t>(x.genes) * x.covariates);
  for (const int cell : indices) accumulate_cell(x, cell, numerator, mass, coordinates);
  std::vector<double> scores(x.genes);
  for (int gene = 0; gene < x.genes; ++gene) {
    double projection = 0.0;
    for (int q = 0; q < x.covariates; ++q) {
      const double value = coordinates[static_cast<std::size_t>(gene) * x.covariates + q];
      projection += value * value;
    }
    const double denominator = mass[gene] - projection;
    if (!(denominator > 0.0) || !std::isfinite(denominator)) {
      throw std::runtime_error("Nonpositive observed denominator");
    }
    denominators[gene] = denominator;
    scores[gene] = numerator[gene] / std::sqrt(denominator);
  }
  return scores;
}

std::vector<std::uint64_t> run_backend(const Inputs& x, const std::string& mode,
                                       std::uint64_t B, std::uint64_t seed,
                                       const std::vector<double>& observed,
                                       const std::vector<double>& observed_den) {
  std::vector<std::uint64_t> counts(x.genes, 0);
  std::vector<double> num_error(x.genes), den_error(x.genes), obs_radius(x.genes);
  const double factor = 32.0 * (x.cells + x.covariates + 8.0) * std::numeric_limits<double>::epsilon();
  for (int g = 0; g < x.genes; ++g) {
    const auto offset = static_cast<std::size_t>(g) * x.cells;
    double a_norm = 0.0, w_norm = 0.0, projection_norm = 0.0;
    for (int i = 0; i < x.cells; ++i) {
      a_norm += std::abs(x.a[offset+i]);
      w_norm += std::abs(x.w[offset+i]);
    }
    for (int q = 0; q < x.covariates; ++q) {
      double norm = 0.0;
      const auto base = (static_cast<std::size_t>(g)*x.covariates+q)*x.cells;
      for (int i = 0; i < x.cells; ++i) norm += std::abs(x.D[base+i]);
      projection_norm += norm * norm;
    }
    num_error[g] = factor * a_norm;
    den_error[g] = factor * (w_norm + projection_norm);
    obs_radius[g] = score_radius(observed[g], observed_den[g], num_error[g], den_error[g]);
  }
  int invalid = 0;
#pragma omp parallel
  {
    std::vector<std::uint64_t> local_counts(x.genes, 0);
    std::vector<double> numerator(x.genes), mass(x.genes);
    std::vector<double> coordinates(static_cast<std::size_t>(x.genes) * x.covariates);
    std::vector<std::int32_t> reservoir(x.observed_indices.size());
#pragma omp for schedule(static)
    for (std::int64_t sample_signed = 0; sample_signed < static_cast<std::int64_t>(B); ++sample_signed) {
      const auto sample = static_cast<std::uint64_t>(sample_signed);
      std::fill(numerator.begin(), numerator.end(), 0.0);
      std::fill(mass.begin(), mass.end(), 0.0);
      std::fill(coordinates.begin(), coordinates.end(), 0.0);
      if (mode == "low") {
        for (std::size_t position = 0; position < reservoir.size(); ++position) {
          reservoir[position] = static_cast<std::int32_t>(position);
        }
        for (std::uint64_t item = reservoir.size(); item < static_cast<std::uint64_t>(x.cells); ++item) {
          const auto position = bounded(seed, sample, item, static_cast<std::uint32_t>(item + 1));
          if (position < reservoir.size()) reservoir[position] = static_cast<std::int32_t>(item);
        }
        for (const int cell : reservoir) accumulate_cell(x, cell, numerator, mass, coordinates);
      } else {
        for (int cell = 0; cell < x.cells; ++cell) {
          const double uniform = (static_cast<double>(philox_word0(seed, sample, cell)) + 0.5) /
                                 4294967296.0;
          if (uniform < x.probabilities[cell]) accumulate_cell(x, cell, numerator, mass, coordinates);
        }
      }
      for (int gene = 0; gene < x.genes; ++gene) {
        double projection = 0.0;
        for (int q = 0; q < x.covariates; ++q) {
          const double value = coordinates[static_cast<std::size_t>(gene) * x.covariates + q];
          projection += value * value;
        }
        const double denominator = mass[gene] - projection;
        if (!(denominator > 0.0) || !std::isfinite(denominator)) {
#pragma omp atomic update
          invalid += 1;
        } else {
          const double value = numerator[gene] / std::sqrt(denominator);
          const double slack = obs_radius[gene] + score_radius(value, denominator, num_error[gene], den_error[gene]);
          if (value - observed[gene] <= slack) ++local_counts[gene];
        }
      }
    }
#pragma omp critical
    for (int gene = 0; gene < x.genes; ++gene) counts[gene] += local_counts[gene];
  }
  if (invalid) throw std::runtime_error("Nonpositive null denominator count: " + std::to_string(invalid));
  return counts;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 8) {
      std::cerr << "usage: cpu_openmp_backend MODE BATCH_DIR B KEY THREADS OUTPUT_CSV TIMING_JSON\n";
      return 2;
    }
    const std::string mode = argv[1];
    if (mode != "low" && mode != "high") throw std::runtime_error("MODE must be low or high");
    const std::string batch_dir = argv[2];
    const std::uint64_t B = std::stoull(argv[3]);
    const std::uint64_t key = std::stoull(argv[4]);
    const int threads = std::stoi(argv[5]);
    if (B < 1 || threads < 1) throw std::runtime_error("B and THREADS must be positive");
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    const Inputs inputs = load_inputs(batch_dir, mode);
    std::vector<double> observed_den(inputs.genes);
    const auto observed = score_indices(inputs, inputs.observed_indices, observed_den);
    const auto started = std::chrono::steady_clock::now();
    const auto counts = run_backend(inputs, mode, B, key, observed, observed_den);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    std::ofstream output(argv[6]);
    output << "gene_index,observed_score,exceedance_count,p_value\n" << std::setprecision(17);
    for (int gene = 0; gene < inputs.genes; ++gene) {
      output << gene << ',' << observed[gene] << ',' << counts[gene] << ','
             << (static_cast<double>(counts[gene]) + 1.0) / (static_cast<double>(B) + 1.0) << '\n';
    }
    std::ofstream timing(argv[7]);
    timing << std::setprecision(17)
           << "{\n  \"mode\": \"" << mode << "\",\n"
           << "  \"B\": " << B << ",\n"
           << "  \"threads\": " << threads << ",\n"
           << "  \"n_genes\": " << inputs.genes << ",\n"
           << "  \"n_cells\": " << inputs.cells << ",\n"
           << "  \"n_covariates\": " << inputs.covariates << ",\n"
           << "  \"n_treated\": " << inputs.observed_indices.size() << ",\n"
           << "  \"backend_seconds\": " << seconds << "\n}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
