// The gate and outer networks each apply a dense radial projection for every l.
// Batch independent edges into the rows of a matrix. A forward pass saves the
// projected values for the angular coordinate derivative in the reverse pass.
template<bool Gate, bool Reverse>
void Kernel::batch_mix_edges() {
  const int orders = model_.lmax + 1;
  const int harmonics_count = orders * orders;
  const std::size_t basis_size = model_.radial_size;
  const std::size_t channels = model_.kmax;
  const std::size_t features = model_.radial_funcs;
  const std::size_t radial_width = channels * basis_size;
  const int outputs = Gate ? gate_rank_ : outer_rank_;
  const int first_moment = Gate ? gate_begin_ : outer_begin_;
  auto& moments = Gate ? (Reverse ? gate_moment_adj_ : gate_moments_)
                       : (Reverse ? outer_adj_ : outer_moments_);

  const bool channel_scaling = scaling_mode_ == 2;
  const bool split_cutoff = orders > 1 && model_.max_dist != model_.angular_max_dist;
  const bool shared_scaling = mix_->shared_scale();
  const int shells = channel_scaling ? (split_cutoff ? 2 : 1) : orders;
  const auto shell_for = [&](int l) { return channel_scaling ? int(split_cutoff && l > 0) : l; };

  // Each edge stores Y, dY, radial basis values and slopes, then both networks'
  // projected values. Independent gate scaling requires a second basis bank.
  const auto curve_for = [&](double* cache, std::size_t k, int shell) {
    const std::size_t bank_channel = (!Gate && !shared_scaling ? channels : 0) + k;
    return cache + 4 * harmonics_count + 2 * basis_size * (bank_channel * shells + shell);
  };
  const std::size_t projected_offset = 4 * harmonics_count
      + 2 * radial_width * shells * (shared_scaling ? 1 : 2)
      + (Gate ? 0 : std::size_t(orders) * gate_rank_);

  auto& weights = batch_weights_[Gate];
  if (weights.empty()) {
    weights.resize(std::size_t(orders) * radial_width * outputs);
    for (int l = 0; l < orders; ++l)
      for (std::size_t k = 0; k < channels; ++k)
        for (std::size_t n = 0; n < basis_size; ++n)
          for (int output = 0; output < outputs; ++output) {
            const auto row = (l * channels + k) * basis_size + n;
            weights[row * outputs + output] = mix_->packed_weight(Gate, l, k, n, output);
          }
  }

  constexpr std::size_t block_size = 128;
  batch_raw_.resize(block_size * radial_width);
  batch_out_.resize(block_size * outputs);
  batch_factor_.resize(block_size * features);
  if (Reverse && !Gate) batch_coupling_.resize(block_size * features);

  for (std::size_t start = 0; start < edges_.size(); start += block_size) {
    const std::size_t count = std::min(block_size, edges_.size() - start);
    std::array<double, block_size> distances;
    std::array<int, block_size> active_orders;
    std::array<std::array<double, 3>, block_size> gradients{};
    const auto edge_cache = [&](std::size_t i) {
      return mix_edge_cache_.data() + (start + i) * mix_cache_stride_;
    };

    // Gate forward prepares geometry for all four passes. Outer forward fills
    // its own radial bank only when it has independent scaling coefficients.
    for (std::size_t i = 0; i < count; ++i) {
      const auto& edge = edges_[start + i];
      double* cache = edge_cache(i);
      const auto& xyz = edge.d;
      const double r = std::sqrt(xyz[0]*xyz[0] + xyz[1]*xyz[1] + xyz[2]*xyz[2]);
      distances[i] = r;
      active_orders[i] = r >= model_.max_dist ? 0 : (r >= model_.angular_max_dist ? 1 : orders);
      if (!active_orders[i]) continue;

      if (Gate && !Reverse) {
        const int last = active_orders[i] - 1;
        if (last <= 3) low_harmonics<true>(xyz, r, last, y_scratch_, dy_scratch_);
        else harmonics<true>(xyz, last, y_scratch_, dy_scratch_);
        const int width = active_orders[i] * active_orders[i];
        std::copy_n(y_scratch_.data(), width, cache);
        std::copy_n(dy_scratch_.data(), 3 * width, cache + harmonics_count);
      }

      if (!Gate) prepare_edge_coefficients<false>(edge);
      for (std::size_t k = 0; k < channels; ++k) {
        for (int l = 0; l < active_orders[i]; ++l) {
          const std::size_t feature = k * orders + l;
          const bool first_in_shell = !channel_scaling || l == 0 || (split_cutoff && l == 1);
          if (!Reverse && (Gate || !shared_scaling) && first_in_shell) {
            double* curve = curve_for(cache, k, shell_for(l));
            mix_->raw_basis(r, types_[edge.i], types_[edge.j], Gate, k, l, true, rb_scratch_, dr_scratch_);
            std::copy_n(rb_scratch_.data(), basis_size, curve);
            std::copy_n(dr_scratch_.data(), basis_size, curve + basis_size);
          }
          if (Gate) {
            batch_factor_[i * features + feature] = mix_->gate_factor(types_[edge.i], types_[edge.j], feature);
          } else {
            const auto& coeff = edge_coeff_scratch_[feature];
            batch_factor_[i * features + feature] = coeff[0] * coeff[3];
            if (Reverse) batch_coupling_[i * features + feature] = coeff[0] * coeff[2];
          }
        }
      }
    }

    for (int l = 0; l < orders; ++l) {
      const int components = 2 * l + 1;
      const int shell = shell_for(l);
      const auto moment_row = [&](const Edge& edge, int output) {
        return moments.data() + std::size_t(edge.i) * model_.moments + first_moment
             + std::size_t(outputs) * (harmonics_count - (l + 1) * (l + 1))
             + std::size_t(outputs - 1 - output) * components;
      };

      for (std::size_t i = 0; i < count; ++i) {
        double* raw = batch_raw_.data() + i * radial_width;
        double* projected = batch_out_.data() + i * outputs;
        if (l >= active_orders[i]) {
          if (Reverse) std::fill_n(projected, outputs, 0.);
          else std::fill_n(raw, radial_width, 0.);
          continue;
        }
        double* cache = edge_cache(i);
        if (Reverse) {
          for (int output = 0; output < outputs; ++output) {
            const double* adj = moment_row(edges_[start + i], output);
            double seed = 0.;
            for (int j = 0; j < components; ++j) seed += adj[j] * cache[l*l + j];
            projected[output] = seed;
          }
        } else {
          for (std::size_t k = 0; k < channels; ++k) {
            const double* curve = curve_for(cache, k, shell);
            const double factor = batch_factor_[i * features + k * orders + l];
            for (std::size_t n = 0; n < basis_size; ++n) raw[k * basis_size + n] = factor * curve[n];
          }
        }
      }

      const double* projection = weights.data() + l * radial_width * outputs;
      // begin() checks the BLAS integer dimension before selecting this path.
      const int width = static_cast<int>(radial_width), rows = static_cast<int>(count);
      if (Reverse) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, width, outputs,
                    1., batch_out_.data(), outputs, projection, outputs, 0., batch_raw_.data(), width);
      } else {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, outputs, width,
                    1., batch_raw_.data(), width, projection, outputs, 0., batch_out_.data(), outputs);
      }

      for (std::size_t i = 0; i < count; ++i) {
        if (l >= active_orders[i]) continue;
        const auto& edge = edges_[start + i];
        double* cache = edge_cache(i);
        double* saved = cache + projected_offset + std::size_t(l) * outputs;
        for (int output = 0; output < outputs; ++output) {
          double* moment = moment_row(edge, output);
          if (Reverse) {
            for (int j = 0; j < components; ++j)
              for (int axis = 0; axis < 3; ++axis)
                gradients[i][axis] += moment[j] * saved[output] * cache[harmonics_count + 3*(l*l+j) + axis];
          } else {
            saved[output] = batch_out_[i * outputs + output];
            for (int j = 0; j < components; ++j) moment[j] += saved[output] * cache[l*l + j];
          }
        }
        if (Reverse) {
          double radial_gradient = 0.;
          for (std::size_t k = 0; k < channels; ++k) {
            const double* curve = curve_for(cache, k, shell);
            const double* adj = batch_raw_.data() + i * radial_width + k * basis_size;
            double signal_gradient = 0., basis_gradient = 0.;
            for (std::size_t n = 0; n < basis_size; ++n) {
              if (!Gate) signal_gradient += adj[n] * curve[n];
              basis_gradient += adj[n] * curve[basis_size + n];
            }
            const auto feature = k * orders + l;
            radial_gradient += batch_factor_[i * features + feature] * basis_gradient;
            if (!Gate) {
              const auto index=std::size_t(edge.j) * features + feature;
              const double seed=batch_coupling_[i*features+feature]*signal_gradient;
              gate_adj_[index]+=seed;
              if(tally_)tally_->feature(index,edge.d,seed);
            }
          }
          for (int axis = 0; axis < 3; ++axis) gradients[i][axis] += radial_gradient * edge.d[axis] / distances[i];
        }
      }
    }
    if (Reverse)
      for (std::size_t i = 0; i < count; ++i) add_force(partial_, edges_[start + i], gradients[i]);
  }
}
