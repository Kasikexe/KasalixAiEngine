#include "model/forward.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "common/error.h"
#include "ops/ops.h"

namespace kasalix::model {

ForwardPass::ForwardPass(const Model& model, backend::ThreadPool& pool)
    : model_(model),
      pool_(pool),
      logits_(static_cast<std::size_t>(model.config().vocabulary_size)) {
  ensure_capacity(std::min<std::int64_t>(64, model.config().context_length));
}

void ForwardPass::ensure_capacity(std::int64_t sequence) {
  if (sequence <= capacity_) {
    return;
  }
  const ModelConfig& config = model_.config();
  std::int64_t wanted = std::max<std::int64_t>(sequence, capacity_ == 0 ? 64 : capacity_);
  while (wanted < sequence) {
    wanted *= 2;
  }
  wanted = std::min<std::int64_t>(wanted, config.context_length);

  const auto size = static_cast<std::size_t>(wanted);
  state_.resize(size * static_cast<std::size_t>(config.hidden_size));
  normalized_.resize(size * static_cast<std::size_t>(config.hidden_size));
  query_.resize(size * static_cast<std::size_t>(config.hidden_size));
  attention_.resize(size * static_cast<std::size_t>(config.hidden_size));
  gate_.resize(size * static_cast<std::size_t>(config.feed_forward_size));
  up_.resize(size * static_cast<std::size_t>(config.feed_forward_size));
  key_.resize(size * static_cast<std::size_t>(config.kv_dimension()));
  value_.resize(size * static_cast<std::size_t>(config.kv_dimension()));
  capacity_ = wanted;
}

const float* ForwardPass::forward(const std::vector<std::int32_t>& tokens) {
  if (tokens.empty()) {
    throw Error(ErrorCode::invalid_request, "prompt must contain at least one token");
  }
  const ModelConfig& config = model_.config();
  const auto sequence = static_cast<std::int64_t>(tokens.size());
  if (sequence > config.context_length) {
    throw Error(ErrorCode::context_length_exceeded, "prompt has " + std::to_string(sequence) +
                                                        " tokens but the model context is " +
                                                        std::to_string(config.context_length));
  }
  for (const std::int32_t token : tokens) {
    if (token < 0 || token >= config.vocabulary_size) {
      throw Error(ErrorCode::invalid_request,
                  "token id " + std::to_string(token) + " is outside the vocabulary");
    }
  }
  ensure_capacity(sequence);

  const std::int64_t hidden = config.hidden_size;
  const std::int64_t kv_dim = config.kv_dimension();
  const std::int64_t ffn = config.feed_forward_size;
  const std::int64_t heads = config.head_count;
  const std::int64_t kv_heads = config.head_count_kv;
  const std::int64_t head_dim = config.head_dimension;
  const std::int64_t group = heads / kv_heads;
  const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));

  for (std::int64_t t = 0; t < sequence; ++t) {
    model_.token_embedding().dequantize_row(tokens[static_cast<std::size_t>(t)],
                                            state_.data() + t * hidden);
  }

  for (std::int64_t layer_index = 0; layer_index < config.layer_count; ++layer_index) {
    const LayerWeights& layer = model_.layer(layer_index);

    pool_.parallel_for(sequence, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t t = begin; t < end; ++t) {
        const float* input = state_.data() + t * hidden;
        float* normed = normalized_.data() + t * hidden;
        ops::rms_norm(input, layer.attn_norm.f32_data(), normed, hidden, config.rms_norm_epsilon);

        float* q = query_.data() + t * hidden;
        float* k = key_.data() + t * kv_dim;
        float* v = value_.data() + t * kv_dim;
        ops::matvec(layer.attn_q, normed, q, nullptr);
        ops::matvec(layer.attn_k, normed, k, nullptr);
        ops::matvec(layer.attn_v, normed, v, nullptr);
        ops::rope(q, k, heads, kv_heads, head_dim, t, config.rope_theta);
      }
    });

    pool_.parallel_for(sequence, [&](std::int64_t begin, std::int64_t end) {
      thread_local std::vector<float> scores;
      for (std::int64_t t = begin; t < end; ++t) {
        const float* q = query_.data() + t * hidden;
        float* output = attention_.data() + t * hidden;
        const std::int64_t visible = t + 1;
        scores.resize(static_cast<std::size_t>(visible));

        for (std::int64_t head = 0; head < heads; ++head) {
          const std::int64_t kv_head = head / group;
          const float* q_head = q + head * head_dim;
          for (std::int64_t s = 0; s < visible; ++s) {
            const float* k_head = key_.data() + s * kv_dim + kv_head * head_dim;
            scores[static_cast<std::size_t>(s)] = ops::dot(q_head, k_head, head_dim) * scale;
          }
          ops::softmax(scores.data(), visible);

          float* out_head = output + head * head_dim;
          std::fill(out_head, out_head + head_dim, 0.0F);
          for (std::int64_t s = 0; s < visible; ++s) {
            const float weight = scores[static_cast<std::size_t>(s)];
            const float* v_head = value_.data() + s * kv_dim + kv_head * head_dim;
            for (std::int64_t i = 0; i < head_dim; ++i) {
              out_head[i] += weight * v_head[i];
            }
          }
        }
      }
    });

    pool_.parallel_for(sequence, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t t = begin; t < end; ++t) {
        float* projected = normalized_.data() + t * hidden;
        ops::matvec(layer.attn_output, attention_.data() + t * hidden, projected, nullptr);
        ops::add_inplace(state_.data() + t * hidden, projected, hidden);
      }
    });

    pool_.parallel_for(sequence, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t t = begin; t < end; ++t) {
        const float* input = state_.data() + t * hidden;
        float* normed = normalized_.data() + t * hidden;
        ops::rms_norm(input, layer.ffn_norm.f32_data(), normed, hidden, config.rms_norm_epsilon);

        float* gate = gate_.data() + t * ffn;
        float* up = up_.data() + t * ffn;
        ops::matvec(layer.ffn_gate, normed, gate, nullptr);
        ops::matvec(layer.ffn_up, normed, up, nullptr);
        ops::swiglu(gate, up, ffn);
        ops::matvec(layer.ffn_down, gate, normed, nullptr);
        ops::add_inplace(state_.data() + t * hidden, normed, hidden);
      }
    });
  }

  const float* last_state = state_.data() + (sequence - 1) * hidden;
  ops::rms_norm(last_state, model_.output_norm().f32_data(), normalized_.data(), hidden,
                config.rms_norm_epsilon);
  ops::matvec(model_.output_weight(), normalized_.data(), logits_.data(), &pool_);
  return logits_.data();
}

}  // namespace kasalix::model
