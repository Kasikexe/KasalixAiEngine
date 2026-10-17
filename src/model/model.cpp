#include "model/model.h"

#include <set>
#include <string>
#include <utility>

#include "common/error.h"

namespace kasalix::model {
namespace {

tensor::Tensor bind_tensor(const GgufFile& file, std::string_view name,
                           std::initializer_list<std::int64_t> expected_shape,
                           std::string_view role, bool force_f32 = false) {
  const TensorInfo* info = file.find_tensor(name);
  if (info == nullptr) {
    throw Error(ErrorCode::model_load_failure,
                "model is missing tensor '" + std::string(name) + "' (" + std::string(role) + ")");
  }
  const tensor::DType dtype = tensor::dtype_from_type_id(info->type_id);
  tensor::Tensor tensor(std::string(name), info->shape, dtype, file.read_tensor_bytes(*info));
  tensor.require_shape(expected_shape, role);
  if (force_f32 && dtype != tensor::DType::f32) {
    tensor = tensor.converted_to_f32();
  }
  return tensor;
}

std::int64_t stored_bytes(const tensor::Tensor& tensor) {
  if (tensor.dtype() == tensor::DType::f32) {
    return tensor.elements() * 4;
  }
  const std::int64_t blocks = tensor.elements() / tensor::dtype_block_size(tensor.dtype());
  return blocks * tensor::dtype_block_bytes(tensor.dtype());
}

}  // namespace

Model Model::load(const GgufFile& file, const ModelConfig& config) {
  Model model;
  model.config_ = config;

  const std::int64_t hidden = config.hidden_size;
  const std::int64_t kv_dim = config.kv_dimension();
  const std::int64_t ffn = config.feed_forward_size;
  const std::int64_t vocab = config.vocabulary_size;

  model.token_embedding_ =
      bind_tensor(file, "token_embd.weight", {hidden, vocab}, "token embedding");
  model.layers_.reserve(static_cast<std::size_t>(config.layer_count));

  for (std::int64_t index = 0; index < config.layer_count; ++index) {
    const std::string prefix = "blk." + std::to_string(index) + ".";
    LayerWeights layer;
    layer.attn_norm =
        bind_tensor(file, prefix + "attn_norm.weight", {hidden}, "attention RMSNorm weight", true);
    layer.attn_q =
        bind_tensor(file, prefix + "attn_q.weight", {hidden, hidden}, "attention query projection");
    layer.attn_k =
        bind_tensor(file, prefix + "attn_k.weight", {hidden, kv_dim}, "attention key projection");
    layer.attn_v =
        bind_tensor(file, prefix + "attn_v.weight", {hidden, kv_dim}, "attention value projection");
    layer.attn_output = bind_tensor(file, prefix + "attn_output.weight", {hidden, hidden},
                                    "attention output projection");
    layer.ffn_norm = bind_tensor(file, prefix + "ffn_norm.weight", {hidden},
                                 "feed-forward RMSNorm weight", true);
    layer.ffn_gate = bind_tensor(file, prefix + "ffn_gate.weight", {hidden, ffn},
                                 "feed-forward gate projection");
    layer.ffn_up =
        bind_tensor(file, prefix + "ffn_up.weight", {hidden, ffn}, "feed-forward up projection");
    layer.ffn_down = bind_tensor(file, prefix + "ffn_down.weight", {ffn, hidden},
                                 "feed-forward down projection");
    model.layers_.push_back(std::move(layer));
  }

  model.output_norm_ =
      bind_tensor(file, "output_norm.weight", {hidden}, "output RMSNorm weight", true);
  if (file.find_tensor("output.weight") != nullptr) {
    model.output_weight_ = bind_tensor(file, "output.weight", {hidden, vocab}, "output projection");
    model.tied_output_ = false;
  } else {
    // Llama-family models may omit output.weight and reuse the token embedding.
    model.output_weight_ = model.token_embedding_;
    model.tied_output_ = true;
  }

  model.weight_bytes_ = stored_bytes(model.token_embedding_);
  for (const LayerWeights& layer : model.layers_) {
    for (const tensor::Tensor* weight :
         {&layer.attn_norm, &layer.attn_q, &layer.attn_k, &layer.attn_v, &layer.attn_output,
          &layer.ffn_norm, &layer.ffn_gate, &layer.ffn_up, &layer.ffn_down}) {
      model.weight_bytes_ += stored_bytes(*weight);
    }
  }
  model.weight_bytes_ += stored_bytes(model.output_norm_);
  if (!model.tied_output_) {
    model.weight_bytes_ += stored_bytes(model.output_weight_);
  }
  return model;
}

const LayerWeights& Model::layer(std::int64_t index) const {
  if (index < 0 || index >= config_.layer_count) {
    throw Error(ErrorCode::internal_error, "layer index out of range");
  }
  return layers_[static_cast<std::size_t>(index)];
}

std::string Model::quantization_summary() const {
  std::set<std::string> names;
  const auto add = [&names](const tensor::Tensor& tensor) {
    names.emplace(tensor::dtype_name(tensor.dtype()));
  };
  add(token_embedding_);
  for (const LayerWeights& layer : layers_) {
    add(layer.attn_norm);
    add(layer.attn_q);
    add(layer.attn_k);
    add(layer.attn_v);
    add(layer.attn_output);
    add(layer.ffn_norm);
    add(layer.ffn_gate);
    add(layer.ffn_up);
    add(layer.ffn_down);
  }
  add(output_norm_);
  if (!tied_output_) {
    add(output_weight_);
  }

  std::string summary;
  for (const std::string& name : names) {
    if (!summary.empty()) {
      summary += "+";
    }
    summary += name;
  }
  return summary;
}

}  // namespace kasalix::model
