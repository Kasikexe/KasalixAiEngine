#include <cstdint>
#include <string>

#include "harness.h"
#include "model/gguf.h"

namespace {

using kasalix::ErrorCode;
using kasalix::model::GgufFile;
using kasalix::model::value_as_array;
using kasalix::model::value_as_int64;
using kasalix::model::value_as_string;

std::filesystem::path fixture(std::string_view name) {
  return kasalix::test::fixture_path(std::string("tiny-llama/") + std::string(name));
}

}  // namespace

KASALIX_TEST_CASE(gguf, reads_valid_fixture) {
  const GgufFile file = GgufFile::open(fixture("tiny-llama.gguf"));
  CHECK_EQ(file.version(), 3U);
  CHECK_EQ(file.tensors().size(), static_cast<std::size_t>(20));

  const auto* architecture = file.find_metadata("general.architecture");
  CHECK(architecture != nullptr);
  CHECK_EQ(value_as_string(*architecture, "general.architecture"), std::string("llama"));
  CHECK_EQ(value_as_int64(*file.find_metadata("llama.embedding_length"), "llama.embedding_length"),
           32);
  CHECK_EQ(value_as_int64(*file.find_metadata("llama.block_count"), "llama.block_count"), 2);
  CHECK_EQ(value_as_array(*file.find_metadata("tokenizer.ggml.tokens"), "tokens").size(),
           static_cast<std::size_t>(274));
  CHECK_EQ(value_as_array(*file.find_metadata("tokenizer.ggml.merges"), "merges").size(),
           static_cast<std::size_t>(15));
  CHECK_EQ(std::string(value_as_string(*file.find_metadata("tokenizer.ggml.model"), "model")),
           std::string("gpt2"));

  const auto* embedding = file.find_tensor("token_embd.weight");
  CHECK(embedding != nullptr);
  CHECK_EQ(embedding->shape.size(), static_cast<std::size_t>(2));
  CHECK_EQ(embedding->shape[0], 32);
  CHECK_EQ(embedding->shape[1], 274);
  CHECK_EQ(embedding->type_id, 8U);
  CHECK_EQ(embedding->byte_size, 274 * 34);
  CHECK_EQ(file.read_tensor_bytes(*embedding).size(), static_cast<std::size_t>(274 * 34));

  const auto* norm = file.find_tensor("output_norm.weight");
  CHECK(norm != nullptr);
  CHECK_EQ(norm->type_id, 0U);
  CHECK_EQ(norm->byte_size, 32 * 4);
  CHECK(file.find_tensor("does.not.exist") == nullptr);
}

KASALIX_TEST_CASE(gguf, rejects_bad_magic) {
  CHECK_THROWS_CODE(GgufFile::open(fixture("bad-magic.gguf")), ErrorCode::unsupported_format);
}

KASALIX_TEST_CASE(gguf, rejects_truncated_header) {
  CHECK_THROWS_CODE(GgufFile::open(fixture("truncated.gguf")), ErrorCode::corrupt_model);
}

KASALIX_TEST_CASE(gguf, rejects_truncated_tensor_data) {
  CHECK_THROWS_CODE(GgufFile::open(fixture("truncated-tensor.gguf")), ErrorCode::corrupt_model);
}

KASALIX_TEST_CASE(gguf, rejects_impossible_dimensions) {
  CHECK_THROWS_CODE(GgufFile::open(fixture("bad-dims.gguf")), ErrorCode::corrupt_model);
}

KASALIX_TEST_CASE(gguf, rejects_unsupported_quantization) {
  CHECK_THROWS_CODE(GgufFile::open(fixture("unsupported-quant.gguf")),
                    ErrorCode::unsupported_quantization);
}

KASALIX_TEST_CASE(gguf, rejects_missing_file) {
  CHECK_THROWS_CODE(GgufFile::open(fixture("missing.gguf")), ErrorCode::io_error);
}
