#pragma once

#include <string>

#include "harness.h"
#include "model/config.h"
#include "model/gguf.h"
#include "model/model.h"
#include "tokenizer/tokenizer.h"

namespace kasalix::test {

struct FixtureModel {
  model::GgufFile file;
  model::ModelConfig config;
  tokenizer::Tokenizer tokenizer;
  model::Model model;

  FixtureModel()
      : file(model::GgufFile::open(fixture_path("tiny-llama/tiny-llama.gguf"))),
        config(model::ModelConfig::from_gguf(file)),
        tokenizer(tokenizer::Tokenizer::from_gguf(file, config.vocabulary_size)),
        model(model::Model::load(file, config)) {}

  FixtureModel(const FixtureModel&) = delete;
  FixtureModel& operator=(const FixtureModel&) = delete;
};

}  // namespace kasalix::test
