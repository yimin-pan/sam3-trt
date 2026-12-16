#include "sam3_tokenizer.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "Pass the exported tokenizer.json\n";
    return 1;
  }
  SAM3Tokenizer tokenizer(argv[1]);
  for (std::string text; std::getline(std::cin, text);) {
    try {
      const auto prompt = tokenizer.encode(text);
      for (const auto *row : {&prompt.input_ids, &prompt.attention_mask}) {
        for (auto value : *row)
          std::cout << value << ' ';
        std::cout << '\n';
      }
    } catch (const std::invalid_argument &) {
      std::cout << "invalid\n";
    }
  }
}
