
#include "tfidf.h"
#include "tokenizer.h"

void TFIDF::fit(const std::vector<std::string>& docs) {
    size_t idx = 0;
    for (const auto& doc : docs) {
        for (const auto& t : tokenize(doc)) {
            if (!vocab.count(t)) vocab[t] = idx++;
        }
    }
}

std::vector<double> TFIDF::transform(const std::string& text) const {
    std::vector<double> vec(vocab.size(), 0.0);
    for (const auto& t : tokenize(text)) {
        auto it = vocab.find(t);
        if (it != vocab.end()) vec[it->second]++;
    }
    return vec;
}

size_t TFIDF::vocabSize() const { return vocab.size(); }
