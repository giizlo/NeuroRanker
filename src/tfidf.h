
#pragma once
#include <vector>
#include <string>
#include <unordered_map>

class TFIDF {
public:
    void fit(const std::vector<std::string>& docs);
    std::vector<double> transform(const std::string& text) const;
    size_t vocabSize() const;

private:
    std::unordered_map<std::string, size_t> vocab;
};
