#define NOMINMAX

#include <iostream>
#include <fstream>
#include <vector>
#include <sstream>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <Eigen/Dense>
#include <windows.h>
#include "tfidf.h"
#include "neural_ranker.h"

struct Document {
    std::string docid;
    std::string text;
};


std::vector<size_t> findAll(const std::string& text, const std::string& query) {
    std::vector<size_t> pos;
    size_t p = text.find(query);
    while (p != std::string::npos) {
        pos.push_back(p);
        p = text.find(query, p + query.size());
    }
    return pos;
}


std::string makeSnippet(const std::string& text, size_t pos, size_t r = 40) {
    size_t start = (pos > r) ? pos - r : 0;
    size_t end = std::min(text.size(), pos + r);
    return text.substr(start, end - start);
}



std::string extractJsonValue(const std::string& line, const std::string& key) {
    std::string pattern = "\"" + key + "\":";
    size_t pos = line.find(pattern);
    if (pos == std::string::npos) return "";
    pos += pattern.size();
    
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\"')) ++pos;
    size_t end = pos;
    while (end < line.size() && line[end] != '\"') ++end;
    return line.substr(pos, end - pos);
}


int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    if (argc < 2) {
        std::cout << "Использование: train | search\n";
        return 0;
    }


    std::vector<Document> docs;
    std::unordered_map<std::string, size_t> docId2Index;
    std::string corpusFile = "../../data/corpus1.jsonl";
    std::ifstream fin(corpusFile);
    if (!fin.is_open()) {
        std::cerr << "Не удалось открыть файл: " << corpusFile << std::endl;
        return 1;
    }

    std::string line;
    size_t index = 0;
    while (std::getline(fin, line)) {
        std::string docid = extractJsonValue(line, "_id");
        std::string title = extractJsonValue(line, "title");
        std::string text  = extractJsonValue(line, "text");
        docs.push_back({docid, title + " " + text});
        docId2Index[docid] = index++;
    }
    fin.close();
    std::cout << "Загружено документов: " << docs.size() << std::endl;

    
    std::vector<std::string> docTexts;
    std::vector<std::string> docIds;
    for (auto& d : docs) {
        docTexts.push_back(d.text);
        docIds.push_back(d.docid);
    }

    
    std::unordered_map<std::string, std::string> queries;
    std::ifstream qf("../../data/queries.jsonl");
    if (!qf.is_open()) {
        std::cerr << "Не удалось открыть файл queries.jsonl\n";
        return 1;
    }
    while (std::getline(qf, line)) {
        std::string qid  = extractJsonValue(line, "_id");
        std::string text = extractJsonValue(line, "text");
        if (!qid.empty()) queries[qid] = text;
    }
    qf.close();

    TFIDF tfidf;
    tfidf.fit(docTexts);
    NeuralRanker ranker(tfidf.vocabSize());

    std::string modelPath = "../../model.bin";
    std::string mode = argv[1];

    

    if (mode == "train") {
        std::ifstream train("../../data/train.tsv");
        if (!train.is_open()) {
            std::cerr << "Не удалось открыть файл train.tsv\n";
            return 1;
        }

        double lr = 0.01;
        for (int epoch = 0; epoch < 50; ++epoch) {
            train.clear();
            train.seekg(0);
            double loss = 0.0;
            while (std::getline(train, line)) {
                std::stringstream ss(line);
                std::string query_id, corpus_id, score_str;

                std::getline(ss, query_id, '\t');
                std::getline(ss, corpus_id, '\t');
                std::getline(ss, score_str, '\t');

                if (queries.find(query_id) == queries.end()) continue;
                if (docId2Index.find(corpus_id) == docId2Index.end()) continue;

                std::string query_text = queries[query_id];
                size_t docIndex = docId2Index[corpus_id];
                int label = std::stoi(score_str);

                auto qv = tfidf.transform(query_text);
                auto dv = tfidf.transform(docTexts[docIndex]);

                Eigen::VectorXd q = Eigen::Map<Eigen::VectorXd>(qv.data(), qv.size());
                Eigen::VectorXd d = Eigen::Map<Eigen::VectorXd>(dv.data(), dv.size());

                double y = ranker.forward(q, d);
                const double eps = 1e-12;
                y = std::min(std::max(y, eps), 1.0 - eps);

                loss += -(label * log(y) + (1 - label) * log(1 - y));
                ranker.trainStep(q, d, label, lr);
            }
            std::cout << "Epoch " << epoch << " loss=" << loss << std::endl;
        }
        ranker.save(modelPath);
        std::cout << "Модель сохранена\n";
    }

    
    
    if (mode == "search") {
        if (!ranker.load(modelPath)) {
            std::cerr << "Сначала выполните train\n";
            return 1;
        }

        std::string query;
        std::cout << "Введите запрос: ";
        std::getline(std::cin >> std::ws, query);

        auto qv = tfidf.transform(query);
        Eigen::VectorXd q = Eigen::Map<Eigen::VectorXd>(qv.data(), qv.size());

        for (size_t i = 0; i < docTexts.size(); ++i) {
            auto positions = findAll(docTexts[i], query);
            if (positions.empty()) continue;

            auto dv = tfidf.transform(docTexts[i]);
            Eigen::VectorXd d = Eigen::Map<Eigen::VectorXd>(dv.data(), dv.size());
            double score = ranker.forward(q, d);

            std::cout << "\nДокумент: " << docIds[i]
                      << " | score=" << score << "\n";

            for (auto p : positions) {
                std::cout << "  ... "
                          << makeSnippet(docTexts[i], p)
                          << " ...\n";
            }
        }
    }

    return 0;
}
