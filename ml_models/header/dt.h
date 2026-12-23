#pragma once
#include <vector>

class DecisionTree
{
    public:
        enum class Mode
        {
            Classification,
            Regression
        };

        struct Node
        {
            int feature = -1;     // -1 indicates a leaf node
            double threshold = 0.0;
            int left = -1;
            int right = -1;
            double value = 0.0;   // S1 / W (weighted share of Detected for classification)
        };

        DecisionTree(int maxDepth = 6, int minSamplesLeaf = 5, int maxFeatures = 0,
                     bool balanced = true, unsigned seed = 42, Mode mode = Mode::Classification);

        void fit(const std::vector<std::vector<double>>& readings, const std::vector<int>& category);
        void fitWeighted(const std::vector<std::vector<double>>& readings,
                         const std::vector<double>& targets,
                         const std::vector<double>& sampleWeights);

        double predict_proba(const std::vector<double>& readings) const;
        int predict(const std::vector<double>& readings, double threshold = 0.5) const;
        double value(const std::vector<double>& readings) const;
        int leafIndex(const std::vector<double>& readings) const;
        void setLeafValue(int nodeIdx, double newValue);

        void export_for_esp32() const;

        int depth() const { return actualDepth; }
        size_t node_count() const { return nodes.size(); }

    private:
        int maxDepth;
        int minSamplesLeaf;
        int maxFeatures;
        bool balanced;
        unsigned seed;
        Mode mode;
        int actualDepth = 0;

        std::vector<Node> nodes;

        int build(const std::vector<std::vector<double>>& X,
                  const std::vector<double>& targets,
                  const std::vector<double>& sampleWeights,
                  const std::vector<size_t>& indices,
                  int currentDepth);
};