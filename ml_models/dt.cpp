#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include "header/dt.h"
#include "header/mlUtils.h"

DecisionTree::DecisionTree(int maxDepth, int minSamplesLeaf, int maxFeatures,
                           bool balanced, unsigned seed, Mode mode)
{
    this->maxDepth = maxDepth;
    this->minSamplesLeaf = minSamplesLeaf;
    this->maxFeatures = maxFeatures;
    this->balanced = balanced;
    this->seed = seed;
    this->mode = mode;
}

void DecisionTree::fit(const std::vector<std::vector<double>>& readings, const std::vector<int>& category)
{
    const size_t n = readings.size();

    if (n == 0)
    {
        nodes.clear();
        actualDepth = 0;

        return;
    }

    std::vector<double> targets(n);

    for (size_t i = 0; i < n; ++i)
    {
        targets[i] = (category[i] == 1) ? 1.0 : 0.0;
    }

    std::vector<double> weights = balanced
        ? balancedWeights(category)
        : std::vector<double>(n, 1.0);

    fitWeighted(readings, targets, weights);
}

void DecisionTree::fitWeighted(const std::vector<std::vector<double>>& readings,
                               const std::vector<double>& targets,
                               const std::vector<double>& sampleWeights)
{
    nodes.clear();
    actualDepth = 0;

    if (readings.empty() || targets.size() != readings.size() || sampleWeights.size() != readings.size())
        return;

    std::vector<size_t> indices(readings.size());
    std::iota(indices.begin(), indices.end(), 0);

    build(readings, targets, sampleWeights, indices, 0);
}

int DecisionTree::build(const std::vector<std::vector<double>>& X,
                       const std::vector<double>& targets,
                       const std::vector<double>& sampleWeights,
                       const std::vector<size_t>& indices,
                       int currentDepth)
{
    if (currentDepth > actualDepth)
    {
        actualDepth = currentDepth;
    }

    // 1. Node statistics: W, S1 = sum(w * y), S2 = sum(w * y^2)
    double W = 0.0, S1 = 0.0, S2 = 0.0;
    for (size_t idx : indices)
    {
        double w = sampleWeights[idx];
        double y = targets[idx];
        W += w;
        S1 += w * y;
        S2 += w * y * y;
    }

    const int nodeIdx = static_cast<int>(nodes.size());
    Node node;
    node.value = (W > 0.0) ? (S1 / W) : 0.0;
    nodes.push_back(node);

    // 2. Stopping rules
    const int nSamples = static_cast<int>(indices.size());
    const bool depthReached = (maxDepth > 0 && currentDepth >= maxDepth);
    const bool tooFewToSplit = (nSamples < 2 * minSamplesLeaf);
    const double parentSSE = std::max(0.0, S2 - (W > 0.0 ? (S1 * S1) / W : 0.0));

    if (depthReached || tooFewToSplit || W <= 0.0 || parentSSE <= 1e-12)
        return nodeIdx;

    // 3. Candidate features (all when maxFeatures <= 0, or random subset when set)
    const int nFeatures = static_cast<int>(X[0].size());
    std::vector<int> featurePool(nFeatures);
    std::iota(featurePool.begin(), featurePool.end(), 0);

    if (maxFeatures > 0 && maxFeatures < nFeatures)
    {
        std::mt19937 rng(seed + static_cast<unsigned>(nodeIdx) * 7919u);
        std::shuffle(featurePool.begin(), featurePool.end(), rng);
        featurePool.resize(maxFeatures);
    }

    double bestError = std::numeric_limits<double>::infinity();
    int bestFeature = -1;
    double bestThreshold = 0.0;

    for (int f : featurePool)
    {
        std::vector<size_t> sortedIdx = indices;
        std::sort(sortedIdx.begin(), sortedIdx.end(), [&](size_t a, size_t b) 
        {
            return X[a][f] < X[b][f];
        });

        double leftW = 0.0, leftS1 = 0.0, leftS2 = 0.0;
        int leftCount = 0;

        for (int i = 0; i + 1 < nSamples; ++i)
        {
            size_t idx = sortedIdx[i];
            double w = sampleWeights[idx];
            double y = targets[idx];

            leftW += w;
            leftS1 += w * y;
            leftS2 += w * y * y;
            leftCount++;

            int rightCount = nSamples - leftCount;

            if (leftCount < minSamplesLeaf || rightCount < minSamplesLeaf)
                continue;

            size_t nextIdx = sortedIdx[i + 1];
            double vCurr = X[idx][f];
            double vNext = X[nextIdx][f];

            if (vCurr == vNext)
                continue;

            double rightW = W - leftW;
            double rightS1 = S1 - leftS1;
            double rightS2 = S2 - leftS2;

            if (leftW <= 0.0 || rightW <= 0.0)
                continue;

            double leftSSE = std::max(0.0, leftS2 - (leftS1 * leftS1) / leftW);
            double rightSSE = std::max(0.0, rightS2 - (rightS1 * rightS1) / rightW);
            double totalError = leftSSE + rightSSE;

            if (totalError < bestError)
            {
                bestError = totalError;
                bestFeature = f;
                bestThreshold = 0.5 * (vCurr + vNext);
            }
        }
    }

    if (bestFeature == -1)
        return nodeIdx;

    // 4. Partition packets and recurse
    std::vector<size_t> leftIdx, rightIdx;
    leftIdx.reserve(indices.size());
    rightIdx.reserve(indices.size());

    for (size_t idx : indices)
    {
        if (X[idx][bestFeature] <= bestThreshold)
        {
            leftIdx.push_back(idx);
        }
        else
        {
            rightIdx.push_back(idx);
        }
    }

    if (leftIdx.empty() || rightIdx.empty())
        return nodeIdx;

    int leftChild = build(X, targets, sampleWeights, leftIdx, currentDepth + 1);
    int rightChild = build(X, targets, sampleWeights, rightIdx, currentDepth + 1);

    nodes[nodeIdx].feature = bestFeature;
    nodes[nodeIdx].threshold = bestThreshold;
    nodes[nodeIdx].left = leftChild;
    nodes[nodeIdx].right = rightChild;

    return nodeIdx;
}

int DecisionTree::leafIndex(const std::vector<double>& readings) const
{
    if (nodes.empty())
        return -1;

    int curr = 0;

    while (curr >= 0 && curr < static_cast<int>(nodes.size()))
    {
        const Node& n = nodes[curr];

        if (n.feature == -1 || n.left == -1 || n.right == -1)
            break;

        curr = (readings[n.feature] <= n.threshold) ? n.left : n.right;
    }

    return curr;
}

void DecisionTree::setLeafValue(int nodeIdx, double newValue)
{
    if (nodeIdx >= 0 && nodeIdx < static_cast<int>(nodes.size()))
    {
        nodes[nodeIdx].value = newValue;
    }
}

double DecisionTree::value(const std::vector<double>& readings) const
{
    int idx = leafIndex(readings);

    if (idx < 0)
        return 0.0;

    return nodes[idx].value;
}

double DecisionTree::predict_proba(const std::vector<double>& readings) const
{
    double v = value(readings);

    if (v < 0.0) 
        return 0.0;
    if (v > 1.0) 
        return 1.0;

    return v;
}

int DecisionTree::predict(const std::vector<double>& readings, double threshold) const
{
    return predict_proba(readings) >= threshold ? 1 : 0;
}

void DecisionTree::export_for_esp32() const
{
    std::cout << "\nData required for ESP32S3 (DecisionTree nodes=" << nodes.size()
              << ", depth=" << actualDepth << ")\n";
    std::cout << std::fixed << std::setprecision(8);

    std::cout << "const int DT_NODE_COUNT = " << nodes.size() << ";\n";

    std::cout << "const int DT_FEATURE[" << nodes.size() << "] = { ";
    
    for (size_t i = 0; i < nodes.size(); ++i)
    {
        std::cout << nodes[i].feature << (i + 1 < nodes.size() ? ", " : "");
    }

    std::cout << " };\n";

    std::cout << "const float DT_THRESHOLD[" << nodes.size() << "] = { ";

    for (size_t i = 0; i < nodes.size(); ++i)
    {
        std::cout << nodes[i].threshold << "f" << (i + 1 < nodes.size() ? ", " : "");
    }

    std::cout << " };\n";

    std::cout << "const int DT_LEFT[" << nodes.size() << "] = { ";

    for (size_t i = 0; i < nodes.size(); ++i)
    {
        std::cout << nodes[i].left << (i + 1 < nodes.size() ? ", " : "");
    }

    std::cout << " };\n";

    std::cout << "const int DT_RIGHT[" << nodes.size() << "] = { ";

    for (size_t i = 0; i < nodes.size(); ++i)
    {
        std::cout << nodes[i].right << (i + 1 < nodes.size() ? ", " : "");
    }

    std::cout << " };\n";

    std::cout << "const float DT_VALUE[" << nodes.size() << "] = { ";

    for (size_t i = 0; i < nodes.size(); ++i)
    {
        std::cout << nodes[i].value << "f" << (i + 1 < nodes.size() ? ", " : "");
    }
    
    std::cout << " };\n\n";
}