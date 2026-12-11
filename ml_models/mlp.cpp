#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include "header/mlp.h"
#include "header/mlUtils.h"

MLP::MLP(int hidden, double learningRate, int maxEpochs, double alpha, int batchSize, bool balanced, unsigned seed)
{
    this->hidden = hidden;
    this->learningRate = learningRate;
    this->maxEpochs = maxEpochs;
    this->alpha = alpha;
    this->batchSize = batchSize;
    this->balanced = balanced;
    this->seed = seed;
}

double MLP::sigmoid(double standardisedInput)
{
    if(standardisedInput >= 0) 
        return 1.0 / (1.0 + std::exp(-standardisedInput));
    double exponential = std::exp(standardisedInput);
    return exponential / (1.0 + exponential);
}