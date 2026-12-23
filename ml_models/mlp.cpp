#include <algorithm>
#include <cmath>
#include <limits>
#include "header/mlp.h"
#include "header/mlUtils.h"
#include <random>
#include <iostream>
#include <iomanip>

MLP::MLP(int hidden, double learningRate, int maxEpochs, double alpha, int batchSize, bool balanced, unsigned seed)
{
    this->n_hidden = hidden;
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

double MLP::forward(const std::vector<double>& standardisedInput, std::vector<double>* hidden_pre, std::vector<double>* hidden) const
{
    double out = outputBias;

    for(int h = 0; h < n_hidden; ++h)
    {
        double preActivation = hiddenBias[h];

        for(size_t j = 0; j < standardisedInput.size(); ++j)
        {
            preActivation += inputToHiddenWeights[h][j] * standardisedInput[j];
        }

        double activation = preActivation > 0.0 ? preActivation: 0.0;

        if(hidden_pre)
        {
            (*hidden_pre)[h] = preActivation;
        }

        if(hidden)
        {
            (*hidden)[h] = activation;
        }

        out += hiddenToOutputWeights[h] * activation;
    }

    return sigmoid(out);
}

void MLP::fit(const std::vector<std::vector<double>>& readings, const std::vector<int>& categories)
{
    size_t numberOfPackets = readings.size();
    size_t numberOfReadingsPacket = readings[0].size();
    std::mt19937 randomNumberGenerator(seed);

    means.assign(numberOfReadingsPacket, 0.0);
    stds.assign(numberOfReadingsPacket, 1.0);

    for(size_t j = 0; j < numberOfReadingsPacket; ++j)
    {
        double sumOfAllValues = 0.0, sumOfSquaredDifferencesFromMean = 0.0;

        for(size_t i = 0; i < numberOfPackets; ++i)
        {
            sumOfAllValues += readings[i][j];
        }

        means[j] = sumOfAllValues / numberOfPackets;

        for(size_t i = 0; i < numberOfPackets; ++i)
        {
            sumOfSquaredDifferencesFromMean += (readings[i][j] - means[j]) * (readings[i][j] - means[j]);
        }

        stds[j] = std::sqrt(sumOfSquaredDifferencesFromMean / numberOfPackets);

        if(stds[j] == 0.0)
        {
            stds[j] = 1.0;
        }
    }

    std::vector<std::vector<double>> standardisedTrainingDataCopy(numberOfPackets, std::vector<double>(numberOfReadingsPacket));

    for(size_t i = 0; i < numberOfPackets; ++i)
    {
        for(size_t j = 0; j < numberOfReadingsPacket; ++j)
        {
            standardisedTrainingDataCopy[i][j] = (readings[i][j] - means[j]) / stds[j];
        }
    }

    std::vector<double> weights = balanced? balancedWeights(categories): std::vector<double>(numberOfPackets, 1.0);

    double boundOne = std::sqrt(6.0 / (numberOfReadingsPacket + n_hidden));
    double boundTwo = std::sqrt(6.0 / (n_hidden + 1));
    
    std::uniform_real_distribution<double> uOne(-boundOne, boundOne), uTwo(-boundTwo, boundTwo);
    inputToHiddenWeights.assign(n_hidden, std::vector<double>(numberOfReadingsPacket));
    hiddenBias.assign(n_hidden, 0.0);
    hiddenToOutputWeights.assign(n_hidden, 0.0);

    for(int h = 0; h < n_hidden; ++h)
    {
        for(size_t j = 0; j < numberOfReadingsPacket; ++j)
        {
            inputToHiddenWeights[h][j] = uOne(randomNumberGenerator);
        }

        hiddenBias[h] = uOne(randomNumberGenerator);
        hiddenToOutputWeights[h] = uTwo(randomNumberGenerator);
    }

    outputBias = uTwo(randomNumberGenerator);

    //Adam optimizer state
    std::vector<std::vector<double>> mwOne(n_hidden, std::vector<double>(numberOfReadingsPacket, 0.0)), vwOne = mwOne; //m and v for each input-to-hidden weight inputToHiddenWeights[h][j]
    std::vector<double> mbOne(n_hidden, 0.0), vbOne = mbOne; //m and v for each hidden bias hiddenBias[h]
    std::vector<double> mwTwo = mbOne, vwTwo = mbOne; //m and v for each hidden-to-output weight hiddenToOutputWeights[h]
    double mbTwo = 0.0, vbTwo = 0.0; //m and v for the output bias
    const double betaOne = 0.9; //how much m remembers past gradients
    const double betaTwo = 0.999; //how much v remembers
    const double eps = 1e-8; //tiny number that prevents division by zero when v is 0
    const double tol = 1e-4; //the smallest drop in loss that counts as an improvement
    const int n_iter_no_change = 10; //how many epochs in a row may pass without improvement before stopping
    long step = 0; //counts the Adam updates (one per mini-batch)
    
    std::vector<size_t> packetNumbers(numberOfPackets);
    std::iota(packetNumbers.begin(), packetNumbers.end(), 0);
    std::vector<double> pre(n_hidden), hid(n_hidden);
    double best_loss = std::numeric_limits<double>::infinity(); //lowest average loss of any epoch so far
    int no_improve = 0; //epochs in a row without improvement
    size_t actualMinibatchSize = std::min<size_t>(batchSize, numberOfPackets);

    for(epochsRun = 1; epochsRun <= maxEpochs; ++epochsRun)
    {
        std::shuffle(packetNumbers.begin(), packetNumbers.end(), randomNumberGenerator);
        double epochLoss = 0.0;

        for(size_t start = 0; start < numberOfPackets; start += actualMinibatchSize)
        {
            size_t end = std::min(start + actualMinibatchSize, numberOfPackets), realSizeOfCurrentBatch = end - start;
            std::vector<std::vector<double>> gwOne(n_hidden, std::vector<double>(numberOfReadingsPacket, 0.0));
            std::vector<double> gbOne(n_hidden, 0.0), gwTwo(n_hidden, 0.0);
            double gbTwo = 0.0;

            for(size_t k = start; k < end; ++k)
            {
                size_t i = packetNumbers[k];
                double p = forward(standardisedTrainingDataCopy[i],&pre,&hid);
                double pc = std::min(std::max(p, 1e-12), 1.0 - 1e-12);
                epochLoss += weights[i] * -(categories[i] * std::log(pc) + (1 - categories[i]) * std::log(1.0 - pc));

                double dout = weights[i] * (p - categories[i]) / realSizeOfCurrentBatch;
                gbTwo += dout;

                for(int h = 0; h < n_hidden; ++h)
                {
                    gwTwo[h] += dout * hid[h];
                    double dh = pre[h] > 0.0 ? dout * hiddenToOutputWeights[h] : 0.0;
                    gbOne[h] += dh;

                    for(size_t j = 0; j < numberOfReadingsPacket; ++j)
                    {
                        gwOne[h][j] += dh * standardisedTrainingDataCopy[i][j];
                    }
                }
            }

            //L2 penalty on the weights
            for(int h = 0; h < n_hidden; ++h)
            {
                gwTwo[h] += alpha * hiddenToOutputWeights[h] / realSizeOfCurrentBatch;

                for(size_t j = 0; j < numberOfReadingsPacket; ++j)
                {
                    gwOne[h][j] += alpha * inputToHiddenWeights[h][j] / realSizeOfCurrentBatch;
                }
            }

            //Adam update
            ++step;
            double lr_t = learningRate * std::sqrt(1.0 - std::pow(betaTwo, step)) / (1.0 - std::pow(betaOne, step));
            auto adam = [&](double& param, double g, double& m, double& v)
            {
                m = betaOne * m + (1.0 - betaOne) * g;
                v = betaTwo * v + (1.0 - betaTwo) * g * g;
                param -= lr_t * m / (std::sqrt(v) + eps);
            };

            for(int h = 0; h < n_hidden; ++h)
            {
                for(size_t j = 0; j < numberOfReadingsPacket; ++j)
                {
                    adam(inputToHiddenWeights[h][j], gwOne[h][j], mwOne[h][j], vwOne[h][j]);
                }

                adam(hiddenBias[h], gbOne[h], mbOne[h], vbOne[h]);
                adam(hiddenToOutputWeights[h], gwTwo[h], mwTwo[h], vwTwo[h]);
            }

            adam(outputBias, gbTwo, mbTwo, vbTwo);
        }

        epochLoss /= numberOfPackets;

        if(epochLoss > best_loss - tol)
        {
            ++no_improve;
        }
        else
        {
            no_improve = 0;
        }

        best_loss = std::min(best_loss, epochLoss);

        if(no_improve > n_iter_no_change)
        {
            break;
        }
    }    
}

double MLP::predict_proba(const std::vector<double>& x) const
{
    std::vector<double> z(x.size());

    for(size_t j = 0; j < x.size(); ++j)
    {
        z[j] = (x[j] - means[j]) / stds[j];
    }

    return forward(z);
}

int MLP::predict(const std::vector<double>& x, double threshold) const
{
    return predict_proba(x) >= threshold ? 1: 0;
}

void MLP::export_for_esp32() const
{
    std::cout << "\nData required for ESP32S3 (MLP " << means.size() << "-" << n_hidden << "-1) \n";
    std::cout << std::fixed << std::setprecision(8);
    
    auto print_array = [](const std::string& name, const std::vector<double>& vec)
    {
        std::cout << "const float " << name << "[" << vec.size() << "] = { ";

        for(size_t i = 0; i < vec.size(); ++i)
        {
            std::cout << vec[i] << "f" << (i < vec.size() - 1? ", ": "");
        }

        std::cout << " };\n";
    };

    std::cout << "const int N_INPUTS = " << means.size() << ";\n";
    std::cout << "const int N_HIDDEN = " << n_hidden << ";\n";

    print_array("MEANS", means);
    print_array("STDS", stds);

    std::cout << "const float W1[" << inputToHiddenWeights.size() << "][" 
              << (inputToHiddenWeights.empty() ? 0: inputToHiddenWeights.size()) << "] = {\n";

    for(size_t h = 0; h < inputToHiddenWeights.size(); ++h)
    {
        std::cout << "   {";

        for(size_t j = 0; j < inputToHiddenWeights.size(); ++j)
        {
            std::cout <<  inputToHiddenWeights[h][j] << "f" << ( j < inputToHiddenWeights[h].size() - 1 ? ", " : "");
        }

        std::cout << " }" << ( h < inputToHiddenWeights.size() - 1 ? "," : "") << "\n";
    }

    std::cout << "};\n";

    print_array("hiddenBias", hiddenBias);
    print_array("hiddenToOutputWeights", hiddenToOutputWeights);
    std::cout << "const float outputBias = " << outputBias << "f;\n\n";
}