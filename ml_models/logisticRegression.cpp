#include <cmath>
#include <iostream>
#include <iomanip>
#include "../ml_models/header/logisticRegression.h"
#include "../ml_models/header/mlUtils.h"

LogisticRegression::LogisticRegression(double lr, int ep)
{
    bias = 0.0;
    learning_rate = lr;
    epochs = ep;
}

double LogisticRegression::sigmoid(double z) const 
{
    return 1.0 / (1.0 + std::exp(-z));
}

void LogisticRegression::fit(std::vector<std::vector<double>> readings, const std::vector<int>& category) 
{
    size_t n_samples = readings.size();
    size_t n_features = readings[0].size();

    weights.assign(n_features, 0.0);
    means.assign(n_features, 0.0);
    stds.assign(n_features, 1.0);

    std::vector<double> balancedWeight = balancedWeights(category);
    double weightSum = 0.0;

    for(double weight: balancedWeight)
        weightSum += weight;

    for (size_t j = 0; j < n_features; ++j) 
    {
        double sum = 0.0;

        for (size_t i = 0; i < n_samples; ++i) 
            sum += readings[i][j];

        means[j] = sum / n_samples;

        double sq_sum = 0.0;

        for (size_t i = 0; i < n_samples; ++i) 
        {
            sq_sum += std::pow(readings[i][j] - means[j], 2);
        }

        stds[j] = std::sqrt(sq_sum / n_samples);
        if (stds[j] == 0.0) stds[j] = 1.0;

        for (size_t i = 0; i < n_samples; ++i) 
        {
            readings[i][j] = (readings[i][j] - means[j]) / stds[j];
        }
    }

    for (int epoch = 0; epoch < epochs; ++epoch) 
    {
        std::vector<double> dw(n_features, 0.0);
        double db = 0.0;

        for (size_t i = 0; i < n_samples; ++i) 
        {
            double linear_model = bias;

            for (size_t j = 0; j < n_features; ++j) 
            {
                linear_model += weights[j] * readings[i][j];
            }

            double error = (sigmoid(linear_model) - category[i]) * balancedWeight[i];

            for (size_t j = 0; j < n_features; ++j) 
            {
                dw[j] += error * readings[i][j];
            }

            db += error;
        }

        for (size_t j = 0; j < n_features; ++j) 
        {
            weights[j] -= learning_rate * (dw[j] / weightSum);
        }

        bias -= learning_rate * (db / weightSum);
    }
}

double LogisticRegression::predict_proba(const std::vector<double>& x) const 
{
    double linear_model = bias;

    for (size_t j = 0; j < weights.size(); ++j) 
    {
        double scaled_x = (x[j] - means[j]) / stds[j];
        linear_model += weights[j] * scaled_x;
    }

    return sigmoid(linear_model);
}

int LogisticRegression::predict(const std::vector<double>& x, double threshold) const 
{
    return predict_proba(x) >= threshold ? 1 : 0;
}

void LogisticRegression::export_for_esp32() const 
{
    std::cout << "\n--- Data required for ESP32S3 ---\n";
    std::cout << std::fixed << std::setprecision(6);

    auto print_array = [](const std::string& name, const std::vector<double>& vec) 
    {
        std::cout << "const float " << name << "[" << vec.size() << "] = { ";

        for (size_t i = 0; i < vec.size(); ++i) 
        {
            std::cout << vec[i] << "f" << (i < vec.size() - 1 ? ", " : "");
        }

        std::cout << " };\n";
    };

    print_array("WEIGHTS", weights);
    print_array("MEANS", means);
    print_array("STDS", stds);
    std::cout << "const float BIAS = " << bias << "f;\n\n";
}