#pragma once
#include <vector>

class LogisticRegression 
{
    private:

        std::vector<double> weights;
        std::vector<double> means;
        std::vector<double> stds;
        double bias;
        double learning_rate;
        int epochs;

        double sigmoid(double z) const;

    public:

        LogisticRegression(double lr = 0.5, int ep = 10000);

        void fit(std::vector<std::vector<double>> X, const std::vector<int>& y);
        double predict_proba(const std::vector<double>& x) const;
        int predict(const std::vector<double>& x, double threshold = 0.5) const;
        void export_for_esp32() const;
};