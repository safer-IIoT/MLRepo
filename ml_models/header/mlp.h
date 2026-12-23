#pragma once
#include <vector>

class MLP
{
    public:
        MLP(int hidden = 8, double learningRate = 0.001, int maxEpochs = 2000,
            double alpha = 1e-4, int batchSize = 200, bool balanced = true, unsigned seed = 42);
        
        void fit(const std::vector<std::vector<double>>& readings, const std::vector<int>& category);
        double predict_proba(const std::vector<double>& readings) const;
        int predict(const std::vector<double>& readings, double threshold = 0.5) const;
        void export_for_esp32() const;

        int epochs() const { return epochsRun; }        
    
    private:
        int n_hidden;
        double learningRate;
        int maxEpochs;
        double alpha;
        int batchSize;
        bool balanced;
        unsigned seed;
        int epochsRun = 0;
        
        std::vector<double> means, stds, hiddenBias, hiddenToOutputWeights;
        std::vector<std::vector<double>> inputToHiddenWeights;
        double outputBias = 0.0;

        double forward(const std::vector<double>& standardizedInput, std::vector<double>* hiddenBeforeActivation = nullptr,
                        std::vector<double>* hiddenAfterActivation = nullptr) const;
        static double sigmoid(double standardizedInput);                
};