#pragma once
#include <string>
#include <vector>

class RbfSVM
{
    public:
        RbfSVM(double C = 1.0, const std::string& gammaMode = "scale", double gammaValue = -1.0,
               double tol = 1e-3, int maxIter = 5000, bool balanced = true, unsigned seed = 42);

        void fit(const std::vector<std::vector<double>>& readings, const std::vector<int>& category);
        double decision_function(const std::vector<double>& readings) const;
        double predict_proba(const std::vector<double>& readings) const;
        int predict(const std::vector<double>& readings, double threshold = 0.5) const;
        void export_for_esp32() const;

        size_t support_vector_count() const { return supportVectors.size(); }
        double rho() const { return rhoValue; }
        double gamma() const { return effectiveGamma; }

    private:
        double C;
        std::string gammaMode;
        double gammaValue;
        double tol;
        int maxIter;
        bool balanced;
        unsigned seed;

        double effectiveGamma = 0.0;
        double rhoValue = 0.0;

        std::vector<double> means, stds;
        std::vector<std::vector<double>> supportVectors;
        std::vector<double> dualCoefs;

        double kernel(const std::vector<double>& a, const std::vector<double>& b) const;
        static double sigmoid(double x);
};