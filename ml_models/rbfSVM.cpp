#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include "header/rbfSvm.h"
#include "header/mlUtils.h"

RbfSVM::RbfSVM(double C, const std::string& gammaMode, double gammaValue,
               double tol, int maxIter, bool balanced, unsigned seed)
{
    this->C = C;
    this->gammaMode = gammaMode;
    this->gammaValue = gammaValue;
    this->tol = tol;
    this->maxIter = maxIter;
    this->balanced = balanced;
    this->seed = seed;
}

double RbfSVM::sigmoid(double x)
{
    if (x >= 0.0)
    {
        return 1.0 / (1.0 + std::exp(-x));
    }

    double e = std::exp(x);
    return e / (1.0 + e);
}

double RbfSVM::kernel(const std::vector<double>& a, const std::vector<double>& b) const
{
    double sqDist = 0.0;

    for (size_t j = 0; j < a.size(); ++j)
    {
        double diff = a[j] - b[j];
        sqDist += diff * diff;
    }

    return std::exp(-effectiveGamma * sqDist);
}

void RbfSVM::fit(const std::vector<std::vector<double>>& readings, const std::vector<int>& categories)
{
    const size_t n = readings.size();
    supportVectors.clear();
    dualCoefs.clear();
    rhoValue = 0.0;
    
    if (n == 0) 
        return;

    const size_t d = readings[0].size();

    // 1. Standardise inputs using training data only (mean 0, std 1)
    means.assign(d, 0.0);
    stds.assign(d, 1.0);

    for (size_t j = 0; j < d; ++j)
    {
        double sum = 0.0;

        for (size_t i = 0; i < n; ++i)
        {
            sum += readings[i][j];
        }

        means[j] = sum / static_cast<double>(n);

        double sqDiffSum = 0.0;

        for (size_t i = 0; i < n; ++i)
        {
            double diff = readings[i][j] - means[j];
            sqDiffSum += diff * diff;
        }

        double variance = sqDiffSum / static_cast<double>(n);
        stds[j] = (variance > 0.0) ? std::sqrt(variance) : 1.0;
    }

    std::vector<std::vector<double>> X(n, std::vector<double>(d));
    double stdSum = 0.0, stdSqSum = 0.0;
    const size_t totalEntries = n * d;

    for (size_t i = 0; i < n; ++i)
    {
        for (size_t j = 0; j < d; ++j)
        {
            double z = (readings[i][j] - means[j]) / stds[j];
            X[i][j] = z;
            stdSum += z;
            stdSqSum += z * z;
        }
    }

    // 2. Choose gamma ("scale": 1 / (d * Var(X_std)))
    if (gammaMode == "value" && gammaValue > 0.0)
    {
        effectiveGamma = gammaValue;
    }
    else
    {
        double stdMean = stdSum / static_cast<double>(totalEntries);
        double stdVar = (stdSqSum / static_cast<double>(totalEntries)) - (stdMean * stdMean);
        effectiveGamma = (stdVar > 0.0) ? (1.0 / (static_cast<double>(d) * stdVar))
                                        : (1.0 / static_cast<double>(d));
    }

    // 3. Labels (-1 NoSmoke, +1 Detected) and per-sample limits C_b[i] = C * balancedWeight[i]
    std::vector<int> y(n);

    for (size_t i = 0; i < n; ++i)
    {
        y[i] = (categories[i] == 1) ? 1 : -1;
    }

    std::vector<double> weights = balanced
        ? balancedWeights(categories)
        : std::vector<double>(n, 1.0);

    std::vector<double> Cb(n);

    for (size_t i = 0; i < n; ++i)
    {
        Cb[i] = C * weights[i];
    }

    // Optional Gram cache when memory allows; falls back to on-the-fly kernel evaluation
    const bool useCache = (n <= 4000);
    std::vector<std::vector<double>> K;

    if (useCache)
    {
        K.assign(n, std::vector<double>(n, 0.0));

        for (size_t i = 0; i < n; ++i)
        {
            K[i][i] = 1.0;

            for (size_t j = i + 1; j < n; ++j)
            {
                double val = kernel(X[i], X[j]);
                K[i][j] = val;
                K[j][i] = val;
            }
        }
    }

    auto getK = [&](size_t i, size_t j) -> double 
    {
        return useCache ? K[i][j] : kernel(X[i], X[j]);
    };

    // 4. Gradient-based SMO (LIBSVM / scikit-learn working set selection)
    std::vector<double> alpha(n, 0.0);
    std::vector<double> G(n, -1.0);
    const double eps = 1e-12;
    const double tau = 1e-12;

    for (int iter = 0; iter < maxIter; ++iter)
    {
        double Gmax = -std::numeric_limits<double>::infinity();
        int iMax = -1;

        double Gmin = std::numeric_limits<double>::infinity();
        int jMin = -1;

        for (size_t t = 0; t < n; ++t)
        {
            const double score = -static_cast<double>(y[t]) * G[t];

            const bool inUp = (y[t] == 1 && alpha[t] < Cb[t] - eps) ||
                              (y[t] == -1 && alpha[t] > eps);
            if (inUp && score >= Gmax)
            {
                Gmax = score;
                iMax = static_cast<int>(t);
            }

            const bool inLow = (y[t] == 1 && alpha[t] > eps) ||
                               (y[t] == -1 && alpha[t] < Cb[t] - eps);

            if (inLow && score <= Gmin)
            {
                Gmin = score;
                jMin = static_cast<int>(t);
            }
        }

        if (iMax == -1 || jMin == -1 || (Gmax - Gmin) <= tol)
            break;

        const size_t i = static_cast<size_t>(iMax);
        const size_t j = static_cast<size_t>(jMin);

        const double kII = getK(i, i);
        const double kJJ = getK(j, j);
        const double kIJ = getK(i, j);
        double quadCoef = kII + kJJ - 2.0 * kIJ;

        if (quadCoef <= tau)
        {
            quadCoef = tau;
        }

        const double oldAlphaI = alpha[i];
        const double oldAlphaJ = alpha[j];

        // Feasible step along y_i * d_alpha_i + y_j * d_alpha_j = 0
        const double yi = static_cast<double>(y[i]);
        const double yj = static_cast<double>(y[j]);
        const double s = -yi * (yi * G[i] - yj * G[j]) / quadCoef;

        if (y[i] != y[j])
        {
            double diff = alpha[i] - alpha[j];
            alpha[i] += s;
            alpha[j] += s;

            if (diff > 0.0)
            {
                if (alpha[j] < 0.0)
                {
                    alpha[j] = 0.0; alpha[i] = diff; 
                }
            }
            else
            {
                if (alpha[i] < 0.0) 
                {
                    alpha[i] = 0.0; alpha[j] = -diff; 
                }
            }

            if (diff > Cb[i] - Cb[j])
            {
                if (alpha[i] > Cb[i]) 
                {
                    alpha[i] = Cb[i]; 
                    alpha[j] = Cb[i] - diff; 
                }
            }
            else
            {
                if (alpha[j] > Cb[j]) 
                {
                    alpha[j] = Cb[j]; 
                    alpha[i] = Cb[j] + diff; 
                }
            }
        }
        else
        {
            double sum = alpha[i] + alpha[j];
            alpha[i] += s;
            alpha[j] -= s;

            if (sum > Cb[i])
            {
                if (alpha[i] > Cb[i]) 
                {
                    alpha[i] = Cb[i]; 
                    alpha[j] = sum - Cb[i]; 
                }
            }
            else
            {
                if (alpha[j] < 0.0)
                {
                    alpha[j] = 0.0; 
                    alpha[i] = sum; 
                }
            }

            if (sum > Cb[j])
            {
                if (alpha[j] > Cb[j]) 
                { 
                    alpha[j] = Cb[j]; 
                    alpha[i] = sum - Cb[j]; 
                }
            }
            else
            {
                if (alpha[i] < 0.0) 
                {
                    alpha[i] = 0.0; 
                    alpha[j] = sum; 
                }
            }
        }

        const double deltaAlphaI = alpha[i] - oldAlphaI;
        const double deltaAlphaJ = alpha[j] - oldAlphaJ;

        // Update gradient G for every training packet
        if (std::abs(deltaAlphaI) > 0.0 || std::abs(deltaAlphaJ) > 0.0)
        {
            for (size_t t = 0; t < n; ++t)
            {
                G[t] += static_cast<double>(y[t]) *
                        (yi * getK(t, i) * deltaAlphaI + yj * getK(t, j) * deltaAlphaJ);
            }
        }
    }

    // 5. Compute rho from free SVs; fallback uses LIBSVM-style min/max over bound sets
    double freeSum = 0.0;
    int freeCount = 0;
    double ubMin = std::numeric_limits<double>::infinity();
    double lbMax = -std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < n; ++i)
    {
        const double yGrad = static_cast<double>(y[i]) * G[i];

        if (alpha[i] > eps && alpha[i] < Cb[i] - eps)
        {
            freeSum += yGrad;
            freeCount++;
        }
        else if ((y[i] == 1 && alpha[i] <= eps) || (y[i] == -1 && alpha[i] >= Cb[i] - eps))
        {
            ubMin = std::min(ubMin, yGrad);
        }
        else if ((y[i] == 1 && alpha[i] >= Cb[i] - eps) || (y[i] == -1 && alpha[i] <= eps))
        {
            lbMax = std::max(lbMax, yGrad);
        }
    }

    if (freeCount > 0)
    {
        rhoValue = freeSum / static_cast<double>(freeCount);
    }
    else if (ubMin < std::numeric_limits<double>::infinity() && lbMax > -std::numeric_limits<double>::infinity())
    {
        rhoValue = 0.5 * (ubMin + lbMax);
    }
    else
    {
        rhoValue = 0.0;
    }

    // 6. Keep only support vectors with alpha > 0, storing standardised readings and coef = alpha * y
    for (size_t i = 0; i < n; ++i)
    {
        if (alpha[i] > eps)
        {
            supportVectors.push_back(X[i]);
            dualCoefs.push_back(alpha[i] * static_cast<double>(y[i]));
        }
    }
}

double RbfSVM::decision_function(const std::vector<double>& readings) const
{
    std::vector<double> z(readings.size());

    for (size_t j = 0; j < readings.size(); ++j)
    {
        z[j] = (readings[j] - means[j]) / stds[j];
    }

    double fx = -rhoValue;

    for (size_t i = 0; i < supportVectors.size(); ++i)
    {
        fx += dualCoefs[i] * kernel(supportVectors[i], z);
    }

    return fx;
}

double RbfSVM::predict_proba(const std::vector<double>& readings) const
{
    return sigmoid(decision_function(readings));
}

int RbfSVM::predict(const std::vector<double>& readings, double threshold) const
{
    return predict_proba(readings) >= threshold ? 1 : 0;
}

void RbfSVM::export_for_esp32() const
{
    const size_t nFeatures = means.size();
    const size_t nSV = supportVectors.size();

    std::cout << "\nData required for ESP32S3 (RbfSVM features=" << nFeatures
              << ", support_vectors=" << nSV << ")\n";
    std::cout << std::fixed << std::setprecision(8);

    std::cout << "const int SVM_N_FEATURES = " << nFeatures << ";\n";
    std::cout << "const int SVM_N_SUPPORT_VECTORS = " << nSV << ";\n";
    std::cout << "const float SVM_GAMMA = " << effectiveGamma << "f;\n";
    std::cout << "const float SVM_RHO = " << rhoValue << "f;\n";

    auto print_vec = [](const std::string& name, const std::vector<double>& v)
    {
        std::cout << "const float " << name << "[" << v.size() << "] = { ";
        
        for (size_t i = 0; i < v.size(); ++i)
        {
            std::cout << v[i] << "f" << (i + 1 < v.size() ? ", " : "");
        }

        std::cout << " };\n";
    };

    print_vec("SVM_MEANS", means);
    print_vec("SVM_STDS", stds);
    print_vec("SVM_COEFS", dualCoefs);

    std::cout << "const float SVM_SUPPORT_VECTORS[" << nSV << "][" << nFeatures << "] = {\n";

    for (size_t i = 0; i < nSV; ++i)
    {
        std::cout << "   { ";

        for (size_t j = 0; j < nFeatures; ++j)
        {
            std::cout << supportVectors[i][j] << "f" << (j + 1 < nFeatures ? ", " : "");
        }
        
        std::cout << " }" << (i + 1 < nSV ? "," : "") << "\n";
    }
    std::cout << "};\n\n";
}