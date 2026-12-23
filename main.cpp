#include <iostream>
#include "extract_transform_load/header/extract.h"
#include "extract_transform_load/header/transform.h"
#include "ml_models/header/logisticRegression.h"
#include "ml_models/header/mlp.h"
#include "ml_models/header/rbfSvm.h"
#include "ml_models/header/dt.h"

void modelMetrics(size_t size, int truePositive, int falseNegative, int trueNegative, int falsePositive)
{
    double accuracy  = static_cast<double>(truePositive + trueNegative) / size * 100.0;
    double precision = (truePositive + falsePositive > 0) ? static_cast<double>(truePositive) / (truePositive + falsePositive) * 100.0 : 0.0;
    double recall    = (truePositive + falseNegative > 0) ? static_cast<double>(truePositive) / (truePositive + falseNegative) * 100.0 : 0.0;

    std::cout << "True Positives  (TP): " << truePositive << "\n";
    std::cout << "False Negatives (FN): " << falseNegative << "\n";
    std::cout << "True Negatives  (TN): " << trueNegative << "\n";
    std::cout << "False Positives (FP): " << falsePositive << "\n";
    std::cout << "Accuracy:  " << accuracy  << "%\n";
    std::cout << "Precision: " << precision << "%\n";
    std::cout << "Recall:    " << recall    << "% (Gas Detection Rate)\n";  
}

#pragma region Logistic Regression
LogisticRegression generateLogisticRegressionModel(Data trainData, Data testData)
{
    std::cout << "Generating Logistic Regression model started \n";
    LogisticRegression model(0.5, 10000);
    model.fit(trainData.readings, trainData.category);

    int truePositive = 0;
    int falseNegative = 0;
    int trueNegative = 0;
    int falsePositive = 0;

    for (size_t i = 0; i < testData.readings.size(); ++i) 
    {
        int actual = testData.category[i];
        int predicted = model.predict(testData.readings[i]);

        if (actual == 1 && predicted == 1) 
        {
            truePositive++;
        } 
        else if (actual == 1 && predicted == 0) 
        {
            falseNegative++;
        } 
        else if (actual == 0 && predicted == 0) 
        {
            trueNegative++;
        } 
        else if (actual == 0 && predicted == 1) 
        {
            falsePositive++;
        }
    }

    std::cout << "\n--- Evaluation Results for Logistic Regression ---\n";
    modelMetrics(testData.readings.size(), truePositive, falseNegative, trueNegative, falsePositive);

    model.export_for_esp32(); // Use this to get data for ESP32S3

    std::cout << "Generating Logistic Regression model ended \n";
      
    return model;
}

void predictClassWithLogisticRegression(LogisticRegression model, std::vector<double> sample)
{
    std::cout << "Predicting class with Logistic Regression \n";

    int predicted_class = model.predict(sample);
    double probability = model.predict_proba(sample);

    std::cout << "Predicted Class: " << predicted_class << " (Confidence: " << probability * 100.0 << "%)\n";
}

#pragma endregion

#pragma region MLP

MLP generateMLPModel(Data trainData, Data testData)
{
    std::cout << "Generating MLP model started \n";
    MLP model(8);
    model.fit(trainData.readings, trainData.category);

    std::cout << "MLP stopped after " << model.epochs() << "epochs \n";

    int truePositive = 0;
    int falseNegative = 0;
    int trueNegative = 0;
    int falsePositive = 0;

    for (size_t i = 0; i < testData.readings.size(); ++i) 
    {
        int actual = testData.category[i];
        int predicted = model.predict(testData.readings[i]);

        if (actual == 1 && predicted == 1) 
        {
            truePositive++;
        } 
        else if (actual == 1 && predicted == 0) 
        {
            falseNegative++;
        } 
        else if (actual == 0 && predicted == 0) 
        {
            trueNegative++;
        } 
        else if (actual == 0 && predicted == 1) 
        {
            falsePositive++;
        }
    }

    std::cout << "\n--- Evaluation Results for MLP ---\n";
    modelMetrics(testData.readings.size(), truePositive, falseNegative, trueNegative, falsePositive);

    model.export_for_esp32(); // Use this to get data for ESP32S3

    std::cout << "Generating MLP model ended \n";
      
    return model;
}

void predictClassWithMLP(MLP model, std::vector<double> sample)
{
    std::cout << "Predicting class with MLP \n";

    int predicted_class = model.predict(sample);
    double probability = model.predict_proba(sample);

    std::cout << "Predicted Class: " << predicted_class << " (Confidence: " << probability * 100.0 << "%)\n";
}

#pragma endregion

#pragma region RbfSVM

RbfSVM generateRbfSVMModel(Data trainData, Data testData)
{
    std::cout << "Generating RBF SVM model started \n";
    RbfSVM model(1.0, "scale", -1.0, 1e-3, 2000, true, 42);
    model.fit(trainData.readings, trainData.category);

    int truePositive = 0, falseNegative = 0, trueNegative = 0, falsePositive = 0;
    for (size_t i = 0; i < testData.readings.size(); ++i)
    {
        int actual = testData.category[i];
        int predicted = model.predict(testData.readings[i]);
        if (actual == 1 && predicted == 1) truePositive++;
        else if (actual == 1 && predicted == 0) falseNegative++;
        else if (actual == 0 && predicted == 0) trueNegative++;
        else if (actual == 0 && predicted == 1) falsePositive++;
    }

    std::cout << "\n--- Evaluation Results for RBF SVM ---\n";
    modelMetrics(testData.readings.size(), truePositive, falseNegative, trueNegative, falsePositive);
    model.export_for_esp32();
    std::cout << "Generating RBF SVM model ended \n";
    return model;
}

void predictClassWithRbfSVM(RbfSVM model, std::vector<double> sample)
{
    int predicted_class = model.predict(sample);
    double probability = model.predict_proba(sample);
    std::cout << "Predicted Class: " << predicted_class << " (Confidence: " << probability * 100.0 << "%)\n";
}

#pragma endregion

#pragma region DecisionTree
DecisionTree generateDecisionTreeModel(Data trainData, Data testData)
{
    std::cout << "Generating Decision Tree model started \n";
    DecisionTree model(8, 10, 5, true, 42);
    model.fit(trainData.readings, trainData.category);

    int truePositive = 0, falseNegative = 0, trueNegative = 0, falsePositive = 0;
    for (size_t i = 0; i < testData.readings.size(); ++i)
    {
        int actual = testData.category[i];
        int predicted = model.predict(testData.readings[i]);
        if (actual == 1 && predicted == 1) truePositive++;
        else if (actual == 1 && predicted == 0) falseNegative++;
        else if (actual == 0 && predicted == 0) trueNegative++;
        else if (actual == 0 && predicted == 1) falsePositive++;
    }

    std::cout << "\n--- Evaluation Results for Decision Tree ---\n";
    modelMetrics(testData.readings.size(), truePositive, falseNegative, trueNegative, falsePositive);
    model.export_for_esp32();
    std::cout << "Generating Decision Tree model ended \n";
    return model;
}

void predictClassWithDecisionTree(DecisionTree model, std::vector<double> sample)
{
    int predicted_class = model.predict(sample);
    double probability = model.predict_proba(sample);
    std::cout << "Predicted Class: " << predicted_class << " (Confidence: " << probability * 100.0 << "%)\n";
}

#pragma endregion

int main()
{
    Data extracted = extractData();
    auto [trainData, testData] = trainTestData(extracted);
    
    std::vector<double> sample = { 12.28,12.19,12.25,12.28,11.61,12.28,12.86,12.19,12.6,40.36,43.29,41.17,41.23,40.88,41.49 };
    
    LogisticRegression logisticRegressionModel = generateLogisticRegressionModel(trainData, testData);
    predictClassWithLogisticRegression(logisticRegressionModel, sample);

    MLP mlpModel = generateMLPModel(trainData, testData);
    predictClassWithMLP(mlpModel, sample);
    
    RbfSVM rbfSVMmodel = generateRbfSVMModel(trainData, testData);
    predictClassWithRbfSVM(rbfSVMmodel, sample);

    DecisionTree decisionTreemodel = generateDecisionTreeModel(trainData, testData);
    predictClassWithDecisionTree(decisionTreemodel, sample);

    return 0;
}