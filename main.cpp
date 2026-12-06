#include <iostream>
#include "extract_transform_load/header/extract.h"
#include "extract_transform_load/header/transform.h"
#include "ml_models/header/logisticRegression.h"

LogisticRegression GenerateLogisticRegressionModel(Data trainData, Data testData)
{
  LogisticRegression model(0.05, 3000);
  model.fit(trainData.readings, trainData.category);

  int correct = 0;
  for (size_t i = 0; i < testData.readings.size(); ++i) 
  {
      if (model.predict(testData.readings[i]) == testData.category[i]) 
      {
          correct++;
      }
  }

  double accuracy = (static_cast<double>(correct) / testData.readings.size()) * 100.0;
  std::cout << "Test Accuracy: " << accuracy << "%\n";
  
  return model;
}

void PredictClassWithLogisticRegression(LogisticRegression model, std::vector<double> sample)
{
  int predicted_class = model.predict(sample);
  double probability = model.predict_proba(sample);

  std::cout << "Predicted Class: " << predicted_class << " (Confidence: " << probability * 100.0 << "%)\n";
}

int main()
{
  Data extracted = extractData();
  auto [trainData, testData] = trainTestData(extracted);

  LogisticRegression model = GenerateLogisticRegressionModel(trainData, testData);
  std::vector<double> sample = { 12.28,12.19,12.25,12.28,11.61,12.28,12.86,12.19,12.6,40.36,43.29,41.17,41.23,40.88,41.49 };
  PredictClassWithLogisticRegression(model, sample);

  return 0;
}
