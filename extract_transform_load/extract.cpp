#include "header/loadCSVData.h"
#include "header/transform.h"
#include "../ml_models/header/logisticRegression.h"

int main()
{
  Data extracted = extractData();
  auto [trainData, testData] = trainTestData(extracted);
  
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

  std::vector<double> new_sample = { 11.67,11.83,11.7,11.54,11.64,11.64,11.64,11.57,11.67,11.61,11.51,11.64,11.64,11.67,11.57 };

  int predicted_class = model.predict(new_sample);
  double probability = model.predict_proba(new_sample);

  std::cout << "Predicted Class: " << predicted_class << " (Confidence: " << probability * 100.0 << "%)\n";

  return 0;
}