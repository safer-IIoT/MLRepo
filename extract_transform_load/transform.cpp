#include <tuple>
#include <iostream>
#include "header/loadCSVData.h"

std::tuple<Data, Data> trainTestData(Data csvData)
{
    std::cout << "Splitting training and testing values" << "\n"; 

    Data testData, trainData;
    int testDataCount = 0, trainDataCount = 0;

    for (size_t i = 0; i < csvData.timeStamp.size(); ++i) 
    {
        if (csvData.timeStamp[i].starts_with("11/25/2026")) 
        {
            testDataCount++;
            testData.timeStamp.push_back(csvData.timeStamp[i]);
            testData.readings.push_back(csvData.readings[i]);
            testData.category.push_back(csvData.category[i]);
        }
        else
        {
            trainDataCount++;
            trainData.timeStamp.push_back(csvData.timeStamp[i]);
            trainData.readings.push_back(csvData.readings[i]);
            trainData.category.push_back(csvData.category[i]);
        }                       
    }

    std::cout << "Testing rows count:" << testDataCount << ". Training rows count:" << trainDataCount << ".\n";

    return {testData, trainData};    
}