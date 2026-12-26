#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include "header/extract.h"
#include "header/transform.h"
#include "../ml_models/header/logisticRegression.h"
#include <thread>
#include <cstring>
#include <filesystem>

namespace
{
    bool openWithRetry(std::ifstream& file, const std::string& filename, int maxAttempts = 5)
    {
        for (int attempt = 1; attempt <= maxAttempts; ++attempt)
        {
            errno = 0;

            if (file.is_open())
            {
                file.close();
            }

            file.clear();
            file.open(filename, std::ios::in | std::ios::binary);

            if (file.is_open() && file.good())
                return true;

            if (attempt < maxAttempts)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(50 * attempt));
            }
        }
        
        return false;
    }
}

std::vector<std::string> split(const std::string& packet)
{
    std::vector<std::string> values;
    std::stringstream stringStream(packet);
    std::string item;

    while (std::getline(stringStream, item, ',')) 
    {
        values.push_back(item);
    }

    return values;
}

Data extractData()
{
    std::cout << "Extract CSV data started \n";

    std::string filename = "extract_transform_load/mq2_dataset.csv";
    int featureCount = 17;
    int count = 0;

    Data data;
    std::ifstream file(filename);
    std::string line;

    if (!openWithRetry(file, filename))
    {
        const int err = errno;
        std::cout << std::filesystem::current_path() << "\n";
        std::cout << std::filesystem::exists("mq2_dataset.csv") << "\n";
        throw std::runtime_error("Could not open file: " + filename + " (errno=" + std::to_string(err) +
            ": " + std::strerror(err) + ")"
        );
    }

    std::getline(file, line); // skip header row

    while (std::getline(file, line)) 
    {
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }

        if (line.empty()) 
            continue;

        std::vector<std::string> splitText = split(line);

        if (splitText.size() != featureCount) 
            continue;

        std::vector<double> row;

        for (int i = 1; i < featureCount - 1; ++i) 
        {
            row.push_back(std::stod(splitText[i]));
        }
    
        data.timeStamp.push_back(splitText[0]);
        data.readings.push_back(row);

        int category;
        std::string label = splitText[featureCount - 1];

        if(label == "NoGas")
        {
            category = 0;
        }
        else if(label == "Perfume" || label == "Smoke" || label == "Mixture")
        {
            category = 1;
        }
        else
        {
            std::cout << "Skipping row with unknown class '" << label << "'\n";
            continue;
        }

        data.category.push_back(category);

        count++;
    }

    std::cout << "Extract CSV data ended. Total count:" << count << "\n";

    return data;
}