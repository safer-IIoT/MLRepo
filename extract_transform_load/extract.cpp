#include <iostream>
#include "loadCSVData.h"

std::tuple<Data, Data> extract()
{
    Data rows = loadData();
    
    Data t1, t2;
    int t1Count = 0, t2Count = 0;

    for (size_t i = 0; i < rows.timeStamp.size(); ++i) 
    {
        if (rows.timeStamp[i].starts_with("11/25/2026")) 
        {
            t1Count++;
            t1.timeStamp.push_back(rows.timeStamp[i]);
            t1.readings.push_back(rows.readings[i]);
            t1.category.push_back(rows.category[i]);
        }
        else
        {
            t2Count++;
            t2.timeStamp.push_back(rows.timeStamp[i]);
            t2.readings.push_back(rows.readings[i]);
            t2.category.push_back(rows.category[i]);
        }                       
    }

    std::cout << "Testing rows count:" << t1Count << ". Training rows count:" << t2Count << "\n";

    return {t1, t2};    
}

int main()
{
  extract();
  return 0;
}