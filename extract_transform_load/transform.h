#pragma once
#include <tuple>
#include "loadCSVData.h"

std::tuple<Data, Data> trainTestData(Data csvData);