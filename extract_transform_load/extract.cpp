#include "loadCSVData.h"
#include "transform.h"

int main()
{
  Data extracted = extractData();
  std::tuple<Data, Data> transform = trainTestData(extracted);
  return 0;
}