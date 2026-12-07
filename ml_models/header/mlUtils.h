#pragma once
#include <vector>

/* About 89% of packets are NoSmoke. A model that always says "NoSmoke" would already be 89% correct, 
   so without weights the models lean towards never raising the alarm.
   During training, each packet's error is multiplied by its weight, so missing one Detected packet costs about 8× as much as a false alarm on one NoSmoke packet.
   Both classes now have the same total influence on training, so the model learns to recognise both equally.*/
inline std::vector<double> balancedWeights(const std::vector<int>& labels)
{
    double detectedPackets = 0.0;

    for(int label : labels)
        if(label == 1)
            detectedPackets += 1;

    double NoGasPackets = static_cast<double>(labels.size()) - detectedPackets;
    double weightPerNoGasPacket = NoGasPackets > 0 ? labels.size() / (2.0 * NoGasPackets) : 0.0;
    double weightPerDetectedPacket = detectedPackets > 0 ? labels.size() / (2.0 * detectedPackets) : 0.0;

    std::vector<double> result(labels.size());

    for(size_t i = 0; i < labels.size(); ++i)
        result[i] = labels[i] ? weightPerDetectedPacket: weightPerNoGasPacket;
    
    return result;
}