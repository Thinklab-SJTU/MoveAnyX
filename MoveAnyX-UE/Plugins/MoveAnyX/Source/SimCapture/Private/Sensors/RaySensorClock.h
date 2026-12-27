#pragma once

#include "CoreMinimal.h"

namespace SimCapture::RaySensorClock
{
    // A read requests the sector for this simulation instant. Skipped reads
    // skip sectors, and paused reads share a sample even across engine frames.
    inline double SectorStart(double ElapsedSeconds, double RotationsPerSecond, double FovDegrees)
    {
        return FMath::Frac(ElapsedSeconds * RotationsPerSecond) * FovDegrees;
    }

    inline int32 SampleSeed(int32 Seed, double ElapsedSeconds)
    {
        const uint64 Microseconds = static_cast<uint64>(FMath::RoundToInt64(ElapsedSeconds * 1.e6));
        return static_cast<int32>(HashCombineFast(GetTypeHash(Seed), GetTypeHash(Microseconds)));
    }
}
