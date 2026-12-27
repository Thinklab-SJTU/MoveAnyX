#pragma once

#include "CoreMinimal.h"

// Geometry-only classification, shared by runtime probes and synthetic tests.
namespace EgoTerrain
{
enum class EKind : uint8 { Unknown, Flat, Ramp, Up, Down, Blocked };
struct FSample
{
    bool Valid = false;
    float Distance = 0;
    float Height = 0;
    float NormalZ = 1;
};
struct FProfile
{
    EKind Kind = EKind::Unknown;
    float EdgeDistance = MAX_flt;
    float StepHeight = 0;
    float TreadDepth = 0;
};

// Validate every riser and landing, not just the first edge used for animation
// look-ahead. A short box can contain both an ascent and a descent.
inline bool CanStepRoute(TConstArrayView<FSample> Samples, float MaxRise,
    float MinTread, bool& HasSteps, float& LargestRise, bool AllowNarrowCross = false)
{
    HasSteps = false;
    LargestRise = 0.f;
    if (Samples.Num() < 3 || MaxRise <= 0.f) return false;
    for (int32 I = 0; I < Samples.Num(); ++I)
    {
        if (!Samples[I].Valid) return false;
        if (I == 0) continue;
        const float Rise = FMath::Abs(Samples[I].Height - Samples[I-1].Height);
        if (Rise < 3.f) continue;
        if (Rise > MaxRise + .1f || Samples[I].NormalZ < .98f || Samples[I-1].NormalZ < .98f) return false;
        int32 Last = I;
        while (Last + 1 < Samples.Num() && Samples[Last+1].Valid && Samples[Last+1].NormalZ >= .98f &&
            FMath::Abs(Samples[Last+1].Height - Samples[I].Height) <= 1.5f) ++Last;
        if (Samples[Last].Distance - Samples[I].Distance < MinTread)
        {
            // A narrow raised strip returning to the same floor is eligible
            // for a separate cross-step, never an excuse to skip stair treads.
            if (!AllowNarrowCross || Samples[I].Height <= Samples[I-1].Height ||
                Last+1 >= Samples.Num() || !Samples[Last+1].Valid ||
                FMath::Abs(Samples[Last+1].Height-Samples[I-1].Height) > 1.5f) return false;
        }
        HasSteps = true;
        LargestRise = FMath::Max(LargestRise, Rise);
    }
    return true;
}

inline FProfile Classify(TConstArrayView<FSample> Samples, float MinRise = 3.f,
    float MaxRise = 35.f, float MinTread = 22.f)
{
    FProfile Result;
    if (Samples.Num() < 3 || !Samples[0].Valid) return Result;
    bool Ramp = false;
    for (int32 I = 1; I < Samples.Num(); ++I)
    {
        const FSample& Previous = Samples[I - 1];
        const FSample& Current = Samples[I];
        if (!Previous.Valid || !Current.Valid)
        {
            Result.Kind = EKind::Blocked;
            Result.EdgeDistance = Current.Distance;
            return Result;
        }
        const float Rise = Current.Height - Previous.Height;
        if (FMath::Abs(Rise) < MinRise)
        {
            Ramp |= Current.NormalZ < 0.985f || FMath::Abs(Rise) > 0.6f;
            continue;
        }
        Result.EdgeDistance = 0.5f * (Previous.Distance + Current.Distance);
        Result.StepHeight = Rise;
        if (FMath::Abs(Rise) > MaxRise || Previous.NormalZ < 0.98f || Current.NormalZ < 0.98f)
        {
            Result.Kind = EKind::Blocked;
            return Result;
        }
        int32 Last = I;
        while (Last + 1 < Samples.Num() && Samples[Last + 1].Valid &&
            Samples[Last + 1].NormalZ >= 0.98f &&
            FMath::Abs(Samples[Last + 1].Height - Current.Height) <= 1.5f) ++Last;
        // Samples lie inside the tread. When both edges are bracketed, use
        // the same midpoint estimate for the end as for the first riser.
        // A truncated profile cannot assert support beyond its last sample.
        Result.TreadDepth = Samples[Last].Distance - Current.Distance;
        if (Last + 1 < Samples.Num() && Samples[Last + 1].Valid)
        {
            const float EndEdge = (Samples[Last].Distance + Samples[Last + 1].Distance) * .5f;
            Result.TreadDepth = EndEdge - Result.EdgeDistance;
        }
        if (Result.TreadDepth < MinTread)
        {
            Result.Kind = Last == Samples.Num() - 1 ? EKind::Unknown : EKind::Blocked;
            return Result;
        }
        Result.Kind = Rise > 0 ? EKind::Up : EKind::Down;
        return Result;
    }
    Result.Kind = Ramp ? EKind::Ramp : EKind::Flat;
    return Result;
}
}
