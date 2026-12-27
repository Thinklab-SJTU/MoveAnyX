#pragma once
#include "CoreMinimal.h"

// Shared handoff math. Action adapters supply contact state and world-space
// targets; this policy has no animation names, locomotion IDs or stair geometry.
namespace EgoMotion
{
class FTransitionPolicy
{
public:
    static FVector BlendGoal(const FVector& Source, const FVector& Target, float SourceWeight)
    {
        return FMath::Lerp(Target, Source, FMath::Clamp(SourceWeight, 0.f, 1.f));
    }
    static float PhaseScore(const FVector CurrentFeet[2], const FVector CandidateFeet[2],
        int32 Support, float Time, float Length, const float Lift[2], const float Land[2],
        const FVector& IncomingSwingVelocity = FVector::ZeroVector)
    {
        if (Length <= UE_SMALL_NUMBER || Support < 0 || Support > 1) return BIG_NUMBER;
        auto Ahead = [Length](float From, float To) { return FMath::Fmod(To - From + Length, Length); };
        const int32 Swing = 1 - Support;
        // A compatible phase keeps the current support in stance and lets the
        // other leg continue its swing, with enough time left for correction.
        if (Ahead(Lift[Support], Time) < Ahead(Lift[Support], Land[Support]) ||
            Ahead(Lift[Swing], Time) >= Ahead(Lift[Swing], Land[Swing]) ||
            Ahead(Time, Land[Swing]) < Length * .10f) return BIG_NUMBER;
        float Score = 0.f;
        for (int32 I = 0; I < 2; ++I)
        {
            const FVector Delta = CandidateFeet[I] - CurrentFeet[I];
            Score += (I == Support ? 2.f : 1.f) *
                static_cast<float>(Delta.SizeSquared2D() + .25f*Delta.Z*Delta.Z) / 900.f;
        }
        // Held feet start at rest. A nearby pose midway through a fast swing
        // can require a large catch-up impulse despite its small position error.
        // Account for that incoming velocity before preferring a shorter wait.
        return Score + IncomingSwingVelocity.SizeSquared() / FMath::Square(200.f)
            + 2.f * FMath::Square(Ahead(Time, Lift[Support]) / Length);
    }
};
} // namespace EgoMotion
