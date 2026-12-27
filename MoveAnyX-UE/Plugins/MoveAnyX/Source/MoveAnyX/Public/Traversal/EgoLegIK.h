#pragma once

#include "ReplayHumanBodyIK.h"

namespace EgoLegIK
{
inline double MinReach(double Thigh, double Shin)
{
    constexpr double MaxFlexionDegrees = 160.0;
    return FMath::Sqrt(FMath::Square(Thigh - Shin) + 2.0 * Thigh * Shin
        * (1.0 + FMath::Cos(FMath::DegreesToRadians(MaxFlexionDegrees))));
}

inline FVector BendDirection(const FVector& Hip, const FVector& Knee, const FVector& Ankle,
    const FVector& Aim, const FVector& BodyRight, double LegLength)
{
    const FVector AuthoredBend = ReplayHumanLegBend(Hip, Knee, Ankle, Aim);
    const FVector ForwardBend = (Aim ^ BodyRight).GetSafeNormal();
    const FVector Bend = AuthoredBend.GetSafeNormal();
    if (ForwardBend.IsNearlyZero()) return Bend;
    // A nearly straight leg has an unstable authored plane.
    const double Confidence = FMath::SmoothStep(0.0, LegLength * 0.025,
        FVector::DotProduct(AuthoredBend, ForwardBend));
    return FMath::Lerp(ForwardBend, Bend, Confidence).GetSafeNormal();
}
}
