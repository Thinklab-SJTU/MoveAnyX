#pragma once

#include "CoreMinimal.h"

// Local execution policy for locomotion=1. Navigation supplies a heading; the
// collision surface, rather than navmesh vertices or authored markers, supplies
// foot contacts. A future route/animation strategy can consume this result.
namespace EgoStairs
{
enum class ETerrain : uint8 { Flat, Up, Down, Blocked };

struct FSettings
{
    float SampleSpacing = 3.0f;
    float ScanDistance = 96.0f;
    float HeightTolerance = 1.5f;
    float MinStepHeight = 3.0f;
    float MaxStepHeight = 35.0f;
    float FootHalfLength = 8.0f;
    float FootHalfWidth = 4.0f;
    float EdgeMargin = 2.0f;
    float MinNormalZ = 0.90f;
    float MaxPelvisDown = 45.0f;
    float MaxPelvisUp = 15.0f;
    bool bAllowNarrowCross = false;
    float MaxCrossStride = 55.0f;
};

struct FSurface
{
    bool bValid = false;
    FVector Point = FVector::ZeroVector;
    FVector Normal = FVector::UpVector;
    TWeakObjectPtr<UPrimitiveComponent> Component;
};

struct FPlan
{
    bool bValid = false;
    ETerrain Terrain = ETerrain::Blocked;
    FSurface Surface;
    float StepDistance = 0.0f;
    float StepHeight = 0.0f;
    bool bCrossing = false;
    float CrossNear = 0.f;
    float CrossFar = 0.f;
    float CrossHeight = 0.f;
};

inline float SmoothStep(float T)
{
    T = FMath::Clamp(T, 0.0f, 1.0f);
    return T * T * (3.0f - 2.0f * T);
}

inline bool FootprintFits(const FSurface& Center, const FVector& Forward,
    const FSettings& Settings, TFunctionRef<FSurface(const FVector&)> Trace)
{
    if (!Center.bValid || Center.Normal.Z < Settings.MinNormalZ) return false;
    const FVector Side(-Forward.Y, Forward.X, 0.0);
    // Corners as well as the center must be on one tread. This rejects lips,
    // holes, railings and footprints that straddle two different steps.
    for (int32 X : {-1, 1})
    {
        for (int32 Y : {-1, 1})
        {
            const FVector Probe = Center.Point
                + Forward * X * (Settings.FootHalfLength + Settings.EdgeMargin)
                + Side * Y * (Settings.FootHalfWidth + Settings.EdgeMargin);
            const FSurface Hit = Trace(Probe);
            if (!Hit.bValid || Hit.Normal.Z < Settings.MinNormalZ ||
                FMath::Abs(Hit.Point.Z - Center.Point.Z) > Settings.HeightTolerance)
                return false;
        }
    }
    return true;
}

class FFootPlacementPolicy
{
public:
    static FPlan FindLanding(const FVector& Support, const FVector& LaneOrigin,
        const FVector& Heading, float PreferredStride, const FSettings& Settings,
        TFunctionRef<FSurface(const FVector&)> Trace, bool bContinueAscent = false)
    {
        FPlan Result;
        const FVector Forward = Heading.GetSafeNormal2D();
        if (Forward.IsNearlyZero()) return Result;
        // Start opposite the support ankle, retaining the swinging foot's lane.
        const FVector Start = LaneOrigin + Forward * FVector::DotProduct(Support - LaneOrigin, Forward);
        FSurface Previous = Trace(Start);
        if (!Previous.bValid || FMath::Abs(Previous.Point.Z - Support.Z) > Settings.HeightTolerance)
            return Result;

        bool bFoundStep = false;
        float TreadStart = 0.0f;
        float TreadEnd = Settings.ScanDistance;
        float TreadZ = Support.Z;
        for (float Distance = Settings.SampleSpacing; Distance <= Settings.ScanDistance; Distance += Settings.SampleSpacing)
        {
            const FSurface Hit = Trace(Start + Forward * Distance);
            if (!Hit.bValid || Hit.Normal.Z < Settings.MinNormalZ)
            {
                if (!bFoundStep && Distance <= PreferredStride + Settings.FootHalfLength + Settings.EdgeMargin)
                    return Result; // Never leap an unsampled gap.
                TreadEnd = Distance - Settings.SampleSpacing;
                break;
            }
            const float Change = Hit.Point.Z - Previous.Point.Z;
            if (!bFoundStep && FMath::Abs(Change) >= Settings.MinStepHeight)
            {
                if (FMath::Abs(Hit.Point.Z - Support.Z) > Settings.MaxStepHeight) return Result;
                bFoundStep = true;
                TreadStart = Distance;
                TreadZ = Hit.Point.Z;
            }
            else if (bFoundStep && FMath::Abs(Hit.Point.Z - TreadZ) > Settings.HeightTolerance)
            {
                TreadEnd = Distance - Settings.SampleSpacing;
                break;
            }
            Previous = Hit;
        }

        const float Inset = Settings.FootHalfLength + Settings.EdgeMargin;
        float Distance = FMath::Clamp(PreferredStride, Inset, Settings.ScanDistance - Inset);
        if (bFoundStep)
        {
            // A staircase beyond this stride is approached on the current
            // surface first. Detecting it does not permit a 90 cm first step.
            if (TreadStart > PreferredStride + Inset && !(bContinueAscent && TreadZ > Support.Z))
            {
                bFoundStep = false;
                Distance = FMath::Min(Distance, TreadStart - Inset - Settings.SampleSpacing);
            }
        }
        if (bFoundStep)
        {
            // Only the first adjacent tread is eligible, even when a later one
            // is wider. Never silently skip a stair to find a nicer footprint.
            if (TreadEnd - TreadStart < 2.0f * Inset)
            {
                if (!Settings.bAllowNarrowCross || TreadZ <= Support.Z ||
                    TreadZ-Support.Z > Settings.MaxStepHeight) return Result;
                const float Far = TreadEnd + Settings.SampleSpacing;
                const FSurface Beyond = Trace(Start + Forward * Far);
                if (!Beyond.bValid || FMath::Abs(Beyond.Point.Z-Support.Z) > Settings.HeightTolerance) return Result;
                Distance = Far + Inset + Settings.SampleSpacing;
                if (Distance > Settings.MaxCrossStride)
                {
                    // Approach on the near ground first; never lengthen a step
                    // beyond reach merely because the obstacle is narrow.
                    Distance = TreadStart-Inset-Settings.SampleSpacing;
                    if (Distance < Inset || Distance > Settings.MaxCrossStride) return Result;
                }
                const FSurface Landing = Trace(Start + Forward * Distance);
                if (!Landing.bValid || FMath::Abs(Landing.Point.Z-Support.Z) > Settings.HeightTolerance ||
                    !FootprintFits(Landing, Forward, Settings, Trace)) return Result;
                Result.bValid = true; Result.Surface = Landing;
                Result.StepDistance = Distance; Result.Terrain = ETerrain::Flat;
                return Result;
            }
            // A landing at the end of the stairs can extend beyond the scan.
            // Its scan midpoint is not a meaningful footstep and may be almost
            // twice the gait stride. Preserve the stride on that open landing.
            Distance = TreadEnd >= Settings.ScanDistance - Settings.SampleSpacing
                ? FMath::Clamp(PreferredStride, TreadStart + Inset, TreadEnd - Inset)
                : (TreadStart + TreadEnd) * 0.5f;
        }
        const FSurface Candidate = Trace(Start + Forward * Distance);
        if (!FootprintFits(Candidate, Forward, Settings, Trace)) return Result;
        Result.bValid = true;
        Result.Surface = Candidate;
        Result.StepDistance = Distance;
        Result.StepHeight = Candidate.Point.Z - Support.Z;
        Result.Terrain = !bFoundStep ? ETerrain::Flat : (Result.StepHeight > 0 ? ETerrain::Up : ETerrain::Down);
        return Result;
    }
};

// Inspect the whole swing, including the trailing foot whose opposite support
// is already beyond the obstacle. Contact endpoints must remain on solid ground.
inline bool PrepareCrossSwing(FPlan& Plan, const FVector& Start, const FVector& Forward,
    const FSettings& Settings, TFunctionRef<FSurface(const FVector&)> Trace)
{
    if (!Plan.bValid || !Settings.bAllowNarrowCross) return Plan.bValid;
    const float Length = FVector::DotProduct(Plan.Surface.Point-Start, Forward);
    if (FMath::Abs(Length) > 2.f*Settings.MaxCrossStride) return false;
    const FSurface Origin = Trace(Start);
    if (!Origin.bValid) return false;
    if (Length <= 0.f)
    {
        // The incoming pose can already have its swing ankle ahead of the
        // next near-side contact. Allow a small flat settling step; it must
        // not deadlock entry or cross an obstacle backwards without clearance.
        for (float D = 0.f; D >= Length; D -= Settings.SampleSpacing)
        {
            const FSurface Hit = Trace(Start+Forward*D);
            if (!Hit.bValid || FMath::Abs(Hit.Point.Z-Origin.Point.Z) > Settings.HeightTolerance) return false;
        }
        return FMath::Abs(Plan.Surface.Point.Z-Origin.Point.Z) <= Settings.HeightTolerance &&
            FootprintFits(Plan.Surface,Forward,Settings,Trace);
    }
    float Near = -1.f, Far = -1.f, Height = 0.f;
    for (float D = Settings.SampleSpacing; D < Length; D += Settings.SampleSpacing)
    {
        const FSurface Hit = Trace(Start + Forward*D);
        if (!Hit.bValid || Hit.Normal.Z < Settings.MinNormalZ) return false;
        const float Rise = Hit.Point.Z-Origin.Point.Z;
        if (Rise < -Settings.HeightTolerance || Rise > Settings.MaxStepHeight) return false;
        if (Rise >= Settings.MinStepHeight)
        {
            if (Far >= 0.f) return false;
            if (Near < 0.f) Near = D-Settings.SampleSpacing;
            Height = FMath::Max(Height,Rise);
        }
        else if (Near >= 0.f && Far < 0.f) Far = D;
    }
    if (Near < 0.f) return true;
    const float Inset = Settings.FootHalfLength+Settings.EdgeMargin;
    if (Far < 0.f || Far-Near > 2.f*Inset+2.f*Settings.SampleSpacing || Near < Inset ||
        Length-Far < Inset || FMath::Abs(Plan.Surface.Point.Z-Origin.Point.Z) > Settings.HeightTolerance) return false;
    Plan.bCrossing = true; Plan.CrossNear = Near; Plan.CrossFar = Far;
    Plan.CrossHeight = Height + 2.f*Settings.EdgeMargin;
    return true;
}

inline float CrossSwingLift(const FPlan& Plan, float Distance, float Length, const FSettings& Settings)
{
    if (!Plan.bCrossing) return 0.f;
    const float Inset = Settings.FootHalfLength+Settings.EdgeMargin;
    const float Rise = FMath::Clamp(Distance/FMath::Max(Plan.CrossNear-Inset,1.f),0.f,1.f);
    const float Fall = FMath::Clamp((Length-Distance)/FMath::Max(Length-Plan.CrossFar-Inset,1.f),0.f,1.f);
    return Plan.CrossHeight * SmoothStep(FMath::Min(Rise,Fall));
}

// Upward entry uses the body at the expected contact time, not just a
// distance from an ankle that may already be well ahead in the source pose.
inline FPlan ConstrainUpLanding(const FPlan& Proposed, const FVector& Support,
    const FVector& Hip, const FVector& Forward, float LegLength, float GroundOffset,
    float PredictedTravel, float PreferredStride, const FSettings& Settings,
    TFunctionRef<FSurface(const FVector&)> Trace, bool bAllowApproachStep = true)
{
    if (!Proposed.bValid || Proposed.Terrain != ETerrain::Up) return Proposed;
    const FVector ContactHip = Hip + Forward * PredictedTravel;
    auto FitsReach = [&](const FSurface& Surface)
    {
        const FVector Ankle = Surface.Point + FVector(0, 0, GroundOffset);
        // Reserve knee bend and avoid using the full emergency pelvis range
        // just to make an overly ambitious initial target reachable.
        const FVector LoweredHip = ContactHip - FVector(0, 0, 12.0f);
        return FVector::DotProduct(Ankle - ContactHip, Forward) <= LegLength * 0.5f &&
            FVector::DistSquared(LoweredHip, Ankle) <= FMath::Square(LegLength) &&
            FootprintFits(Surface, Forward, Settings, Trace);
    };
    if (FitsReach(Proposed.Surface)) return Proposed;
    // Keep the immediately adjacent tread, but prefer its nearer safe area.
    for (float Back = Settings.SampleSpacing; Back <= Proposed.StepDistance; Back += Settings.SampleSpacing)
    {
        const FSurface Candidate = Trace(Proposed.Surface.Point - Forward * Back);
        if (Candidate.bValid && FMath::Abs(Candidate.Point.Z - Proposed.Surface.Point.Z) <= Settings.HeightTolerance && FitsReach(Candidate))
        {
            FPlan Result = Proposed;
            Result.Surface = Candidate;
            Result.StepDistance = FMath::Max(Settings.SampleSpacing, Proposed.StepDistance - Back);
            return Result;
        }
    }
    if (!bAllowApproachStep) return FPlan();
    // A short remaining swing at mode entry cannot reach the first tread yet.
    // Place the foot on the current surface near the body and approach first.
    const FVector Approach = ContactHip + Forward * FMath::Min(PreferredStride, LegLength * 0.4f);
    for (float Back = 0; Back <= Settings.ScanDistance; Back += Settings.SampleSpacing)
    {
        const FSurface Candidate = Trace(Approach - Forward * Back);
        const float BodyLead = FVector::DotProduct(Candidate.Point - Hip, Forward);
        if (!Candidate.bValid || BodyLead < 0 ||
            FMath::Abs(Candidate.Point.Z - Support.Z) > Settings.HeightTolerance || !FitsReach(Candidate)) continue;
        FPlan Result;
        Result.bValid = true;
        Result.Terrain = ETerrain::Flat;
        Result.Surface = Candidate;
        // During this entry approach the capsule catches a source pose that
        // already leads it; pace from body advance, not that displaced ankle.
        Result.StepDistance = FMath::Clamp(BodyLead, 12.0f, PreferredStride);
        return Result;
    }
    return FPlan();
}

// Wait for the body to catch the leading support before asking the trailing
// foot to descend another tread. This bounds feet/body separation when blocked.
inline bool CanTransferDown(const FVector& Hip, const FVector& LeadingSupport, const FVector& Forward, float MaxLead)
{
    return FVector::DotProduct(LeadingSupport - Hip, Forward) <= MaxLead;
}

// Hip translation interval that keeps a leg below its maximum reach. The
// intersection for both legs coordinates pelvis motion with locked ankles.
inline bool ReachInterval(const FVector& Hip, const FVector& Ankle, float Length, float& Lower, float& Upper)
{
    const double HorizontalSquared = FVector::DistSquaredXY(Hip, Ankle);
    if (HorizontalSquared >= FMath::Square(Length)) return false;
    const float VerticalReach = FMath::Sqrt(FMath::Square(Length) - HorizontalSquared);
    Lower = FMath::Max(Lower, static_cast<float>(Ankle.Z - Hip.Z) - VerticalReach);
    Upper = FMath::Min(Upper, static_cast<float>(Ankle.Z - Hip.Z) + VerticalReach);
    return Lower <= Upper;
}

// A forward weight shift must remain feasible for BOTH legs, including the
// trailing world-locked support. Reject advances that cannot share a pelvis Z.
inline float ConstrainPelvisAdvance(const FVector Hips[2], const FVector Goals[2],
    const float Lengths[2], const FVector& Forward, float Proposed, const FSettings& Settings,
    float MaxAdvance = 12.f)
{
    for (int32 I=16; I>=0; --I)
    {
        const float Advance = FMath::Clamp(Proposed, 0.f, MaxAdvance) * I / 16.f;
        float Lower = -Settings.MaxPelvisDown, Upper = Settings.MaxPelvisUp;
        if (ReachInterval(Hips[0]+Forward*Advance, Goals[0], Lengths[0], Lower, Upper) &&
            ReachInterval(Hips[1]+Forward*Advance, Goals[1], Lengths[1], Lower, Upper)) return Advance;
    }
    return 0.f;
}

// Solve forward transfer and vertical reach together. A low riser must not
// inherit a fixed crouch depth from a taller stair. Zero vertical correction is
// preferred, but actual ankle constraints remain hard limits for BOTH legs.
inline float FindDescentPelvisAdvance(const FVector Hips[2], const FVector Goals[2],
    const float Lengths[2], const FVector& Forward, float StepHeight,
    float DesiredAdvance, const FSettings& Settings)
{
    const float MaxAdvance = FMath::Min(Lengths[0], Lengths[1]) * 0.30f;
    const float VerticalWeight = 1.f + 18.f / FMath::Max(StepHeight, Settings.MinStepHeight);
    float BestScore = TNumericLimits<float>::Max();
    float BestAdvance = 0.f;
    for (int32 I = 0; I <= 48; ++I)
    {
        const float Advance = MaxAdvance * I / 48.f;
        float Lower = -Settings.MaxPelvisDown, Upper = Settings.MaxPelvisUp;
        if (!ReachInterval(Hips[0] + Forward * Advance, Goals[0], Lengths[0], Lower, Upper) ||
            !ReachInterval(Hips[1] + Forward * Advance, Goals[1], Lengths[1], Lower, Upper)) continue;
        const float Z = FMath::Clamp(0.f, Lower, Upper);
        float Score = VerticalWeight * FMath::Square(Z) + FMath::Square(Advance - DesiredAdvance);
        for (int32 Foot = 0; Foot < 2; ++Foot)
        {
            const float Reach = FVector::Distance(Hips[Foot] + Forward * Advance + FVector(0, 0, Z), Goals[Foot]);
            // Prefer a less folded supporting knee, without relaxing its anchor.
            Score += 2.f * FMath::Square(FMath::Max(0.f, Lengths[Foot] * 0.72f - Reach));
        }
        if (Score < BestScore) { BestScore = Score; BestAdvance = Advance; }
    }
    return BestAdvance;
}
}
