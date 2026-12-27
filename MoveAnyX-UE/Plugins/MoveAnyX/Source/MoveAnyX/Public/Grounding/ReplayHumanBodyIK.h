#pragma once
#include "CoreMinimal.h"
class UPoseableMeshComponent;
class FJsonObject;

// Transport the authored bend plane with the hip-to-ankle axis. Projecting the
// knee directly onto a DIFFERENT target axis can invert it near a straight leg.
FVector ReplayHumanLegBend(const FVector& Hip, const FVector& Knee,
    const FVector& Ankle, const FVector& TargetAxis);

// Contact targets are in world space. Only the floating pelvis may translate;
// limb local offsets/scales and the current frame's wrist poses stay unchanged.
struct FReplayHumanBodyIK
{
    FVector PreviousRoot = FVector::ZeroVector;
    bool bHasPrevious = false;
    FVector PreviousKneeAxis[2] = {FVector::ZeroVector,FVector::ZeroVector};
    FVector PreviousKneeBend[2] = {FVector::ZeroVector,FVector::ZeroVector};
    TSharedRef<FJsonObject> Solve(UPoseableMeshComponent* Mesh,
        const FTransform FootTargets[2], const bool FootLocked[2], float DeltaSeconds,
        const double* ContactWeights = nullptr, bool bPreserveAuthoredArms = false);
};
