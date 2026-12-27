#pragma once
#include "CoreMinimal.h"
class FJsonObject;

// G1 contact policy restored from 5de8fbb; independent of the SMPL policy.
// The caller supplies an already grounded ankle pose, but contact classification
// always uses the uncorrected animation's ground gaps. Reachability belongs to
// the caller: an unreachable anchor must not silently become a sliding anchor.
struct FReplayRobotPlantLock
{
    FTransform UpdatePose(const FTransform& GroundedAnkleWorld,
        float RawGap, float OtherGap, float DeltaSeconds,
        bool bOtherSupporting = false, const FVector* RawAnkleInActor = nullptr,
        float RawAnkleSoleHeight = 0.f, float RawToeDownDegrees = 0.f,
        bool bReadyForFullPlant = true, bool bAllowNewContact = true,
        double PlantHeightCorrectionCm = 0., int32 SupportOverride = -1);
    bool IsSupporting() const { return bLocked; }
    bool IsActive() const { return bLocked || bReleasing; }
    bool HasDisplayedPose() const { return bSolveReported; }
    const FTransform& DisplayedPose() const { return ActualWorld; }
    double GetReleaseWeight() const { return bReleasing && bPlannedHandoff ? ReleaseWeight : 0.; }
    void Reset();
    void AdoptSupport(const FTransform& Pose, float RawGap);
    // Recover smoothly if a partial contact leaves before a full plant.
    void ReleaseUnsettledContact(const FTransform& LastContactPose, const FTransform& CurrentGroundedPose);
    void ReportSolve(const FTransform& ActualWorld);
    void SetTransportTarget(const FTransform& Pose) { TargetWorld=Pose; }
    TSharedRef<FJsonObject> Status() const;
    bool bCapturedThisUpdate = false;

private:
    void BeginRelease(const FTransform& CurrentPose, const TCHAR* Why);
    bool bLocked = false, bReleasing = false;
    bool bNewContactAllowed = true;
    bool bPlannedHandoff = false, bHasGroundedHistory = false;
    FVector GroundedVelocity = FVector::ZeroVector, ReleaseOffset = FVector::ZeroVector, ReleaseVelocityOffset = FVector::ZeroVector;
    FTransform PreviousGrounded = FTransform::Identity;
    FQuat ReleaseRotationOffset = FQuat::Identity;
    bool bHasPreviousGap = false, bHasPreviousLocal = false;
    bool bHasPreviousFootMetrics = false, bHasSupportFootMetrics = false;
    bool bHeelSignalValid = false, bHeelLiftSignal = false;
    bool bSolveReported = false, bLockSatisfied = false;
    double PreviousGap = 0., GapVelocity = 0., CapturedGap = 0., SupportMinGap = 0.;
    double ContactCandidateSeconds = 0., SupportSeconds = 0., ReleaseSeconds = 0.;
    double ReleaseDurationSeconds = .22, CorrectionCm = 0., RotationCorrectionDegrees = 0.;
    double PositionErrorCm = 0., OrientationErrorDegrees = 0., ReleaseWeight = 0.;
    double AnkleSoleHeight = 0., ToeDownDegrees = 0., PreviousToeDownDegrees = 0.;
    double ToeDownVelocity = 0., SupportMinAnkleSoleHeight = 0., SupportMinToeDownDegrees = 0.;
    double HeelHeightRise = 0., HeelAngleRise = 0., HeelLiftCandidateSeconds = 0.;
    int32 HeelLiftCandidateFrames = 0;
    FTransform AnchorWorld = FTransform::Identity;
    FTransform ReleaseFromWorld = FTransform::Identity;
    FTransform TargetWorld = FTransform::Identity;
    FTransform ActualWorld = FTransform::Identity;
    FVector PreviousLocal = FVector::ZeroVector;
    FVector RawLocalVelocity = FVector::ZeroVector;
    FString Reason = TEXT("waiting_for_support");
};
