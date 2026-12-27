#pragma once
#include "CoreMinimal.h"
class FJsonObject;

// Final-pose contact policy, shared by human and native-joint robot solvers.
// The caller supplies an already grounded ankle pose, but contact classification
// always uses the uncorrected animation's ground gaps. Reachability belongs to
// the caller: an unreachable anchor must not silently become a sliding anchor.
struct FReplayFootPlantLock
{
    // Opt-in by the SMPL adapter only; robot behavior remains unchanged.
    bool bPreserveAuthoredSwing = false;
    FTransform UpdatePose(const FTransform& GroundedAnkleWorld,
        float RawGap, float OtherGap, float DeltaSeconds,
        bool bOtherSupporting = false, const FVector* RawAnkleInActor = nullptr,
        float RawAnkleSoleHeight = 0.f, float RawToeDownDegrees = 0.f,
        bool bReadyForFullPlant = true, bool bConfirmedSurfaceContact = false,
        bool bAuthoredAnkleRising = false, const FTransform* AuthoredSwingPose = nullptr);
    bool IsSupporting() const { return bLocked; }
    bool IsActive() const { return bLocked || bReleasing; }
    void Reset();
    // Recover smoothly if a partial contact leaves before a full plant.
    void ReleaseUnsettledContact(const FTransform& LastContactPose, const FTransform* CurrentPose = nullptr);
    void ReportSolve(const FTransform& ActualWorld);
    TSharedRef<FJsonObject> Status() const;
    bool bCapturedThisUpdate = false;

private:
    void BeginRelease(const FTransform& CurrentPose, const TCHAR* Why);
    bool bLocked = false, bReleasing = false, bExternalReleasePending = false;
    bool bHasPreviousGap = false, bHasPreviousLocal = false;
    bool bHasPreviousFootMetrics = false, bHasSupportFootMetrics = false;
    bool bHeelSignalValid = false, bHeelLiftSignal = false;
    bool bSolveReported = false, bLockSatisfied = false;
    double PreviousGap = 0., GapVelocity = 0., CapturedGap = 0., SupportMinGap = 0.;
    double ContactCandidateSeconds = 0., SupportSeconds = 0., ReleaseSeconds = 0., LiftCandidateSeconds = 0.;
    double ReleaseDurationSeconds = .22, RotationReleaseDurationSeconds = .22;
    double CorrectionCm = 0., RotationCorrectionDegrees = 0.;
    double PositionErrorCm = 0., OrientationErrorDegrees = 0., ReleaseWeight = 0., RotationReleaseWeight = 0.;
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
    bool bHasGroundedHistory = false, bHasActualHistory = false;
    double LastDeltaSeconds = 1./30.;
    FVector PreviousGroundedPosition = FVector::ZeroVector;
    FVector ActualVelocity = FVector::ZeroVector;
    FVector ReleaseOffset = FVector::ZeroVector, ReleaseOffsetVelocity = FVector::ZeroVector;
    FString Reason = TEXT("waiting_for_support");
};
