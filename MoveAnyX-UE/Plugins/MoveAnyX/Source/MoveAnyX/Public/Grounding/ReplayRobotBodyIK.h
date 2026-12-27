#pragma once
#include "CoreMinimal.h"
#include "ReplayRobotJointProfile.h"

// Grounding uses a small root-height adjustment; opt-in foot locking also
// permits bounded root translation/rotation, coordinated with native leg and
// arm chains. Hand goals belong to the unmodified current replay frame, not to
// a fixed world anchor. Every articulated link retains its local offset/scale.
// Original-arm mode excludes both arm variables and their world-target costs.
struct FReplayRobotBodyIK
{
    struct FChain
    {
        TArray<FReplayRobotJointProfile::FJoint> Joints;
        int32 Variable = 0;
    };
    TWeakObjectPtr<USkeletalMesh> CachedMesh;
    FChain Chains[4]; // left/right legs, left/right arms
    FString ProfileError;
    double Previous[32] = {};
    bool bHasPrevious = false;
    bool bStepTrajectory = false;
    // Explicit non-planar reach adaptation may request a small extra crouch.
    // Existing grounding/HOI callers retain the historical -4.5 cm default.
    double SimpleRootHeightFloorCm = -4.5;
    // Optional planned-swing orientation freedom. Defaults preserve every
    // existing caller; support feet always use the full six-dimensional goal.
    double StepFootOrientationWeights[2] = {1.,1.};
    double StepFootPositionWeights[2] = {1.,1.};
    double StepFootVerticalWeights[2] = {1.,1.};
    // Sole point in ankle rotation space, in world centimetres.
    int32 StepSupportFoot = INDEX_NONE;
    FVector StepSupportPoint = FVector::ZeroVector;
    double StepRootPlanarLimitCm = 4.;
    // Carry already solves a temporally bounded pelvis translation outside
    // this joint solve. A second root translation would bypass that budget.
    bool bStepRootTranslationProvided = false;
    // Opt-in for profiled interactions: a safely airborne leg follows the body
    // without being pinned to its pre-grounding ankle world position.
    bool bPreserveFreeSwingLegs = false;
    // Keep root correction coordinates continuous between grounding and plant
    // passes. Otherwise a normal pass resets planted XY/rotation to zero.
    bool bContinueRootCorrection = false;
    int32 RequiredSupportFoot = INDEX_NONE;
    // Generic retargeted arms may not lie on native joint axes. Constrain the
    // root to their real, temporally reachable wrist shell without rewriting
    // those arms in the native leg solver.
    struct FHandReachBand
    {
        bool bEnabled=false;
        FVector GoalWorld=FVector::ZeroVector;
        double MinimumCm=0.,MaximumCm=0.,TransportAlpha=0.;
    } HandReachBands[2];
    double PreviousStepAngles[32] = {};
    TOptional<TPair<int32,FVector2D>> KneeBounds[2];
    FVector2D JointRange(int32 Chain, const FReplayRobotJointProfile::FJoint& Joint) const;
    bool Initialize(UPoseableMeshComponent* Mesh);
    TSharedRef<FJsonObject> Solve(UPoseableMeshComponent* Mesh,
        const float Offsets[2], const float MinimumOffsets[2], double DeltaSeconds, const FVector* PlanarOffsets = nullptr, const FQuat* FootRotations = nullptr,
        const TArray<FVector>* SoleCorners = nullptr, const FVector* Floors = nullptr, const FVector* Normals = nullptr, const bool* LockedFeet = nullptr, bool bAuthoredArmSeed = false, const double* ReleaseWeights = nullptr, bool bPreserveAuthoredArms = false);
};
