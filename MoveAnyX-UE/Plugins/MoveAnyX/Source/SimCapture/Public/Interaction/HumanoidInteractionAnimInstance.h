// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "Animation/AnimSingleNodeInstance.h"
#include "Animation/AnimSingleNodeInstanceProxy.h"
#include "Animation/PoseSnapshot.h"
#include "HumanoidInteractionAnimInstance.generated.h"

struct FCarrySkinContactResult
{
	bool bValid = false;
	FVector WristTargets[2] = {FVector::ZeroVector, FVector::ZeroVector};
	float PalmGapCm[2] = {0.0f, 0.0f};
	float MinimumGapCm[2] = {0.0f, 0.0f};
	float FingerPadMaxGapCm[2] = {0.0f, 0.0f};
	int32 VertexCounts[2] = {0, 0};
};

/** Final procedural arm rotation after anatomical joint limiting. */
struct FArmJointLimitTelemetry
{
	float ShoulderSwingDegrees = 0.0f;
	float ShoulderTwistDegrees = 0.0f;
	float ElbowSwingDegrees = 0.0f;
	float ElbowTwistDegrees = 0.0f;
	float WristSwingDegrees = 0.0f;
	float WristTwistDegrees = 0.0f;
	bool bLimitActive = false;
};

/** Single-node proxy that applies shared interaction arm IK inside the evaluated pose. */
struct FHumanoidInteractionAnimInstanceProxy : public FAnimSingleNodeInstanceProxy
{
	FHumanoidInteractionAnimInstanceProxy() = default;
	explicit FHumanoidInteractionAnimInstanceProxy(UAnimInstance* Instance)
		: FAnimSingleNodeInstanceProxy(Instance) {}

	virtual bool Evaluate(FPoseContext& Output) override;
	virtual void PreUpdate(UAnimInstance* InAnimInstance, float DeltaSeconds) override;
	/** Seed an external source before the first normal mesh evaluation. */
	void PrimeExternalPoseBlend(const FPoseSnapshot& Snapshot,
		float DurationSeconds, uint32 Serial);
	/** Never evaluate the imported bind-pose sample at the start of a loop. */
	void SetMinimumLoopTimeSeconds(float TimeSeconds)
	{
		MinimumLoopTimeSeconds = FMath::Max(TimeSeconds, 0.0f);
		// This setter is called whenever the source asset changes, even when the
		// new clip uses the same trim time. Do not compare the value: stale timing
		// from the previous asset would otherwise look like a loop wrap.
		PreviousLoopSampleTimeSeconds = -1.0f;
		LoopSeamBlendElapsedSeconds = MAX_flt;
		LoopSeamSourcePose.Reset();
	}
	FVector GetCarryBodyOffset() const { return AppliedCarryBodyOffset; }
	const FCarrySkinContactResult& GetCarrySkinContact() const { return CarrySkinContact; }
	FArmJointLimitTelemetry GetArmJointLimitTelemetry(bool bRightHand) const
	{
		return ArmJointTelemetry[bRightHand ? 1 : 0];
	}

private:
	TArray<FName> MotionRootBones;
	/** Absolute, non-accumulating support-foot constraint for stationary phases. */
	void ApplyGroundedFootLock(FPoseContext& Output);
	void ApplyGroundedBodyLowering(FPoseContext& Output) const;
	/** Flex spine1--3 forward so the active shoulder can lead a cross-body reach. */
	void ApplyDoorTorsoLean(FPoseContext& Output) const;
	void UpdatePushPosture(FPoseContext& Output);
	void UpdatePullPosture(FPoseContext& Output);
	void ApplyPushEntryClearance(FPoseContext& Output);
	void ApplyPushHeadClearance(FPoseContext& Output);
	void ApplyPickupForearmClearance(FPoseContext& Output);
	/** Apply the single final arm continuity pass after all procedural contact stages. */
	void ApplyFinalArmContinuity(FPoseContext& Output);
	bool SolveArm(FPoseContext& Output, const FName Shoulder, const FName Elbow,
		const FName Wrist, const FVector& EffectorComponent,
		const FVector& PalmDirectionComponent, const FVector& InFingerUpComponent,
		const FVector& FingerAxisInWrist, const FVector& PalmAxisInWrist,
		const FVector& PreferredElbowPoleComponent, float PreferredElbowPoleAlpha,
		bool bPinWrist, bool bRailGrip, bool bLimitNaturalReach,
		float ArmIKAlpha, float ArmPalmAlignmentAlpha,
		bool bPreserveBend = false) const;
	/** Compatibility overload used by the carry surface solver. */
	bool SolveArm(FPoseContext& Output, const FName Shoulder, const FName Elbow,
		const FName Wrist, const FVector& EffectorComponent,
		const FVector& PalmDirectionComponent, const FVector& InFingerUpComponent,
		const FVector& FingerAxisInWrist, const FVector& PalmAxisInWrist,
		bool bPinWrist, bool bRailGrip, bool bLimitNaturalReach,
		bool bPreserveBend = false) const
	{
		return SolveArm(Output, Shoulder, Elbow, Wrist, EffectorComponent,
			PalmDirectionComponent, InFingerUpComponent, FingerAxisInWrist,
			PalmAxisInWrist, FVector::ZeroVector, 0.0f, bPinWrist,
			bRailGrip, bLimitNaturalReach, IKAlpha, PalmAlignmentAlpha,
			bPreserveBend);
	}
	bool SolveLeg(FPoseContext& Output, const FName Hip, const FName Knee,
		const FName Ankle, const FVector& EffectorComponent,
		const FVector& KneePoleComponent, float Alpha) const;
	void CurlFingers(FPoseContext& Output, const TCHAR* Side,
		const FVector& PalmDirectionComponent, float CurlAlpha) const;
	/** Solve an anatomical three-joint finger to a task-space contact point. */
	bool SolveFinger(FPoseContext& Output, const TCHAR* Side, const TCHAR* Finger,
		const FVector& TargetComponent, float Alpha, FVector& LastSolvedPole) const;
	/** Correct an inward-pointing authored hand before fitting its digits. */
	bool AlignWristForGrip(FPoseContext& Output, const TCHAR* Side,
		const FVector& SurfaceNormalComponent, float Alpha) const;
	/** Curl a full visible digit around a target with a terminal-segment-aware CCD pass. */
	bool SolveCurlFingerCCD(FPoseContext& Output, const TCHAR* Side, const TCHAR* Finger,
		const FVector& TargetComponent, float Alpha) const;
	void ApplyPoseBlend(FPoseContext& Output);
	void ConstrainRealBoneLengths(FPoseContext& Output) const;
	void CacheEvaluatedPose(const FPoseContext& Output);
	void BuildCarrySkinCache(USkeletalMeshComponent* Mesh);
	void SolveBottomHandSurfaces(FPoseContext& Output);
	bool FitBottomContactBody(FPoseContext& Output, bool bOriginalForearmsClear);
	// Additional contact-only compensation: back/down in cm, collar rotation in degrees.
	FVector BottomContactBody = FVector::ZeroVector;
	FVector BottomContactBodyGoal = FVector::ZeroVector;
	uint64 BottomContactBodySerial = 0;
	struct FSkinInfluence
	{
		int32 Bone = INDEX_NONE;
		FVector ReferenceInBone = FVector::ZeroVector;
		float Weight = 0.0f;
	};
	struct FHandVertex
	{
		TArray<FSkinInfluence, TInlineAllocator<8>> Influences;
		int32 Digit = -1; // -1: palm, 0: thumb, 1..4: fingers
		int32 Segment = -1; // 0: proximal, 1: middle, 2: distal
	};
	TArray<FHandVertex> CarrySkinVertices[2];
	TArray<FHandVertex> CarryForearmVertices[2];
	TArray<int32> CarryFingerBones;
	TArray<FQuat> SavedCarryFingerRotations;
	float SavedBottomWristPitch[2] = {0.0f, 0.0f};
	float BottomWristNormalOffset[2] = {0.0f, 0.0f};
	TWeakObjectPtr<USkeletalMesh> CarrySkinMesh;
	bool bCarrySkinCacheReady = false;
	float CarrySkinUnitsPerCm = 1.0f;
	bool bBottomSurfaceEnabled = false;
	bool bPickupApproach = false;
	bool bBottomRelease = false;
	bool bPickupBodyAdaptation = false;
	FTransform PickupObstacleToComponent = FTransform::Identity;
	FVector PickupObstacleExtent = FVector::ZeroVector;
	bool bFreezeBottomGrip = false;
	bool bBottomGripFrozen = false;
	FVector CarrySurfacePoints[2] = {FVector::ZeroVector, FVector::ZeroVector};
	FCarrySkinContactResult CarrySkinContact;
	float PickupArmClearanceAngles[2] = {0.0f, 0.0f};
	uint64 PickupClearanceSerial = 0;
	float PickupGripRetraction[2] = {0.0f, 0.0f};
	uint64 PickupGripUpdateSerial[2] = {0, 0};
	mutable float SmoothedPickupLean = 0.0f;
	FVector LeftTargetComponent = FVector::ZeroVector;
	FVector RightTargetComponent = FVector::ZeroVector;
	FVector LeftPalmDirectionComponent = FVector::ForwardVector;
	FVector RightPalmDirectionComponent = FVector::ForwardVector;
	FVector FingerUpComponent = FVector::UpVector;
	FVector LeftFingerDirectionComponent = FVector::UpVector;
	FVector RightFingerDirectionComponent = FVector::UpVector;
	FVector LeftFingerAxisInWrist = FVector::ForwardVector;
	FVector RightFingerAxisInWrist = FVector::ForwardVector;
	FVector LeftPalmAxisInWrist = FVector::UpVector;
	FVector RightPalmAxisInWrist = FVector::UpVector;
	FVector LeftPreferredElbowPoleComponent = FVector::ZeroVector;
	FVector RightPreferredElbowPoleComponent = FVector::ZeroVector;
	float LeftPreferredElbowPoleAlpha = 0.0f;
	float RightPreferredElbowPoleAlpha = 0.0f;
	float IKAlpha = 0.0f;
	float LeftArmIKAlpha = 0.0f;
	float RightArmIKAlpha = 0.0f;
	float PalmAlignmentAlpha = 1.0f;
	float LeftPalmAlignmentAlpha = 1.0f;
	float RightPalmAlignmentAlpha = 1.0f;
	float MaxReachScale = 1.08f;
	float BodyLoweringCm = 0.0f;
	float DoorTorsoLeanDegrees = 0.0f;
	float DoorTorsoSideLeanDegrees = 0.0f;
	bool bAdaptiveCarryBody = false;
	float LeftGripCurlAlpha = 0.0f;
	float RightGripCurlAlpha = 0.0f;
	FVector LeftIndexTargetComponent = FVector::ZeroVector;
	FVector RightIndexTargetComponent = FVector::ZeroVector;
	FVector LeftThumbTargetComponent = FVector::ZeroVector;
	FVector RightThumbTargetComponent = FVector::ZeroVector;
	FVector LeftMiddleTargetComponent = FVector::ZeroVector;
	FVector RightMiddleTargetComponent = FVector::ZeroVector;
	FVector LeftRingTargetComponent = FVector::ZeroVector;
	FVector RightRingTargetComponent = FVector::ZeroVector;
	FVector LeftPinkyTargetComponent = FVector::ZeroVector;
	FVector RightPinkyTargetComponent = FVector::ZeroVector;
	float LeftIndexIKAlpha = 0.0f;
	float RightIndexIKAlpha = 0.0f;
	float LeftThumbIKAlpha = 0.0f;
	float RightThumbIKAlpha = 0.0f;
	bool bTargetsValid = false;
	bool bLeftIndexTargetValid = false;
	bool bRightIndexTargetValid = false;
	bool bLeftThumbTargetValid = false;
	bool bRightThumbTargetValid = false;
	bool bLeftHandGripTargets = false;
	bool bRightHandGripTargets = false;
	bool bLeftHandGripAlignWrist = true;
	bool bRightHandGripAlignWrist = true;
	FVector LeftGripSurfaceNormalComponent = FVector::ZeroVector;
	FVector RightGripSurfaceNormalComponent = FVector::ZeroVector;
	bool bLeftHandEnabled = true;
	bool bRightHandEnabled = true;
	bool bSideCarryGrip = false;
	bool bPinCarryObjectWrist = false;
	bool bLimitCarryArmReach = false;
	bool bConstrainRealBoneLengths = false;
	bool bTaskStableArmBasis = false;
	FVector KickFootTargetComponent = FVector::ZeroVector;
	FVector KickKneePoleComponent = FVector::ForwardVector;
	FVector KickSupportFootTargetComponent = FVector::ZeroVector;
	FVector KickSupportKneePoleComponent = FVector::ForwardVector;
	float KickFootIKAlpha = 0.0f;
	bool bKickFootTargetValid = false;
	bool bKickRightFoot = true;
	bool bAdaptivePullPosture = false;
	FTransform PullObstacleToComponent = FTransform::Identity;
	FVector PullObstacleExtent = FVector::ZeroVector;
	bool bAdaptivePushPosture = false;
	FTransform PushObstacleToComponent = FTransform::Identity;
	FVector PushObstacleExtent = FVector::ZeroVector;
	FVector PullBodySettings = FVector::ZeroVector; // lean degrees, lowering cm
	FVector PullBodyVelocity = FVector::ZeroVector;
	uint64 PullPostureSerial = 0;
	FVector PushBodySettings = FVector::ZeroVector; // lean degrees, lowering cm, back cm
	FVector PushBodyTranslation = FVector::ZeroVector;
	FVector PushBodyGoal = FVector::ZeroVector;
	FVector PushBodyVelocity = FVector::ZeroVector;
	uint64 PushPostureSerial = 0;
	mutable FVector PushElbowPoles[2] = {FVector::ZeroVector, FVector::ZeroVector};
	mutable uint64 PushElbowSerial[2] = {0, 0};
	float PushEntryClearanceAngles[2] = {0.f, 0.f};
	uint64 PushEntryClearanceSerial = 0;
	float PushHeadClearanceAngle = 0.f;
	uint64 PushHeadClearanceSerial = 0;
	float PoleDeltaSeconds = 1.0f / 30.0f;
	uint64 PoleUpdateSerial = 0;
	mutable uint64 LeftPoleAppliedSerial = 0;
	mutable uint64 RightPoleAppliedSerial = 0;
	mutable uint64 LeftTaskPoleAppliedSerial = 0;
	mutable uint64 RightTaskPoleAppliedSerial = 0;
	mutable FVector AppliedCarryBodyOffset = FVector::ZeroVector;
	mutable FVector SmoothedCarryCorrection = FVector::ZeroVector;
	mutable uint64 BodyUpdateSerial = 0;
	mutable FVector LeftFilteredCarryPole = FVector::ZeroVector;
	mutable FVector RightFilteredCarryPole = FVector::ZeroVector;
	mutable FVector LeftLastSolvedTaskPole = FVector::ZeroVector;
	mutable FVector RightLastSolvedTaskPole = FVector::ZeroVector;
	mutable FVector LeftLastTaskReachAxis = FVector::ZeroVector;
	mutable FVector RightLastTaskReachAxis = FVector::ZeroVector;
	mutable FVector LeftLastSolvedIndexPole = FVector::ZeroVector;
	mutable FVector RightLastSolvedIndexPole = FVector::ZeroVector;
	mutable FVector LeftLastSolvedThumbPole = FVector::ZeroVector;
	mutable FVector RightLastSolvedThumbPole = FVector::ZeroVector;
	mutable FVector LeftLastSolvedMiddlePole = FVector::ZeroVector;
	mutable FVector RightLastSolvedMiddlePole = FVector::ZeroVector;
	mutable FVector LeftLastSolvedRingPole = FVector::ZeroVector;
	mutable FVector RightLastSolvedRingPole = FVector::ZeroVector;
	mutable FVector LeftLastSolvedPinkyPole = FVector::ZeroVector;
	mutable FVector RightLastSolvedPinkyPole = FVector::ZeroVector;
	mutable FArmJointLimitTelemetry ArmJointTelemetry[2];
	/** The only inter-frame arm history: the rotations actually emitted last frame. */
	mutable FQuat LastOutputShoulderRotation[2] = {
		FQuat::Identity, FQuat::Identity};
	mutable FQuat LastOutputElbowRotation[2] = {
		FQuat::Identity, FQuat::Identity};
	mutable FQuat LastOutputWristRotation[2] = {
		FQuat::Identity, FQuat::Identity};
	/** Shared torso/collar history; each ancestor is written once per evaluation. */
	mutable TArray<FQuat> LastOutputAncestorRotations;
	mutable TArray<uint8> LastOutputAncestorHistoryValid;
	mutable bool bReleaseOutputHistoryValid[2] = {false, false};
	mutable uint64 ReleaseOutputHistorySerial[2] = {0, 0};
	/** During a released handle handoff, cap solved local-joint rotation per frame. */
	bool bInteractionReleaseBlend = false;
	float InteractionReleaseAlpha = 0.0f;
	bool bLockHorizontalTranslation = true;
	bool bGroundedFootLockEnabled = false;
	FVector GroundedFootAnchorsWorld[2] = {
		FVector::ZeroVector, FVector::ZeroVector};
	FVector GroundedPelvisTargetWorld = FVector::ZeroVector;
	float GroundedPelvisTargetAlpha = 0.0f;
	bool bMatchGroundedPelvisHeight = false;
	FTransform GroundedFootComponentWorld = FTransform::Identity;
	FVector GroundedKneeDirections[2] = {FVector::ZeroVector, FVector::ZeroVector};
	uint32 PoseBlendSerial = 0;
	uint32 ActivePoseBlendSerial = 0;
	float PoseBlendDurationSeconds = 0.0f;
	float PoseBlendElapsedSeconds = 0.0f;
	float MinimumLoopTimeSeconds = 0.0f;
	float PreviousLoopSampleTimeSeconds = -1.0f;
	float LoopSeamBlendElapsedSeconds = MAX_flt;
	TArray<FTransform> LoopSeamSourcePose;
	float ManualPoseBlendAlpha = 0.0f;
	bool bManualPoseBlend = false;
	bool bPreserveArmPoseDuringBlend = false;
	bool bUseAuthoredArmPoseDuringBlend = false;
	bool bPreserveRootBonesDuringBlend = false;
	bool bKeepAuthoredPlacementDuringBlend = false;
	float SourceBasisYawDegrees = 0.0f;
	TOptional<FVector> SourceBasisPivot;
	FVector SourceBasisUp = FVector::UpVector;
	TArray<FTransform> LastEvaluatedPose;
	TArray<FTransform> PickupBodySourcePose;
	TArray<FTransform> PoseBlendSource;
	FPoseSnapshot ExternalBlendSourceSnapshot;
	bool bExternalBlendSourcePending = false;
};

/** Native animation instance used only while an interaction owns the pose. */
UCLASS(Transient, NotBlueprintable)
class SIMCAPTURE_API UHumanoidInteractionAnimInstance : public UAnimSingleNodeInstance
{
	GENERATED_BODY()

public:
	void SetInteractionTargets(const FVector& LeftComponent, const FVector& RightComponent,
		const FVector& LeftPalmDirection, const FVector& RightPalmDirection,
		const FVector& FingerUp, const FVector& InLeftFingerAxisInWrist,
		const FVector& InRightFingerAxisInWrist, const FVector& InLeftPalmAxisInWrist,
		const FVector& InRightPalmAxisInWrist, float Alpha,
		float InPalmAlignmentAlpha, float InMaxReachScale, bool bValid,
		float InLeftGripCurlAlpha = 0.0f, float InRightGripCurlAlpha = 0.0f,
		bool bInSideCarryGrip = false, bool bInPinCarryObjectWrist = false,
		bool bInLimitCarryArmReach = false);
	/** Override per-arm task weights after assigning common interaction targets. */
	void SetInteractionArmAlphas(float InLeftAlpha, float InRightAlpha,
		float InLeftPalmAlignmentAlpha = 1.0f,
		float InRightPalmAlignmentAlpha = 1.0f);
	/** Apply a task-specific elbow half-plane without changing limb lengths. */
	void SetInteractionElbowPoles(const FVector& LeftPoleComponent,
		const FVector& RightPoleComponent, float InLeftAlpha, float InRightAlpha);
	/** Drive only the index finger distal joint toward a task-space target. */
	void SetIndexFingerTarget(bool bRightHand, const FVector& TargetComponent,
		float Alpha);
	/** Drive the thumb chain to the opposing side of a narrow grasp. */
	void SetThumbFingerTarget(bool bRightHand, const FVector& TargetComponent,
		float Alpha);
	/** Solve all five digits onto a graspable object's contact surface. */
	void SetHandGripTargets(bool bRightHand, const FVector& ThumbTarget,
		const FVector& IndexTarget, const FVector& MiddleTarget,
		const FVector& RingTarget, const FVector& PinkyTarget, float Alpha,
		const FVector& SurfaceNormalComponent = FVector::ZeroVector,
		bool bAlignWrist = true);
	void ClearIndexFingerTargets();
	/** Carry keeps each complete contact frame rigid in object space. */
	void SetCarryFingerDirections(const FVector& Left, const FVector& Right);
	void SetBottomCarrySurfaces(bool bEnable, bool bFreezeGrip,
		const FVector& LeftSurface, const FVector& RightSurface, bool bInPickupApproach = false,
		bool bInRelease = false);
	/** Preserve the accepted skin-fitted wrist anchors on the acquisition tick. */
	void FreezeEvaluatedBottomGrip(const FVector& LeftComponent, const FVector& RightComponent)
	{
		LeftTargetComponent = LeftComponent;
		RightTargetComponent = RightComponent;
		bFreezeBottomGrip = true;
		bPickupApproach = false;
	}
	void SetPickupBodyAdaptation(bool bEnable) { bPickupBodyAdaptation = bEnable; }
	void SetPickupObstacleBounds(const FTransform& ObjectToComponent, const FVector& Extent)
	{ PickupObstacleToComponent = ObjectToComponent; PickupObstacleExtent = Extent; }
	FCarrySkinContactResult GetCarrySkinContact() const;
	/** Read the final per-arm procedural joint angles produced on the animation thread. */
	FArmJointLimitTelemetry GetArmJointLimitTelemetry(bool bRightHand) const;
	void ClearInteractionTargets();
	/** Drive one anatomical leg while leaving the actor and support leg planted. */
	void SetKickFootTargets(bool bRightFoot, const FVector& EffectorComponent,
		const FVector& KneePoleComponent, const FVector& SupportEffectorComponent,
		const FVector& SupportKneePoleComponent, float Alpha);
	void ClearKickFootTarget();
	/** Select independently constrained hands; inactive arms retain source animation. */
	void SetInteractionHandMask(bool bEnableLeft, bool bEnableRight);
	void SetLockHorizontalTranslation(bool bLock);
	/** Lock ankle positions while keeping authored foot rotation free. */
	void SetGroundedFootLock(bool bEnable, const FVector& LeftAnchorWorld,
		const FVector& RightAnchorWorld, const FVector& PelvisTargetWorld,
		float PelvisTargetAlpha, bool bMatchPelvisHeight);
	bool IsGroundedFootLockEnabled() const { return bGroundedFootLockEnabled; }
	void SetPreserveRootBonesDuringBlend(bool bPreserve, bool bKeepAuthoredPlacement = false);
	/** Normalize the currently sampled source clip before it enters pose blending. */
	void SetSourceBasisYawDegrees(float YawDegrees, TOptional<FVector> Pivot = {},
		FVector Up = FVector::UpVector);
	/** Skip an invalid bind-pose key whenever a looping clip wraps. */
	void SetMinimumLoopTimeSeconds(float TimeSeconds);
	/** Cross-fade the next animation asset from the currently visible pose. */
	void RequestPoseBlend(float DurationSeconds);
	/** Cross-fade from a pose captured before this transient anim instance existed. */
	void RequestPoseBlendFromSnapshot(const FPoseSnapshot& Snapshot, float DurationSeconds);
	/** Blend body posture under caller-controlled alpha, optionally locking arm locals. */
	void RequestManualPoseBlend(float InitialAlpha, bool bPreserveArmPose);
	/**
	 * Keep a caller-provided entry pose as the manual blend source.  This is for
	 * height-adaptive tasks where the source animation's torso posture is not
	 * appropriate for the object, while the task-space IK still owns the arm.
	 */
	void RequestManualPoseBlendFromSnapshot(const FPoseSnapshot& Snapshot,
		float InitialAlpha, bool bPreserveArmPose);
	void SetManualPoseBlendAlpha(float Alpha);
	void SetBodyLoweringCm(float LoweringCm);
	/**
	 * Move the upper torso slightly forward with a distributed spine flexion.
	 * Positive values advance the SMPL-X shoulder girdle in component forward.
	 */
	void SetDoorTorsoLeanDegrees(float LeanDegrees);
	/** Side-bend the upper torso toward a laterally offset door handle. */
	void SetDoorTorsoSideLeanDegrees(float LeanDegrees);
	/** Preserve every anatomical local translation/scale from the reference skeleton. */
	void SetConstrainRealBoneLengths(bool bConstrain);
	/** Use task-space target blending and parallel-transported limb poles. */
	void SetTaskStableArmBasis(bool bStable);
	/** Smooth the active arm's IK-to-authored handoff after a door release. */
	void SetInteractionReleaseBlend(bool bReleasing, float Alpha);
	void SetAdaptiveCarryBody(bool bEnable) { bAdaptiveCarryBody = bEnable; }
	FVector GetCarryBodyOffset() const;
	void SetPullPosture(bool bEnable) { bAdaptivePullPosture = bEnable; }
	void SetPullObstacle(const FTransform& Transform, const FVector& Extent)
	{ PullObstacleToComponent = Transform; PullObstacleExtent = Extent; }
	void SetPushPosture(bool bEnable) { bAdaptivePushPosture = bEnable; }
	bool IsPushPostureEnabled() const { return bAdaptivePushPosture; }
	void SetPushObstacle(const FTransform& Transform, const FVector& Extent)
	{ PushObstacleToComponent = Transform; PushObstacleExtent = Extent; }

protected:
	virtual FAnimInstanceProxy* CreateAnimInstanceProxy() override;

private:
	friend struct FHumanoidInteractionAnimInstanceProxy;
	bool bBottomSurfaceEnabled = false;
	bool bPickupApproach = false;
	bool bBottomRelease = false;
	bool bPickupBodyAdaptation = false;
	FTransform PickupObstacleToComponent = FTransform::Identity;
	FVector PickupObstacleExtent = FVector::ZeroVector;
	bool bFreezeBottomGrip = false;
	FVector CarrySurfacePoints[2] = {FVector::ZeroVector, FVector::ZeroVector};
	FVector LeftTargetComponent = FVector::ZeroVector;
	FVector RightTargetComponent = FVector::ZeroVector;
	FVector LeftPalmDirectionComponent = FVector::ForwardVector;
	FVector RightPalmDirectionComponent = FVector::ForwardVector;
	FVector FingerUpComponent = FVector::UpVector;
	FVector LeftFingerDirectionComponent = FVector::UpVector;
	FVector RightFingerDirectionComponent = FVector::UpVector;
	FVector LeftFingerAxisInWrist = FVector::ForwardVector;
	FVector RightFingerAxisInWrist = FVector::ForwardVector;
	FVector LeftPalmAxisInWrist = FVector::UpVector;
	FVector RightPalmAxisInWrist = FVector::UpVector;
	FVector LeftPreferredElbowPoleComponent = FVector::ZeroVector;
	FVector RightPreferredElbowPoleComponent = FVector::ZeroVector;
	float LeftPreferredElbowPoleAlpha = 0.0f;
	float RightPreferredElbowPoleAlpha = 0.0f;
	float IKAlpha = 0.0f;
	float LeftArmIKAlpha = 0.0f;
	float RightArmIKAlpha = 0.0f;
	float PalmAlignmentAlpha = 1.0f;
	float LeftPalmAlignmentAlpha = 1.0f;
	float RightPalmAlignmentAlpha = 1.0f;
	float MaxReachScale = 1.08f;
	float BodyLoweringCm = 0.0f;
	float DoorTorsoLeanDegrees = 0.0f;
	float DoorTorsoSideLeanDegrees = 0.0f;
	bool bAdaptiveCarryBody = false;
	float LeftGripCurlAlpha = 0.0f;
	float RightGripCurlAlpha = 0.0f;
	FVector LeftIndexTargetComponent = FVector::ZeroVector;
	FVector RightIndexTargetComponent = FVector::ZeroVector;
	FVector LeftThumbTargetComponent = FVector::ZeroVector;
	FVector RightThumbTargetComponent = FVector::ZeroVector;
	FVector LeftMiddleTargetComponent = FVector::ZeroVector;
	FVector RightMiddleTargetComponent = FVector::ZeroVector;
	FVector LeftRingTargetComponent = FVector::ZeroVector;
	FVector RightRingTargetComponent = FVector::ZeroVector;
	FVector LeftPinkyTargetComponent = FVector::ZeroVector;
	FVector RightPinkyTargetComponent = FVector::ZeroVector;
	float LeftIndexIKAlpha = 0.0f;
	float RightIndexIKAlpha = 0.0f;
	float LeftThumbIKAlpha = 0.0f;
	float RightThumbIKAlpha = 0.0f;
	bool bTargetsValid = false;
	bool bLeftIndexTargetValid = false;
	bool bRightIndexTargetValid = false;
	bool bLeftThumbTargetValid = false;
	bool bRightThumbTargetValid = false;
	bool bLeftHandGripTargets = false;
	bool bRightHandGripTargets = false;
	bool bLeftHandGripAlignWrist = true;
	bool bRightHandGripAlignWrist = true;
	FVector LeftGripSurfaceNormalComponent = FVector::ZeroVector;
	FVector RightGripSurfaceNormalComponent = FVector::ZeroVector;
	bool bLeftHandEnabled = true;
	bool bRightHandEnabled = true;
	bool bSideCarryGrip = false;
	bool bPinCarryObjectWrist = false;
	bool bLimitCarryArmReach = false;
	bool bConstrainRealBoneLengths = false;
	bool bTaskStableArmBasis = false;
	FVector KickFootTargetComponent = FVector::ZeroVector;
	FVector KickKneePoleComponent = FVector::ForwardVector;
	FVector KickSupportFootTargetComponent = FVector::ZeroVector;
	FVector KickSupportKneePoleComponent = FVector::ForwardVector;
	float KickFootIKAlpha = 0.0f;
	bool bKickFootTargetValid = false;
	bool bKickRightFoot = true;
	bool bAdaptivePullPosture = false;
	FTransform PullObstacleToComponent = FTransform::Identity;
	FVector PullObstacleExtent = FVector::ZeroVector;
	bool bAdaptivePushPosture = false;
	FTransform PushObstacleToComponent = FTransform::Identity;
	FVector PushObstacleExtent = FVector::ZeroVector;
	bool bLockHorizontalTranslation = true;
	bool bGroundedFootLockEnabled = false;
	FVector GroundedFootAnchorsWorld[2] = {
		FVector::ZeroVector, FVector::ZeroVector};
	FVector GroundedPelvisTargetWorld = FVector::ZeroVector;
	float GroundedPelvisTargetAlpha = 0.0f;
	bool bMatchGroundedPelvisHeight = false;
	uint32 PoseBlendSerial = 0;
	float PoseBlendDurationSeconds = 0.0f;
	float ManualPoseBlendAlpha = 0.0f;
	bool bManualPoseBlend = false;
	bool bPreserveArmPoseDuringBlend = false;
	bool bUseAuthoredArmPoseDuringBlend = false;
	bool bPreserveRootBonesDuringBlend = false;
	bool bKeepAuthoredPlacementDuringBlend = false;
	bool bInteractionReleaseBlend = false;
	float InteractionReleaseAlpha = 0.0f;
	float SourceBasisYawDegrees = 0.0f;
	TOptional<FVector> SourceBasisPivot;
	FVector SourceBasisUp = FVector::UpVector;
	float MinimumLoopTimeSeconds = 0.0f;
	FPoseSnapshot ExternalBlendSourceSnapshot;
	bool bUseExternalBlendSource = false;
};
