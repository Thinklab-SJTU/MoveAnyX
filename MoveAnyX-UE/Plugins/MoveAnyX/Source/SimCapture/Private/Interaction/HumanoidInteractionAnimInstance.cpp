// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "HumanoidInteractionAnimInstance.h"
#include "PushPostureSolver.h"
#include "HumanoidRig.h"

#include "Animation/BoneReference.h"
#include "AnimationRuntime.h"
#include "BonePose.h"
#include "TwoBoneIK.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"

namespace
{
	FName ResolveInteractionBoneName(const FBoneContainer& Bones, const FName Role)
	{
		if (const USkeletalMesh* Mesh = Bones.GetSkeletalMeshAsset())
			return HumanoidRig::ResolveBone(*Mesh, Role);
		return HumanoidRig::ResolveBone(Bones.GetReferenceSkeleton(), Role);
	}

	using FPlacementChain = TArray<FCompactPoseBoneIndex, TInlineAllocator<8>>;

	FPlacementChain ResolvePlacementChain(const FBoneContainer& Bones)
	{
		FPlacementChain Chain;
		const FName Pelvis = ResolveInteractionBoneName(Bones, TEXT("pelvis"));
		const int32 Index = Bones.GetReferenceSkeleton().FindBoneIndex(Pelvis);
		if (Index == INDEX_NONE) return Chain;
		for (FCompactPoseBoneIndex Joint = Bones.MakeCompactPoseIndex(FMeshPoseBoneIndex(Index));
			Joint != INDEX_NONE; Joint = Bones.GetParentBoneIndex(Joint))
		{
			Chain.Add(Joint);
		}
		return Chain;
	}

	struct FResolvedInteractionBoneReference : FBoneReference
	{
		using FBoneReference::FBoneReference;
		void Initialize(const FBoneContainer& Bones)
		{
			BoneName = ResolveInteractionBoneName(Bones, BoneName);
			FBoneReference::Initialize(Bones);
		}
	};
}

#define FBoneReference FResolvedInteractionBoneReference

namespace
{
	struct FLimitedJointRotation
	{
		FQuat Rotation = FQuat::Identity;
		float SwingDegrees = 0.0f;
		float TwistDegrees = 0.0f;
		bool bLimited = false;
	};

	FQuat ShortestArc(const FQuat& Rotation)
	{
		FQuat Result = Rotation.GetNormalized();
		if (Result.W < 0.0f) Result = Result * -1.0f;
		return Result;
	}

	float QuaternionAngleDegrees(const FQuat& Rotation)
	{
		const FQuat ShortRotation = ShortestArc(Rotation);
		return FMath::RadiansToDegrees(2.0f * FMath::Acos(
			FMath::Clamp(ShortRotation.W, -1.0f, 1.0f)));
	}

	FQuat ClampQuaternionAngle(const FQuat& Rotation, const float MaxDegrees,
		bool& bOutLimited)
	{
		const FQuat ShortRotation = ShortestArc(Rotation);
		const float Angle = 2.0f * FMath::Acos(FMath::Clamp(
			ShortRotation.W, -1.0f, 1.0f));
		const float Maximum = FMath::DegreesToRadians(MaxDegrees);
		if (Angle <= Maximum || Angle <= KINDA_SMALL_NUMBER)
		{
			return ShortRotation;
		}
		bOutLimited = true;
		return FQuat::Slerp(FQuat::Identity, ShortRotation,
			Maximum / Angle).GetNormalized();
	}

	FLimitedJointRotation LimitLocalJointRotation(const FQuat& AuthoredLocal,
		const FQuat& RequestedLocal, const FVector& TwistAxisLocal,
		const float MaxSwingDegrees, const float MaxTwistDegrees)
	{
		FLimitedJointRotation Result;
		FVector TwistAxis = TwistAxisLocal.GetSafeNormal();
		if (TwistAxis.IsNearlyZero()) TwistAxis = FVector::ForwardVector;
		const FQuat Delta = ShortestArc(
			AuthoredLocal.Inverse() * RequestedLocal);
		FQuat Swing;
		FQuat Twist;
		Delta.ToSwingTwist(TwistAxis, Swing, Twist);
		bool bSwingLimited = false;
		bool bTwistLimited = false;
		const FQuat LimitedSwing = ClampQuaternionAngle(
			Swing, MaxSwingDegrees, bSwingLimited);
		const FQuat LimitedTwist = ClampQuaternionAngle(
			Twist, MaxTwistDegrees, bTwistLimited);
		const FQuat LimitedDelta = (LimitedSwing * LimitedTwist).GetNormalized();
		Result.Rotation = (AuthoredLocal * LimitedDelta).GetNormalized();
		Result.SwingDegrees = QuaternionAngleDegrees(LimitedSwing);
		Result.TwistDegrees = QuaternionAngleDegrees(LimitedTwist);
		Result.bLimited = bSwingLimited || bTwistLimited;
		return Result;
	}
}

void UHumanoidInteractionAnimInstance::SetInteractionTargets(
	const FVector& LeftComponent, const FVector& RightComponent,
	const FVector& LeftPalmDirection, const FVector& RightPalmDirection,
	const FVector& FingerUp, const FVector& InLeftFingerAxisInWrist,
	const FVector& InRightFingerAxisInWrist, const FVector& InLeftPalmAxisInWrist,
	const FVector& InRightPalmAxisInWrist, const float Alpha,
	const float InPalmAlignmentAlpha, const float InMaxReachScale, const bool bValid,
	const float InLeftGripCurlAlpha, const float InRightGripCurlAlpha,
	const bool bInSideCarryGrip, const bool bInPinCarryObjectWrist,
	const bool bInLimitCarryArmReach)
{
	LeftTargetComponent = LeftComponent;
	RightTargetComponent = RightComponent;
	LeftPalmDirectionComponent = LeftPalmDirection.GetSafeNormal();
	RightPalmDirectionComponent = RightPalmDirection.GetSafeNormal();
	FingerUpComponent = FingerUp.GetSafeNormal();
	LeftFingerDirectionComponent = RightFingerDirectionComponent = FingerUpComponent;
	LeftFingerAxisInWrist = InLeftFingerAxisInWrist.GetSafeNormal();
	RightFingerAxisInWrist = InRightFingerAxisInWrist.GetSafeNormal();
	LeftPalmAxisInWrist = InLeftPalmAxisInWrist.GetSafeNormal();
	RightPalmAxisInWrist = InRightPalmAxisInWrist.GetSafeNormal();
	IKAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	LeftArmIKAlpha = IKAlpha;
	RightArmIKAlpha = IKAlpha;
	PalmAlignmentAlpha = FMath::Clamp(InPalmAlignmentAlpha, 0.0f, 1.0f);
	LeftPalmAlignmentAlpha = PalmAlignmentAlpha;
	RightPalmAlignmentAlpha = PalmAlignmentAlpha;
	MaxReachScale = FMath::Max(1.0f, InMaxReachScale);
	LeftGripCurlAlpha = FMath::Clamp(InLeftGripCurlAlpha, 0.0f, 1.0f);
	RightGripCurlAlpha = FMath::Clamp(InRightGripCurlAlpha, 0.0f, 1.0f);
	bTargetsValid = bValid;
	bSideCarryGrip = bInSideCarryGrip;
	bPinCarryObjectWrist = bInPinCarryObjectWrist;
	bLimitCarryArmReach = bInLimitCarryArmReach;
}

void UHumanoidInteractionAnimInstance::SetInteractionArmAlphas(
	const float InLeftAlpha, const float InRightAlpha,
	const float InLeftPalmAlignmentAlpha, const float InRightPalmAlignmentAlpha)
{
	LeftArmIKAlpha = FMath::Clamp(InLeftAlpha, 0.0f, 1.0f);
	RightArmIKAlpha = FMath::Clamp(InRightAlpha, 0.0f, 1.0f);
	IKAlpha = FMath::Max(LeftArmIKAlpha, RightArmIKAlpha);
	LeftPalmAlignmentAlpha = FMath::Clamp(InLeftPalmAlignmentAlpha, 0.0f, 1.0f);
	RightPalmAlignmentAlpha = FMath::Clamp(InRightPalmAlignmentAlpha, 0.0f, 1.0f);
}

void UHumanoidInteractionAnimInstance::SetInteractionElbowPoles(
	const FVector& LeftPoleComponent, const FVector& RightPoleComponent,
	const float InLeftAlpha, const float InRightAlpha)
{
	LeftPreferredElbowPoleComponent = LeftPoleComponent.GetSafeNormal();
	RightPreferredElbowPoleComponent = RightPoleComponent.GetSafeNormal();
	LeftPreferredElbowPoleAlpha = FMath::Clamp(InLeftAlpha, 0.0f, 1.0f);
	RightPreferredElbowPoleAlpha = FMath::Clamp(InRightAlpha, 0.0f, 1.0f);
}

void UHumanoidInteractionAnimInstance::SetDoorTorsoLeanDegrees(
	const float LeanDegrees)
{
	// The range is deliberately modest: this is a natural reach lead from the
	// thorax, not a whole-body turn.  Feet and pelvis remain planted.
	DoorTorsoLeanDegrees = FMath::Clamp(LeanDegrees, -18.0f, 18.0f);
}

void UHumanoidInteractionAnimInstance::SetDoorTorsoSideLeanDegrees(
	const float LeanDegrees)
{
	DoorTorsoSideLeanDegrees = FMath::Clamp(LeanDegrees, -18.0f, 18.0f);
}

void UHumanoidInteractionAnimInstance::SetCarryFingerDirections(
	const FVector& Left, const FVector& Right)
{
	LeftFingerDirectionComponent = Left.GetSafeNormal();
	RightFingerDirectionComponent = Right.GetSafeNormal();
}

void UHumanoidInteractionAnimInstance::ClearInteractionTargets()
{
	bBottomSurfaceEnabled = false;
	bBottomRelease = false;
	bFreezeBottomGrip = false;
	IKAlpha = 0.0f;
	LeftArmIKAlpha = RightArmIKAlpha = 0.0f;
	bInteractionReleaseBlend = false;
	InteractionReleaseAlpha = 0.0f;
	LeftPreferredElbowPoleAlpha = RightPreferredElbowPoleAlpha = 0.0f;
	LeftPreferredElbowPoleComponent = RightPreferredElbowPoleComponent = FVector::ZeroVector;
	DoorTorsoLeanDegrees = 0.0f;
	DoorTorsoSideLeanDegrees = 0.0f;
	LeftGripCurlAlpha = RightGripCurlAlpha = 0.0f;
	bTargetsValid = false;
	ClearIndexFingerTargets();
	bSideCarryGrip = false;
	bPinCarryObjectWrist = false;
	bLimitCarryArmReach = false;
}

void UHumanoidInteractionAnimInstance::SetIndexFingerTarget(
	const bool bRightHand, const FVector& TargetComponent, const float Alpha)
{
	if (bRightHand)
	{
		RightIndexTargetComponent = TargetComponent;
		RightIndexIKAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
		bRightIndexTargetValid = RightIndexIKAlpha > KINDA_SMALL_NUMBER;
	}
	else
	{
		LeftIndexTargetComponent = TargetComponent;
		LeftIndexIKAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
		bLeftIndexTargetValid = LeftIndexIKAlpha > KINDA_SMALL_NUMBER;
	}
}

void UHumanoidInteractionAnimInstance::SetThumbFingerTarget(
	const bool bRightHand, const FVector& TargetComponent, const float Alpha)
{
	if (bRightHand)
	{
		RightThumbTargetComponent = TargetComponent;
		RightThumbIKAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
		bRightThumbTargetValid = RightThumbIKAlpha > KINDA_SMALL_NUMBER;
	}
	else
	{
		LeftThumbTargetComponent = TargetComponent;
		LeftThumbIKAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
		bLeftThumbTargetValid = LeftThumbIKAlpha > KINDA_SMALL_NUMBER;
	}
}

void UHumanoidInteractionAnimInstance::SetHandGripTargets(const bool bRightHand,
	const FVector& ThumbTarget, const FVector& IndexTarget, const FVector& MiddleTarget,
	const FVector& RingTarget, const FVector& PinkyTarget, const float Alpha,
	const FVector& SurfaceNormalComponent, const bool bAlignWrist)
{
	const float GripAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	if (bRightHand)
	{
		RightThumbTargetComponent = ThumbTarget;
		RightIndexTargetComponent = IndexTarget;
		RightMiddleTargetComponent = MiddleTarget;
		RightRingTargetComponent = RingTarget;
		RightPinkyTargetComponent = PinkyTarget;
		RightThumbIKAlpha = RightIndexIKAlpha = GripAlpha;
		bRightThumbTargetValid = bRightIndexTargetValid = GripAlpha > KINDA_SMALL_NUMBER;
		bRightHandGripTargets = GripAlpha > KINDA_SMALL_NUMBER;
		bRightHandGripAlignWrist = bAlignWrist;
		RightGripSurfaceNormalComponent = SurfaceNormalComponent.GetSafeNormal();
	}
	else
	{
		LeftThumbTargetComponent = ThumbTarget;
		LeftIndexTargetComponent = IndexTarget;
		LeftMiddleTargetComponent = MiddleTarget;
		LeftRingTargetComponent = RingTarget;
		LeftPinkyTargetComponent = PinkyTarget;
		LeftThumbIKAlpha = LeftIndexIKAlpha = GripAlpha;
		bLeftThumbTargetValid = bLeftIndexTargetValid = GripAlpha > KINDA_SMALL_NUMBER;
		bLeftHandGripTargets = GripAlpha > KINDA_SMALL_NUMBER;
		bLeftHandGripAlignWrist = bAlignWrist;
		LeftGripSurfaceNormalComponent = SurfaceNormalComponent.GetSafeNormal();
	}
}

void UHumanoidInteractionAnimInstance::ClearIndexFingerTargets()
{
	LeftIndexIKAlpha = RightIndexIKAlpha = 0.0f;
	bLeftIndexTargetValid = bRightIndexTargetValid = false;
	LeftThumbIKAlpha = RightThumbIKAlpha = 0.0f;
	bLeftThumbTargetValid = bRightThumbTargetValid = false;
	bLeftHandGripTargets = bRightHandGripTargets = false;
	bLeftHandGripAlignWrist = bRightHandGripAlignWrist = true;
	LeftGripSurfaceNormalComponent = RightGripSurfaceNormalComponent = FVector::ZeroVector;
}

void UHumanoidInteractionAnimInstance::SetBottomCarrySurfaces(bool bEnable,
	bool bFreezeGrip, const FVector& LeftSurface, const FVector& RightSurface, bool bInPickupApproach,
	bool bInRelease)
{
	bBottomSurfaceEnabled = bEnable;
	bPickupApproach = bEnable && bInPickupApproach;
	bBottomRelease = bEnable && bInRelease;
	bFreezeBottomGrip = bFreezeGrip;
	CarrySurfacePoints[0] = LeftSurface;
	CarrySurfacePoints[1] = RightSurface;
}

FCarrySkinContactResult UHumanoidInteractionAnimInstance::GetCarrySkinContact() const
{
	return GetProxyOnGameThread<FHumanoidInteractionAnimInstanceProxy>().GetCarrySkinContact();
}

FArmJointLimitTelemetry UHumanoidInteractionAnimInstance::GetArmJointLimitTelemetry(
	const bool bRightHand) const
{
	return GetProxyOnGameThread<FHumanoidInteractionAnimInstanceProxy>()
		.GetArmJointLimitTelemetry(bRightHand);
}

void UHumanoidInteractionAnimInstance::SetLockHorizontalTranslation(const bool bLock)
{
	bLockHorizontalTranslation = bLock;
}

void UHumanoidInteractionAnimInstance::SetGroundedFootLock(
	const bool bEnable, const FVector& LeftAnchorWorld,
	const FVector& RightAnchorWorld, const FVector& PelvisTargetWorld,
	const float PelvisTargetAlpha, const bool bMatchPelvisHeight)
{
	bGroundedFootLockEnabled = bEnable;
	GroundedFootAnchorsWorld[0] = LeftAnchorWorld;
	GroundedFootAnchorsWorld[1] = RightAnchorWorld;
	GroundedPelvisTargetWorld = PelvisTargetWorld;
	GroundedPelvisTargetAlpha = FMath::Clamp(PelvisTargetAlpha, 0.0f, 1.0f);
	bMatchGroundedPelvisHeight = bMatchPelvisHeight;
}

void UHumanoidInteractionAnimInstance::SetPreserveRootBonesDuringBlend(
	const bool bPreserve, const bool bKeepAuthoredPlacement)
{
	bPreserveRootBonesDuringBlend = bPreserve;
	bKeepAuthoredPlacementDuringBlend = bKeepAuthoredPlacement;
}

void UHumanoidInteractionAnimInstance::SetSourceBasisYawDegrees(
	const float YawDegrees, const TOptional<FVector> Pivot, const FVector Up)
{
	SourceBasisYawDegrees = FMath::UnwindDegrees(YawDegrees);
	SourceBasisPivot = Pivot;
	SourceBasisUp = Up;
}

void UHumanoidInteractionAnimInstance::SetMinimumLoopTimeSeconds(
	const float TimeSeconds)
{
	MinimumLoopTimeSeconds = FMath::Max(TimeSeconds, 0.0f);
	GetProxyOnGameThread<FHumanoidInteractionAnimInstanceProxy>()
		.SetMinimumLoopTimeSeconds(MinimumLoopTimeSeconds);
}

void UHumanoidInteractionAnimInstance::RequestPoseBlend(const float DurationSeconds)
{
	PoseBlendDurationSeconds = FMath::Max(DurationSeconds, 0.0f);
	bManualPoseBlend = false;
	bPreserveArmPoseDuringBlend = false;
	bUseAuthoredArmPoseDuringBlend = false;
	bUseExternalBlendSource = false;
	++PoseBlendSerial;
}

void UHumanoidInteractionAnimInstance::RequestPoseBlendFromSnapshot(
	const FPoseSnapshot& Snapshot, const float DurationSeconds)
{
	ExternalBlendSourceSnapshot = Snapshot;
	bUseExternalBlendSource = Snapshot.bIsValid;
	PoseBlendDurationSeconds = FMath::Max(DurationSeconds, 0.0f);
	bManualPoseBlend = false;
	bPreserveArmPoseDuringBlend = false;
	bUseAuthoredArmPoseDuringBlend = false;
	++PoseBlendSerial;
	GetProxyOnGameThread<FHumanoidInteractionAnimInstanceProxy>()
		.PrimeExternalPoseBlend(Snapshot, PoseBlendDurationSeconds, PoseBlendSerial);
}

void UHumanoidInteractionAnimInstance::RequestManualPoseBlend(
	const float InitialAlpha, const bool bPreserveArmPose)
{
	ManualPoseBlendAlpha = FMath::Clamp(InitialAlpha, 0.0f, 1.0f);
	bManualPoseBlend = true;
	bPreserveArmPoseDuringBlend = bPreserveArmPose;
	bUseAuthoredArmPoseDuringBlend = false;
	bUseExternalBlendSource = false;
	++PoseBlendSerial;
}

void UHumanoidInteractionAnimInstance::RequestManualPoseBlendFromSnapshot(
	const FPoseSnapshot& Snapshot, const float InitialAlpha,
	const bool bPreserveArmPose)
{
	ExternalBlendSourceSnapshot = Snapshot;
	bUseExternalBlendSource = Snapshot.bIsValid;
	ManualPoseBlendAlpha = FMath::Clamp(InitialAlpha, 0.0f, 1.0f);
	bManualPoseBlend = true;
	// Retain the standing torso from Snapshot but use the source animation's
	// arm as the constrained-IK baseline.  Legacy manual blending still uses
	// bPreserveArmPoseDuringBlend to lock arms to the source snapshot.
	bPreserveArmPoseDuringBlend = false;
	bUseAuthoredArmPoseDuringBlend = bPreserveArmPose;
	++PoseBlendSerial;
	GetProxyOnGameThread<FHumanoidInteractionAnimInstanceProxy>()
		.PrimeExternalPoseBlend(Snapshot, 0.0f, PoseBlendSerial);
}

void UHumanoidInteractionAnimInstance::SetManualPoseBlendAlpha(const float Alpha)
{
	ManualPoseBlendAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
}

void UHumanoidInteractionAnimInstance::SetBodyLoweringCm(const float LoweringCm)
{
	// Negative values provide a small torso clearance lift while the leg IK below
	// keeps both ankles planted. Physical side carries use this to avoid head/box
	// overlap during a low pickup without changing the authored arm trajectory.
	BodyLoweringCm = FMath::Clamp(LoweringCm, -10.0f, 50.0f);
}

void UHumanoidInteractionAnimInstance::SetKickFootTargets(
	const bool bRightFoot, const FVector& EffectorComponent,
	const FVector& KneePoleComponent, const FVector& SupportEffectorComponent,
	const FVector& SupportKneePoleComponent, const float Alpha)
{
	bKickRightFoot = bRightFoot;
	KickFootTargetComponent = EffectorComponent;
	KickKneePoleComponent = KneePoleComponent;
	KickSupportFootTargetComponent = SupportEffectorComponent;
	KickSupportKneePoleComponent = SupportKneePoleComponent;
	KickFootIKAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	bKickFootTargetValid = true;
}

void UHumanoidInteractionAnimInstance::ClearKickFootTarget()
{
	KickFootIKAlpha = 0.0f;
	bKickFootTargetValid = false;
}

FVector UHumanoidInteractionAnimInstance::GetCarryBodyOffset() const
{
	return GetProxyOnGameThread<FHumanoidInteractionAnimInstanceProxy>().GetCarryBodyOffset();
}

void UHumanoidInteractionAnimInstance::SetConstrainRealBoneLengths(
	const bool bConstrain)
{
	bConstrainRealBoneLengths = bConstrain;
}

void UHumanoidInteractionAnimInstance::SetTaskStableArmBasis(const bool bStable)
{
	bTaskStableArmBasis = bStable;
}

void UHumanoidInteractionAnimInstance::SetInteractionReleaseBlend(
	const bool bReleasing, const float Alpha)
{
	bInteractionReleaseBlend = bReleasing;
	InteractionReleaseAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
}

FAnimInstanceProxy* UHumanoidInteractionAnimInstance::CreateAnimInstanceProxy()
{
	return new FHumanoidInteractionAnimInstanceProxy(this);
}

void UHumanoidInteractionAnimInstance::SetInteractionHandMask(
	const bool bEnableLeft, const bool bEnableRight)
{
	bLeftHandEnabled = bEnableLeft;
	bRightHandEnabled = bEnableRight;
}

void FHumanoidInteractionAnimInstanceProxy::PrimeExternalPoseBlend(
	const FPoseSnapshot& Snapshot, const float DurationSeconds, const uint32 Serial)
{
	// A single transient AnimInstance may be reused by sequential interactions.
	// Every click owns a new continuity history; carrying a previous button's
	// pole or twist basis into a different target makes the first solve depend on
	// demo order and can mirror the elbow/finger even though an isolated run is
	// stable.
	LeftLastSolvedTaskPole = RightLastSolvedTaskPole = FVector::ZeroVector;
	LeftLastTaskReachAxis = RightLastTaskReachAxis = FVector::ZeroVector;
	LeftTaskPoleAppliedSerial = RightTaskPoleAppliedSerial = 0;
	LeftLastSolvedIndexPole = RightLastSolvedIndexPole = FVector::ZeroVector;
	LeftLastSolvedThumbPole = RightLastSolvedThumbPole = FVector::ZeroVector;
	LeftLastSolvedMiddlePole = RightLastSolvedMiddlePole = FVector::ZeroVector;
	LeftLastSolvedRingPole = RightLastSolvedRingPole = FVector::ZeroVector;
	LeftLastSolvedPinkyPole = RightLastSolvedPinkyPole = FVector::ZeroVector;
	bReleaseOutputHistoryValid[0] = bReleaseOutputHistoryValid[1] = false;
	ReleaseOutputHistorySerial[0] = ReleaseOutputHistorySerial[1] = 0;
	LastOutputAncestorRotations.Reset();
	LastOutputAncestorHistoryValid.Reset();
	ActivePoseBlendSerial = Serial;
	PoseBlendSerial = Serial;
	PoseBlendDurationSeconds = FMath::Max(DurationSeconds, 0.0f);
	PoseBlendElapsedSeconds = 0.0f;
	ExternalBlendSourceSnapshot = Snapshot;
	bExternalBlendSourcePending = Snapshot.bIsValid;
	PoseBlendSource.Reset();
}

void FHumanoidInteractionAnimInstanceProxy::PreUpdate(UAnimInstance* InAnimInstance, float DeltaSeconds)
{
	FAnimSingleNodeInstanceProxy::PreUpdate(InAnimInstance, DeltaSeconds);
	PoleDeltaSeconds = FMath::Max(DeltaSeconds, 0.0f);
	++PoleUpdateSerial;
	const UHumanoidInteractionAnimInstance* InteractionInstance = Cast<UHumanoidInteractionAnimInstance>(InAnimInstance);
	if (!InteractionInstance) return;
	bBottomSurfaceEnabled = InteractionInstance->bBottomSurfaceEnabled;
	if (!bFreezeBottomGrip && InteractionInstance->bFreezeBottomGrip)
	{
		// Acquired targets now include the evaluated skin-to-wrist offset.
		// Do not apply the old pre-grasp normal correction a second time.
		BottomWristNormalOffset[0] = BottomWristNormalOffset[1] = 0.0f;
	}
	bFreezeBottomGrip = InteractionInstance->bFreezeBottomGrip;
	CarrySurfacePoints[0] = InteractionInstance->CarrySurfacePoints[0];
	CarrySurfacePoints[1] = InteractionInstance->CarrySurfacePoints[1];
	if (bBottomSurfaceEnabled) BuildCarrySkinCache(InAnimInstance->GetSkelMeshComponent());
	else
	{
		bBottomGripFrozen = false;
		BottomContactBody = BottomContactBodyGoal = FVector::ZeroVector;
		BottomWristNormalOffset[0] = BottomWristNormalOffset[1] = 0.0f;
		PickupGripRetraction[0] = PickupGripRetraction[1] = 0.0f;
		SavedCarryFingerRotations.Reset();
	}
	LeftTargetComponent = InteractionInstance->LeftTargetComponent;
	RightTargetComponent = InteractionInstance->RightTargetComponent;
	LeftPalmDirectionComponent = InteractionInstance->LeftPalmDirectionComponent;
	RightPalmDirectionComponent = InteractionInstance->RightPalmDirectionComponent;
	FingerUpComponent = InteractionInstance->FingerUpComponent;
	LeftFingerDirectionComponent = InteractionInstance->LeftFingerDirectionComponent;
	RightFingerDirectionComponent = InteractionInstance->RightFingerDirectionComponent;
	LeftFingerAxisInWrist = InteractionInstance->LeftFingerAxisInWrist;
	RightFingerAxisInWrist = InteractionInstance->RightFingerAxisInWrist;
	LeftPalmAxisInWrist = InteractionInstance->LeftPalmAxisInWrist;
	RightPalmAxisInWrist = InteractionInstance->RightPalmAxisInWrist;
	LeftPreferredElbowPoleComponent = InteractionInstance->LeftPreferredElbowPoleComponent;
	RightPreferredElbowPoleComponent = InteractionInstance->RightPreferredElbowPoleComponent;
	LeftPreferredElbowPoleAlpha = InteractionInstance->LeftPreferredElbowPoleAlpha;
	RightPreferredElbowPoleAlpha = InteractionInstance->RightPreferredElbowPoleAlpha;
	bPickupApproach = InteractionInstance->bPickupApproach;
	bBottomRelease = InteractionInstance->bBottomRelease;
	bPickupBodyAdaptation = InteractionInstance->bPickupBodyAdaptation;
	PickupObstacleToComponent = InteractionInstance->PickupObstacleToComponent;
	PickupObstacleExtent = InteractionInstance->PickupObstacleExtent;
	IKAlpha = InteractionInstance->IKAlpha;
	LeftArmIKAlpha = InteractionInstance->LeftArmIKAlpha;
	RightArmIKAlpha = InteractionInstance->RightArmIKAlpha;
	PalmAlignmentAlpha = InteractionInstance->PalmAlignmentAlpha;
	LeftPalmAlignmentAlpha = InteractionInstance->LeftPalmAlignmentAlpha;
	RightPalmAlignmentAlpha = InteractionInstance->RightPalmAlignmentAlpha;
	MaxReachScale = InteractionInstance->MaxReachScale;
	BodyLoweringCm = InteractionInstance->BodyLoweringCm;
	DoorTorsoLeanDegrees = InteractionInstance->DoorTorsoLeanDegrees;
	DoorTorsoSideLeanDegrees = InteractionInstance->DoorTorsoSideLeanDegrees;
	bAdaptiveCarryBody = InteractionInstance->bAdaptiveCarryBody;
	LeftGripCurlAlpha = InteractionInstance->LeftGripCurlAlpha;
	RightGripCurlAlpha = InteractionInstance->RightGripCurlAlpha;
	LeftIndexTargetComponent = InteractionInstance->LeftIndexTargetComponent;
	RightIndexTargetComponent = InteractionInstance->RightIndexTargetComponent;
	LeftThumbTargetComponent = InteractionInstance->LeftThumbTargetComponent;
	RightThumbTargetComponent = InteractionInstance->RightThumbTargetComponent;
	LeftMiddleTargetComponent = InteractionInstance->LeftMiddleTargetComponent;
	RightMiddleTargetComponent = InteractionInstance->RightMiddleTargetComponent;
	LeftRingTargetComponent = InteractionInstance->LeftRingTargetComponent;
	RightRingTargetComponent = InteractionInstance->RightRingTargetComponent;
	LeftPinkyTargetComponent = InteractionInstance->LeftPinkyTargetComponent;
	RightPinkyTargetComponent = InteractionInstance->RightPinkyTargetComponent;
	LeftIndexIKAlpha = InteractionInstance->LeftIndexIKAlpha;
	RightIndexIKAlpha = InteractionInstance->RightIndexIKAlpha;
	LeftThumbIKAlpha = InteractionInstance->LeftThumbIKAlpha;
	RightThumbIKAlpha = InteractionInstance->RightThumbIKAlpha;
	bTargetsValid = InteractionInstance->bTargetsValid;
	bLeftIndexTargetValid = InteractionInstance->bLeftIndexTargetValid;
	bRightIndexTargetValid = InteractionInstance->bRightIndexTargetValid;
	bLeftThumbTargetValid = InteractionInstance->bLeftThumbTargetValid;
	bRightThumbTargetValid = InteractionInstance->bRightThumbTargetValid;
	bLeftHandGripTargets = InteractionInstance->bLeftHandGripTargets;
	bRightHandGripTargets = InteractionInstance->bRightHandGripTargets;
	bLeftHandGripAlignWrist = InteractionInstance->bLeftHandGripAlignWrist;
	bRightHandGripAlignWrist = InteractionInstance->bRightHandGripAlignWrist;
	LeftGripSurfaceNormalComponent = InteractionInstance->LeftGripSurfaceNormalComponent;
	RightGripSurfaceNormalComponent = InteractionInstance->RightGripSurfaceNormalComponent;
	bLeftHandEnabled = InteractionInstance->bLeftHandEnabled;
	bRightHandEnabled = InteractionInstance->bRightHandEnabled;
	bSideCarryGrip = InteractionInstance->bSideCarryGrip;
	bPinCarryObjectWrist = InteractionInstance->bPinCarryObjectWrist;
	bLimitCarryArmReach = InteractionInstance->bLimitCarryArmReach;
	bConstrainRealBoneLengths = InteractionInstance->bConstrainRealBoneLengths;
	bTaskStableArmBasis = InteractionInstance->bTaskStableArmBasis;
	bInteractionReleaseBlend = InteractionInstance->bInteractionReleaseBlend;
	InteractionReleaseAlpha = InteractionInstance->InteractionReleaseAlpha;
	KickFootTargetComponent = InteractionInstance->KickFootTargetComponent;
	KickKneePoleComponent = InteractionInstance->KickKneePoleComponent;
	KickSupportFootTargetComponent = InteractionInstance->KickSupportFootTargetComponent;
	KickSupportKneePoleComponent = InteractionInstance->KickSupportKneePoleComponent;
	KickFootIKAlpha = InteractionInstance->KickFootIKAlpha;
	bKickFootTargetValid = InteractionInstance->bKickFootTargetValid;
	bKickRightFoot = InteractionInstance->bKickRightFoot;
    if(!InteractionInstance->bAdaptivePushPosture || !InteractionInstance->bTargetsValid)
    {
        PushBodySettings=PushBodyGoal=PushBodyVelocity=PushBodyTranslation=FVector::ZeroVector;
        PushElbowPoles[0]=PushElbowPoles[1]=FVector::ZeroVector;
        PushElbowSerial[0]=PushElbowSerial[1]=0;
        PushEntryClearanceAngles[0]=PushEntryClearanceAngles[1]=0.f;
    }
    bAdaptivePullPosture = InteractionInstance->bAdaptivePullPosture;
    PullObstacleToComponent = InteractionInstance->PullObstacleToComponent;
    PullObstacleExtent = InteractionInstance->PullObstacleExtent;
    if(!bAdaptivePullPosture || !bTargetsValid)
        PullBodySettings=PullBodyVelocity=FVector::ZeroVector;
	bAdaptivePushPosture = InteractionInstance->bAdaptivePushPosture;
	PushObstacleToComponent = InteractionInstance->PushObstacleToComponent;
	PushObstacleExtent = InteractionInstance->PushObstacleExtent;
	bLockHorizontalTranslation = InteractionInstance->bLockHorizontalTranslation;
	bGroundedFootLockEnabled = InteractionInstance->bGroundedFootLockEnabled;
	GroundedFootAnchorsWorld[0] = InteractionInstance->GroundedFootAnchorsWorld[0];
	GroundedFootAnchorsWorld[1] = InteractionInstance->GroundedFootAnchorsWorld[1];
	GroundedPelvisTargetWorld = InteractionInstance->GroundedPelvisTargetWorld;
	GroundedPelvisTargetAlpha = InteractionInstance->GroundedPelvisTargetAlpha;
	bMatchGroundedPelvisHeight = InteractionInstance->bMatchGroundedPelvisHeight;
	MotionRootBones.Reset();
	if (USkeletalMeshComponent* Mesh = InteractionInstance->GetSkelMeshComponent())
	{
		GroundedFootComponentWorld = Mesh->GetComponentTransform();
		if (USkeletalMesh* Asset = Mesh->GetSkeletalMeshAsset())
		{
			MotionRootBones = HumanoidRig::ResolveMotionRootCandidates(*Asset);
			const FName Pelvis = HumanoidRig::ResolveBone(*Asset, TEXT("pelvis"));
			if (!Pelvis.IsNone()) MotionRootBones.AddUnique(Pelvis);
		}
	}
	bManualPoseBlend = InteractionInstance->bManualPoseBlend;
	bPreserveArmPoseDuringBlend = InteractionInstance->bPreserveArmPoseDuringBlend;
	bUseAuthoredArmPoseDuringBlend = InteractionInstance->bUseAuthoredArmPoseDuringBlend;
	bPreserveRootBonesDuringBlend = InteractionInstance->bPreserveRootBonesDuringBlend;
	bKeepAuthoredPlacementDuringBlend = InteractionInstance->bKeepAuthoredPlacementDuringBlend;
	SourceBasisYawDegrees = InteractionInstance->SourceBasisYawDegrees;
	SourceBasisPivot = InteractionInstance->SourceBasisPivot;
	SourceBasisUp = InteractionInstance->SourceBasisUp;
	ManualPoseBlendAlpha = InteractionInstance->ManualPoseBlendAlpha;
	PoseBlendSerial = InteractionInstance->PoseBlendSerial;
	if (PoseBlendSerial != ActivePoseBlendSerial)
	{
		ActivePoseBlendSerial = PoseBlendSerial;
		PoseBlendDurationSeconds = InteractionInstance->PoseBlendDurationSeconds;
		PoseBlendElapsedSeconds = 0.0f;
		if (InteractionInstance->bUseExternalBlendSource)
		{
			ExternalBlendSourceSnapshot = InteractionInstance->ExternalBlendSourceSnapshot;
			bExternalBlendSourcePending = ExternalBlendSourceSnapshot.bIsValid;
			PoseBlendSource.Reset();
		}
		else
		{
			bExternalBlendSourcePending = false;
			PoseBlendSource = LastEvaluatedPose;
		}
	}
	else
	{
		PoseBlendElapsedSeconds += DeltaSeconds;
	}
	LoopSeamBlendElapsedSeconds = FMath::Min(
		LoopSeamBlendElapsedSeconds + DeltaSeconds, 1.0f);
}

bool FHumanoidInteractionAnimInstanceProxy::Evaluate(FPoseContext& Output)
{
	CarrySkinContact = FCarrySkinContactResult();
	// Telemetry describes this evaluated pose only.  Clear it before either arm
	// can early-out so a completed interaction cannot report last frame's clamp.
	ArmJointTelemetry[0] = FArmJointLimitTelemetry();
	ArmJointTelemetry[1] = FArmJointLimitTelemetry();
	// Several imported locomotion clips retain the source bind pose at key zero.
	// Their initial playback already begins at the first authored motion sample,
	// but UE's automatic loop used to expose key zero for one rendered frame on
	// every wrap. Clamp before the single-node pose is sampled, not one tick later.
	const float UnclampedLoopTimeSeconds = GetCurrentTime();
	const bool bLoopWrapped = MinimumLoopTimeSeconds > KINDA_SMALL_NUMBER
		&& IsLooping() && GetPlayRate() > 0.0f
		&& PreviousLoopSampleTimeSeconds >= 0.0f
		&& UnclampedLoopTimeSeconds + 2.0f * MinimumLoopTimeSeconds
			< PreviousLoopSampleTimeSeconds;
	if (MinimumLoopTimeSeconds > KINDA_SMALL_NUMBER
		&& IsLooping() && GetPlayRate() > 0.0f
		&& GetCurrentTime() < MinimumLoopTimeSeconds)
	{
		SetCurrentTime(MinimumLoopTimeSeconds);
	}
	PreviousLoopSampleTimeSeconds = GetCurrentTime();
	const bool bEvaluated = FAnimSingleNodeInstanceProxy::Evaluate(Output);
	// Re-express the source clip before blending. When the caller supplies
	// the initial pelvis pivot, its horizontal motion shares the new basis
	// with the visible limbs.
	if (FMath::Abs(SourceBasisYawDegrees) > KINDA_SMALL_NUMBER)
	{
		const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
		FBoneReference RootRef(Bones.GetReferenceSkeleton().GetBoneName(0));
		FBoneReference PelvisRef(ResolveInteractionBoneName(Bones, TEXT("pelvis")));
		RootRef.Initialize(Bones);
		PelvisRef.Initialize(Bones);
		const FCompactPoseBoneIndex Root = RootRef.GetCompactPoseIndex(Bones);
		const FCompactPoseBoneIndex Pelvis = PelvisRef.GetCompactPoseIndex(Bones);
		if (Root != INDEX_NONE && Pelvis != INDEX_NONE)
		{
			FCSPose<FCompactPose> BeforeRotation;
			BeforeRotation.InitPose(Output.Pose);
			FTransform& RootLocal = Output.Pose[Root];
			const FQuat Correction(SourceBasisUp,
				FMath::DegreesToRadians(SourceBasisYawDegrees));
			const FVector PivotInRootSpace =
				SourceBasisPivot.Get(BeforeRotation.GetComponentSpaceTransform(Pelvis).GetLocation())
				- RootLocal.GetTranslation();
			RootLocal.AddToTranslation(PivotInRootSpace
				- Correction.RotateVector(PivotInRootSpace));
			RootLocal.SetRotation((Correction * RootLocal.GetRotation()).GetNormalized());
		}
	}
	// Imported locomotion clips are not guaranteed to have matching first and
	// last poses. The old component-side seam snapshot was requested one game
	// tick after the wrap and could itself expose a one-frame flash. Detect the
	// wrap on the animation thread, retain the pose that was actually rendered,
	// and cross-fade only the first few samples of the new cycle.
	if (bLoopWrapped && LastEvaluatedPose.Num() == Output.Pose.GetNumBones())
	{
		LoopSeamSourcePose = LastEvaluatedPose;
		LoopSeamBlendElapsedSeconds = 0.0f;
	}
	const float LoopSeamBlendDurationSeconds = FMath::Max(
		3.0f * MinimumLoopTimeSeconds, 0.10f);
	if (LoopSeamSourcePose.Num() == Output.Pose.GetNumBones()
		&& LoopSeamBlendElapsedSeconds < LoopSeamBlendDurationSeconds)
	{
		const float LinearAlpha = FMath::Clamp(
			LoopSeamBlendElapsedSeconds / LoopSeamBlendDurationSeconds,
			0.0f, 1.0f);
		const float Alpha = FMath::InterpEaseInOut(
			0.0f, 1.0f, LinearAlpha, 2.0f);
		for (const FCompactPoseBoneIndex BoneIndex : Output.Pose.ForEachBoneIndex())
		{
			FTransform Blended;
			Blended.Blend(LoopSeamSourcePose[BoneIndex.GetInt()],
				Output.Pose[BoneIndex], Alpha);
			Output.Pose[BoneIndex] = Blended;
		}
	}
	ApplyPoseBlend(Output);
	// Actor translation is driven explicitly from the sampled motion profile.
	// Keep animation root/pelvis XY locked for every interaction phase,
	// including the stop clip after contact IK has been disabled.
	if (bLockHorizontalTranslation)
	{
		for (const FName Bone : MotionRootBones) HumanoidRig::LockHorizontalTranslation(Output, Bone, GroundedFootComponentWorld);
	}
	ApplyGroundedFootLock(Output);
	// Preserve only the authored/blended body before procedural pickup
	// adaptation. A following lift blend must not apply the same crouch twice.
	PickupBodySourcePose.Reset();
	if (bPickupBodyAdaptation)
	{
		PickupBodySourcePose.SetNumUninitialized(Output.Pose.GetNumBones());
		for (const FCompactPoseBoneIndex Index : Output.Pose.ForEachBoneIndex())
			PickupBodySourcePose[Index.GetInt()] = Output.Pose[Index];
	}


	if(bAdaptivePullPosture) ConstrainRealBoneLengths(Output);
	UpdatePullPosture(Output);
	UpdatePushPosture(Output);
	ApplyGroundedBodyLowering(Output);
	ApplyPushHeadClearance(Output);
	if (bConstrainRealBoneLengths)
	{
		ConstrainRealBoneLengths(Output);
	}
	ApplyDoorTorsoLean(Output);
	if (bKickFootTargetValid)
	{
		const TCHAR* Side = bKickRightFoot ? TEXT("right") : TEXT("left");
		const TCHAR* SupportSide = bKickRightFoot ? TEXT("left") : TEXT("right");
		SolveLeg(Output,
			FName(*FString::Printf(TEXT("%s_hip"), SupportSide)),
			FName(*FString::Printf(TEXT("%s_knee"), SupportSide)),
			FName(*FString::Printf(TEXT("%s_ankle"), SupportSide)),
			KickSupportFootTargetComponent, KickSupportKneePoleComponent, 1.0f);
		if (KickFootIKAlpha > KINDA_SMALL_NUMBER)
		{
			SolveLeg(Output,
				FName(*FString::Printf(TEXT("%s_hip"), Side)),
				FName(*FString::Printf(TEXT("%s_knee"), Side)),
				FName(*FString::Printf(TEXT("%s_ankle"), Side)),
				KickFootTargetComponent, KickKneePoleComponent, KickFootIKAlpha);
		}
	}
	if (!bTargetsValid || (IKAlpha <= KINDA_SMALL_NUMBER && !bTaskStableArmBasis))
	{
		// HoiNav lift/place keeps the authored arms and only asks this instance
		// to shape the fingers around the live prop.  Finger targets therefore
		// remain valid even when no procedural arm target owns the pose.
		if (bLeftHandGripTargets)
		{
			if (bLeftHandGripAlignWrist)
			{
				AlignWristForGrip(Output, TEXT("left"),
					LeftGripSurfaceNormalComponent, LeftIndexIKAlpha);
			}
			SolveFinger(Output, TEXT("left"), TEXT("thumb"),
				LeftThumbTargetComponent, LeftThumbIKAlpha, LeftLastSolvedThumbPole);
			SolveFinger(Output, TEXT("left"), TEXT("index"),
				LeftIndexTargetComponent, LeftIndexIKAlpha, LeftLastSolvedIndexPole);
			SolveFinger(Output, TEXT("left"), TEXT("middle"),
				LeftMiddleTargetComponent, LeftIndexIKAlpha, LeftLastSolvedMiddlePole);
			SolveFinger(Output, TEXT("left"), TEXT("ring"),
				LeftRingTargetComponent, LeftIndexIKAlpha, LeftLastSolvedRingPole);
			SolveFinger(Output, TEXT("left"), TEXT("pinky"),
				LeftPinkyTargetComponent, LeftIndexIKAlpha, LeftLastSolvedPinkyPole);
		}
		if (bRightHandGripTargets)
		{
			if (bRightHandGripAlignWrist)
			{
				AlignWristForGrip(Output, TEXT("right"),
					RightGripSurfaceNormalComponent, RightIndexIKAlpha);
			}
			SolveFinger(Output, TEXT("right"), TEXT("thumb"),
				RightThumbTargetComponent, RightThumbIKAlpha, RightLastSolvedThumbPole);
			SolveFinger(Output, TEXT("right"), TEXT("index"),
				RightIndexTargetComponent, RightIndexIKAlpha, RightLastSolvedIndexPole);
			SolveFinger(Output, TEXT("right"), TEXT("middle"),
				RightMiddleTargetComponent, RightIndexIKAlpha, RightLastSolvedMiddlePole);
			SolveFinger(Output, TEXT("right"), TEXT("ring"),
				RightRingTargetComponent, RightIndexIKAlpha, RightLastSolvedRingPole);
			SolveFinger(Output, TEXT("right"), TEXT("pinky"),
				RightPinkyTargetComponent, RightIndexIKAlpha, RightLastSolvedPinkyPole);
		}
		bReleaseOutputHistoryValid[0] = bReleaseOutputHistoryValid[1] = false;
		ReleaseOutputHistorySerial[0] = ReleaseOutputHistorySerial[1] = 0;
		LastOutputAncestorRotations.Reset();
		LastOutputAncestorHistoryValid.Reset();
		CacheEvaluatedPose(Output);
		return bEvaluated;
	}
	// A non-looping single-node sequence reports false once its playback cursor
	// reaches the end even though Output still contains the held terminal pose.
	// Interaction constraints must continue to own that pose until stopping;
	// otherwise the last authored wrist roll reappears after the object stops.
	if (bLeftHandEnabled)
	{
		SolveArm(Output, TEXT("left_shoulder"), TEXT("left_elbow"), TEXT("left_wrist"),
		LeftTargetComponent, LeftPalmDirectionComponent, LeftFingerDirectionComponent,
		LeftFingerAxisInWrist, LeftPalmAxisInWrist,
		LeftPreferredElbowPoleComponent, LeftPreferredElbowPoleAlpha,
		LeftGripCurlAlpha > KINDA_SMALL_NUMBER || bPinCarryObjectWrist,
		LeftGripCurlAlpha > KINDA_SMALL_NUMBER, bLimitCarryArmReach,
		LeftArmIKAlpha, LeftPalmAlignmentAlpha);
		if (bLeftHandGripTargets && bLeftHandGripAlignWrist)
		{
			AlignWristForGrip(Output, TEXT("left"),
				LeftGripSurfaceNormalComponent,
				LeftIndexIKAlpha * LeftArmIKAlpha);
		}
		CurlFingers(Output, TEXT("left"), LeftPalmDirectionComponent,
			LeftGripCurlAlpha * LeftArmIKAlpha);
		if (bLeftIndexTargetValid)
		{
			SolveFinger(Output, TEXT("left"), TEXT("index"), LeftIndexTargetComponent,
				LeftIndexIKAlpha * LeftArmIKAlpha, LeftLastSolvedIndexPole);
		}
		if (bLeftThumbTargetValid)
		{
			SolveFinger(Output, TEXT("left"), TEXT("thumb"), LeftThumbTargetComponent,
				LeftThumbIKAlpha * LeftArmIKAlpha, LeftLastSolvedThumbPole);
		}
		if (bLeftHandGripTargets)
		{
			const float GripAlpha = LeftIndexIKAlpha * LeftArmIKAlpha;
			SolveFinger(Output, TEXT("left"), TEXT("middle"), LeftMiddleTargetComponent, GripAlpha, LeftLastSolvedMiddlePole);
			SolveFinger(Output, TEXT("left"), TEXT("ring"), LeftRingTargetComponent, GripAlpha, LeftLastSolvedRingPole);
			SolveFinger(Output, TEXT("left"), TEXT("pinky"), LeftPinkyTargetComponent, GripAlpha, LeftLastSolvedPinkyPole);
		}
	}
	else
	{
		// A later phase may re-enable this arm with a different contact frame.
		// Never price that new solve against a stale twist branch.
		bReleaseOutputHistoryValid[0] = false;
		ReleaseOutputHistorySerial[0] = 0;
		ArmJointTelemetry[0] = FArmJointLimitTelemetry();
	}
	if (bRightHandEnabled)
	{
		SolveArm(Output, TEXT("right_shoulder"), TEXT("right_elbow"), TEXT("right_wrist"),
		RightTargetComponent, RightPalmDirectionComponent, RightFingerDirectionComponent,
		RightFingerAxisInWrist, RightPalmAxisInWrist,
		RightPreferredElbowPoleComponent, RightPreferredElbowPoleAlpha,
		RightGripCurlAlpha > KINDA_SMALL_NUMBER || bPinCarryObjectWrist,
		RightGripCurlAlpha > KINDA_SMALL_NUMBER, bLimitCarryArmReach,
		RightArmIKAlpha, RightPalmAlignmentAlpha);
		if (bRightHandGripTargets && bRightHandGripAlignWrist)
		{
			AlignWristForGrip(Output, TEXT("right"),
				RightGripSurfaceNormalComponent,
				RightIndexIKAlpha * RightArmIKAlpha);
		}
		CurlFingers(Output, TEXT("right"), RightPalmDirectionComponent,
			RightGripCurlAlpha * RightArmIKAlpha);
		if (bRightIndexTargetValid)
		{
			SolveFinger(Output, TEXT("right"), TEXT("index"), RightIndexTargetComponent,
				RightIndexIKAlpha * RightArmIKAlpha, RightLastSolvedIndexPole);
		}
		if (bRightThumbTargetValid)
		{
			SolveFinger(Output, TEXT("right"), TEXT("thumb"), RightThumbTargetComponent,
				RightThumbIKAlpha * RightArmIKAlpha, RightLastSolvedThumbPole);
		}
		if (bRightHandGripTargets)
		{
			const float GripAlpha = RightIndexIKAlpha * RightArmIKAlpha;
			SolveFinger(Output, TEXT("right"), TEXT("middle"), RightMiddleTargetComponent, GripAlpha, RightLastSolvedMiddlePole);
			SolveFinger(Output, TEXT("right"), TEXT("ring"), RightRingTargetComponent, GripAlpha, RightLastSolvedRingPole);
			SolveFinger(Output, TEXT("right"), TEXT("pinky"), RightPinkyTargetComponent, GripAlpha, RightLastSolvedPinkyPole);
		}
	}
	else
	{
		bReleaseOutputHistoryValid[1] = false;
		ReleaseOutputHistorySerial[1] = 0;
		ArmJointTelemetry[1] = FArmJointLimitTelemetry();
	}
	if (bConstrainRealBoneLengths)
	{
		ConstrainRealBoneLengths(Output);
	}
	SolveBottomHandSurfaces(Output);
	ApplyPickupForearmClearance(Output);
	ApplyPushEntryClearance(Output);
	// All contact refinements above are allowed to adjust the pose, but only one
	// final continuity pass may publish the inter-frame arm history for this
	// evaluated frame.
	ApplyFinalArmContinuity(Output);
	CacheEvaluatedPose(Output);
	return true;
}

void FHumanoidInteractionAnimInstanceProxy::BuildCarrySkinCache(USkeletalMeshComponent* Mesh)
{
	USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	if (!Asset) return;
	CarrySkinUnitsPerCm = 1.0f / FMath::Max(0.0001f, float(Mesh->GetComponentScale().GetAbs().GetMin()));
	if (CarrySkinMesh.Get() == Asset && bCarrySkinCacheReady) return;
	CarrySkinMesh = Asset;
	bCarrySkinCacheReady = false;
	for (TArray<FHandVertex>& Vertices : CarrySkinVertices) Vertices.Reset();
	for (TArray<FHandVertex>& Vertices : CarryForearmVertices) Vertices.Reset();
	CarryFingerBones.Reset();
	SavedCarryFingerRotations.Reset();
	bBottomGripFrozen = false;
	const FSkeletalMeshRenderData* Render = Mesh->GetSkeletalMeshRenderData();
	const FSkinWeightVertexBuffer* Weights = Mesh->GetSkinWeightBuffer(0);
	if (!Render || Render->LODRenderData.IsEmpty() || !Weights) return;
	const FSkeletalMeshLODRenderData& LOD = Render->LODRenderData[0];
	const FReferenceSkeleton& HandReferenceSkeleton = Asset->GetRefSkeleton();
	const TArray<FMatrix44f>& InverseBind = Asset->GetRefBasesInvMatrix();




	const auto BoneIndex = [&](FName Role)
	{
		return HandReferenceSkeleton.FindBoneIndex(HumanoidRig::ResolveBone(*Asset, Role));
	};
	const int32 ElbowBones[2] = {BoneIndex(TEXT("left_elbow")), BoneIndex(TEXT("right_elbow"))};

	TMap<int32, int32> HandBones[2];
	const TCHAR* Digits[] = {TEXT("thumb"), TEXT("index"), TEXT("middle"), TEXT("ring"), TEXT("pinky")};
	for (int32 Hand = 0; Hand < 2; ++Hand)
	{
		const int32 Wrist = BoneIndex(HumanoidRig::SidedRole(Hand == 0, TEXT("wrist")));
		if (Wrist != INDEX_NONE) HandBones[Hand].Add(Wrist, -1);
		for (int32 Digit = 0; Digit < 5; ++Digit)
		{
			for (int32 Joint = 1; Joint <= 3; ++Joint)
			{
				const FString Role = FString(Digits[Digit]) + FString::FromInt(Joint);
				const int32 Bone = BoneIndex(HumanoidRig::SidedRole(Hand == 0, *Role));
				CarryFingerBones.Add(Bone);
				if (Bone != INDEX_NONE) HandBones[Hand].Add(Bone, Digit * 3 + Joint - 1);
			}
		}
	}
	// Copy only immutable vertex/influence data on the game thread. Evaluation
	// skins these vertices with THIS Output pose, never last frame's mesh pose.
	for (const FSkelMeshRenderSection& Section : LOD.RenderSections)
		for (uint32 LocalVertex = 0; LocalVertex < Section.NumVertices; ++LocalVertex)
		{
			const int32 VertexIndex = Section.BaseVertexIndex + LocalVertex;
			int32 HandWeight[2] = {0, 0}, DigitWeight[2] = {0, 0}, Region[2] = {-1, -1};
			int32 ForearmWeight[2] = {0, 0};
			FHandVertex Vertex;
			float TotalWeight = 0.0f;
			for (uint32 I = 0; I < Weights->GetMaxBoneInfluences(); ++I)
			{
				const int32 Weight = Weights->GetBoneWeight(VertexIndex, I);
				const int32 MapIndex = Weights->GetBoneIndex(VertexIndex, I);
				if (!Weight || !Section.BoneMap.IsValidIndex(MapIndex)) continue;
				const int32 Bone = Section.BoneMap[MapIndex];
				if (!InverseBind.IsValidIndex(Bone)) continue;
				FSkinInfluence& Influence = Vertex.Influences.AddDefaulted_GetRef();
				Influence.Bone = Bone;
				Influence.Weight = float(Weight);
				Influence.ReferenceInBone = FVector(InverseBind[Bone].TransformPosition(
					LOD.StaticVertexBuffers.PositionVertexBuffer.VertexPosition(VertexIndex)));
				TotalWeight += Weight;
				for (int32 Hand=0; Hand<2; ++Hand)
					if (Bone == ElbowBones[Hand]) ForearmWeight[Hand] += Weight;
				for (int32 Hand = 0; Hand < 2; ++Hand)
					if (const int32* Digit = HandBones[Hand].Find(Bone))
					{
						HandWeight[Hand] += Weight;
						if (Weight > DigitWeight[Hand]) { DigitWeight[Hand] = Weight; Region[Hand] = *Digit; }
					}
			}
			if (TotalWeight <= 0.0f || (!HandWeight[0] && !HandWeight[1] && !ForearmWeight[0] && !ForearmWeight[1])) continue;
			for (FSkinInfluence& Influence : Vertex.Influences) Influence.Weight /= TotalWeight;
			for (int32 Hand=0; Hand<2; ++Hand)
				if (ForearmWeight[Hand] >= TotalWeight*0.5f) CarryForearmVertices[Hand].Add(Vertex);
			for (int32 Hand = 0; Hand < 2; ++Hand)
				// Tiny wrist influences also occur on the upper arm in SMPL-X.
				// Only vertices predominantly deformed by this hand belong to its
				// contact envelope; an infinite support plane is not an arm collider.
				if (HandWeight[Hand] >= TotalWeight * 0.5f)
				{
					Vertex.Digit = Region[Hand] < 0 ? -1 : Region[Hand] / 3;
					Vertex.Segment = Region[Hand] < 0 ? -1 : Region[Hand] % 3;
					CarrySkinVertices[Hand].Add(Vertex);
				}
		}
	bCarrySkinCacheReady = !CarrySkinVertices[0].IsEmpty() && !CarrySkinVertices[1].IsEmpty();
}

void FHumanoidInteractionAnimInstanceProxy::SolveBottomHandSurfaces(FPoseContext& Output)
{
	if (!bBottomSurfaceEnabled || !bCarrySkinCacheReady || IKAlpha < 0.05f) return;
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	const float Unit = CarrySkinUnitsPerCm;
	const auto Compact = [&Bones](int32 Bone)
	{
		return Bone == INDEX_NONE ? FCompactPoseBoneIndex(INDEX_NONE) : Bones.MakeCompactPoseIndex(FMeshPoseBoneIndex(Bone));
	};
	const auto Skin = [&Compact](const FHandVertex& Vertex, FCSPose<FCompactPose>& Pose)
	{
		FVector Position = FVector::ZeroVector;
		for (const FSkinInfluence& I : Vertex.Influences)
		{
			const FCompactPoseBoneIndex Index = Compact(I.Bone);
			if (Index != INDEX_NONE)
				Position += Pose.GetComponentSpaceTransform(Index).TransformPosition(I.ReferenceInBone) * I.Weight;
		}
		return Position;
	};
	// Release fades the accepted hand shape instead of fitting a new grasp.
	bBottomGripFrozen = (bFreezeBottomGrip || bBottomRelease)
		&& SavedCarryFingerRotations.Num() == CarryFingerBones.Num();
	if (bBottomGripFrozen)
		for (int32 I = 0; I < CarryFingerBones.Num(); ++I)
		{
			const FCompactPoseBoneIndex Index = Compact(CarryFingerBones[I]);
			if (Index != INDEX_NONE)
				Output.Pose[Index].SetRotation(FQuat::Slerp(Output.Pose[Index].GetRotation(), SavedCarryFingerRotations[I], IKAlpha).GetNormalized());
		}
	const FVector Palms[2] = {LeftPalmDirectionComponent.GetSafeNormal(), RightPalmDirectionComponent.GetSafeNormal()};
	const FVector Fingers[2] = {LeftFingerDirectionComponent.GetSafeNormal(), RightFingerDirectionComponent.GetSafeNormal()};
	const FVector FingerAxes[2] = {LeftFingerAxisInWrist, RightFingerAxisInWrist};
	const FVector PalmAxes[2] = {LeftPalmAxisInWrist, RightPalmAxisInWrist};
	bool Valid = true;
	bool ForearmsClear = true;
	for (int32 Hand = 0; Hand < 2; ++Hand)
	{
		const TCHAR* Side = Hand == 0 ? TEXT("left") : TEXT("right");
		FBoneReference WristRef(FName(*FString::Printf(TEXT("%s_wrist"), Side)));
		WristRef.Initialize(Bones);
		const FCompactPoseBoneIndex Wrist = WristRef.GetCompactPoseIndex(Bones);
		if (Wrist == INDEX_NONE || Palms[Hand].IsNearlyZero()) { Valid = false; continue; }
		FCSPose<FCompactPose> Initial; Initial.InitPose(Output.Pose);
		const FTransform WristCS = Initial.GetComponentSpaceTransform(Wrist);
		const FVector WristPosition = WristCS.GetLocation();
		float Pitch = SavedBottomWristPitch[Hand];
		if (!bBottomGripFrozen)
		{
			// Fit the upper skin profile from palm heel to finger pads. The bone
			// palm frame is not a flat skin surface: simply translating its highest
			// point onto the load leaves the fingers several centimetres below it.
			TArray<float> Heights[6]; float AlongSum[6] = {};
			for (const FHandVertex& Vertex : CarrySkinVertices[Hand])
			{
				if (Vertex.Digit == 0) continue;
				const FVector Offset = (Skin(Vertex, Initial) - WristPosition) / Unit;
				const float Along = FVector::DotProduct(Offset, Fingers[Hand]);
				const int32 Bin = FMath::FloorToInt((Along - 1.0f) / 3.0f);
				if (Bin >= 0 && Bin < 6)
				{
					Heights[Bin].Add(FVector::DotProduct(Offset, Palms[Hand])); AlongSum[Bin] += Along;
				}
			}
			float SX=0, SY=0, SXX=0, SXY=0, Count=0;
			for (int32 Bin=0; Bin<6; ++Bin)
				if (Heights[Bin].Num() > 3)
				{
					Heights[Bin].Sort();
					const float X=AlongSum[Bin]/Heights[Bin].Num();
					const float Q=0.95f*(Heights[Bin].Num()-1);
					const int32 I=FMath::FloorToInt(Q);
					const float Y=FMath::Lerp(Heights[Bin][I],Heights[Bin][FMath::Min(I+1,Heights[Bin].Num()-1)],Q-I);
					SX+=X; SY+=Y; SXX+=X*X; SXY+=X*Y; Count+=1;
				}
			const float Denominator=Count*SXX-SX*SX;
			Pitch=Denominator>0.01f ? FMath::Clamp(-FMath::Atan((Count*SXY-SX*SY)/Denominator),FMath::DegreesToRadians(-15.0f),FMath::DegreesToRadians(15.0f)) : 0.0f;
			SavedBottomWristPitch[Hand]=Pitch;
		}
		const FQuat Tilt(FVector::CrossProduct(Fingers[Hand],Palms[Hand]).GetSafeNormal(),Pitch);
		const FVector AlignedPalm=Tilt.RotateVector(Palms[Hand]), AlignedFinger=Tilt.RotateVector(Fingers[Hand]);
		const FCompactPoseBoneIndex WristParent=Bones.GetParentBoneIndex(Wrist);
		FTransform TiltedWrist=WristCS;
		TiltedWrist.SetRotation((Tilt*WristCS.GetRotation()).GetNormalized());
		const FQuat TiltedLocal=TiltedWrist.GetRelativeTransform(Initial.GetComponentSpaceTransform(WristParent)).GetRotation();
		Output.Pose[Wrist].SetRotation(FQuat::Slerp(Output.Pose[Wrist].GetRotation(),TiltedLocal,IKAlpha).GetNormalized());
		if (bBottomRelease)
		{
			// The main arm solve already fades from the accepted wrist anchor
			// to the authored pose. Re-solving to the support plane here pulls
			// a withdrawing hand back into the object as the wrist rotates.
			// Keep only the smoothly fading contact shape; do not attract it
			// back to the object after its support has been released.
			BottomWristNormalOffset[Hand] = 0.0f;
			continue;
		}
		FCSPose<FCompactPose> Tilted; Tilted.InitPose(Output.Pose);
		float PalmTop=-FLT_MAX;
		float UndividedSurfaceTop=-FLT_MAX;
		uint8 DigitSegmentMask[5] = {};
		for (const FHandVertex& Vertex : CarrySkinVertices[Hand])
		{
			if (Vertex.Digit >= 0)
			{
				DigitSegmentMask[Vertex.Digit] |= 1u << Vertex.Segment;
				continue;
			}
			const FVector Offset=(Skin(Vertex,Tilted)-WristPosition)/Unit;
			const float Along=FVector::DotProduct(Offset,Fingers[Hand]);
			const float Height=FVector::DotProduct(Offset,Palms[Hand]);
			UndividedSurfaceTop=FMath::Max(UndividedSurfaceTop,Height);
			if (Along>1.0f && Along<12.0f) PalmTop=FMath::Max(PalmTop,Height);
		}
		if (PalmTop == -FLT_MAX) PalmTop = UndividedSurfaceTop;
		if (PalmTop==-FLT_MAX) { Valid=false; continue; }
		float SupportTop=PalmTop;
		if (!bBottomGripFrozen)
		for (int32 Digit=0; Digit<5; ++Digit)
		{
			if (DigitSegmentMask[Digit] != 7) continue;
			FCompactPoseBoneIndex Joints[3]; FQuat Source[3]; FVector Axes[3];
			bool HaveJoints=true;
			for (int32 J=0;J<3;++J)
			{
				Joints[J]=Compact(CarryFingerBones[Hand*15+Digit*3+J]);
				HaveJoints &= Joints[J]!=INDEX_NONE;
			}
			// Rigid grippers and hands with fewer joints still support the load
			// with their measured contact surface.
			if (!HaveJoints) continue;
			FCSPose<FCompactPose> Before; Before.InitPose(Output.Pose);
			for (int32 J=0;J<3;++J)
			{
				Source[J]=Output.Pose[Joints[J]].GetRotation();
				const FVector Direction=Before.GetComponentSpaceTransform(Joints[FMath::Min(J+1,2)]).GetLocation()
					-Before.GetComponentSpaceTransform(Joints[J==2?1:J]).GetLocation();
				Axes[J]=Before.GetComponentSpaceTransform(Joints[J]).GetRotation().UnrotateVector(
					FVector::CrossProduct(Direction,Palms[Hand]).GetSafeNormal());
			}
			float Angles[3]={0,0,0};
			const auto Measure=[&](float (&Heights)[3])
			{
				for (int32 J=0;J<3;++J) Output.Pose[Joints[J]].SetRotation((Source[J]*FQuat(Axes[J],FMath::DegreesToRadians(Angles[J]))).GetNormalized());
				FCSPose<FCompactPose> Candidate; Candidate.InitPose(Output.Pose);
				for (float& H:Heights) H=-FLT_MAX;
				for (const FHandVertex& V:CarrySkinVertices[Hand])
					if (V.Digit==Digit && V.Segment>=0 && V.Segment<3)
						Heights[V.Segment]=FMath::Max(Heights[V.Segment],float(FVector::DotProduct(Skin(V,Candidate)-WristPosition,Palms[Hand])/Unit));
			};
			const auto Cost=[&]()
			{
				float H[3]; Measure(H);
				if (H[0]==-FLT_MAX || H[1]==-FLT_MAX || H[2]==-FLT_MAX) return FLT_MAX;
				const float Peak=FMath::Max3(H[0],H[1],H[2]);
				const float Regularizer=FMath::Square(Angles[0])+FMath::Square(Angles[1])+FMath::Square(Angles[2]);
				if (Digit==0)
					return 8.0f*FMath::Square(FMath::Max(0.0f,Peak-PalmTop))
						+2.0f*(FMath::Square(H[1]-Peak)+FMath::Square(H[2]-Peak))+0.0001f*Regularizer;
				return 0.25f*FMath::Square(H[0]-SupportTop)+FMath::Square(H[1]-SupportTop)
					+2.0f*FMath::Square(H[2]-SupportTop)+4.0f*FMath::Square(FMath::Max(0.0f,Peak-SupportTop))+0.00003f*Regularizer;
			};
			// Joint rotations are coupled: lifting the middle pad while keeping the
			// fingertip fixed requires changing two joints together. A bounded small
			// simplex avoids the residual hovering left by one-joint-at-a-time search.
			struct FContactCandidate { FVector Angles; float Value; };
			const auto EvaluateCandidate=[&](FVector Parameters)
			{
				for (int32 J=0;J<3;++J) { Parameters[J]=FMath::Clamp(Parameters[J],-40.0,40.0); Angles[J]=float(Parameters[J]); }
				return FContactCandidate{Parameters,Cost()};
			};
			TArray<FContactCandidate,TInlineAllocator<4>> Candidates;
			Candidates.Add(EvaluateCandidate(FVector::ZeroVector));
			Candidates.Add(EvaluateCandidate(FVector(10,0,0)));
			Candidates.Add(EvaluateCandidate(FVector(0,10,0)));
			Candidates.Add(EvaluateCandidate(FVector(0,0,10)));
			for (int32 Iteration=0;Iteration<200;++Iteration)
			{
				Candidates.Sort([](const FContactCandidate& A,const FContactCandidate& B){ return A.Value<B.Value; });
				float Spread=0;
				for (int32 I=1;I<4;++I) Spread=FMath::Max(Spread,float((Candidates[I].Angles-Candidates[0].Angles).GetAbsMax()));
				if (Spread<0.02f) break;
				const FVector Center=(Candidates[0].Angles+Candidates[1].Angles+Candidates[2].Angles)/3.0;
				const FContactCandidate Reflected=EvaluateCandidate(2.0*Center-Candidates[3].Angles);
				if (Reflected.Value<Candidates[0].Value)
				{
					const FContactCandidate Expanded=EvaluateCandidate(Center+2.0*(Reflected.Angles-Center));
					Candidates[3]=Expanded.Value<Reflected.Value?Expanded:Reflected;
				}
				else if (Reflected.Value<Candidates[2].Value) Candidates[3]=Reflected;
				else
				{
					const bool Outside=Reflected.Value<Candidates[3].Value;
					const FContactCandidate Contracted=EvaluateCandidate(Center+0.5*((Outside?Reflected.Angles:Candidates[3].Angles)-Center));
					if (Contracted.Value<(Outside?Reflected.Value:Candidates[3].Value)) Candidates[3]=Contracted;
					else for (int32 I=1;I<4;++I) Candidates[I]=EvaluateCandidate(Candidates[0].Angles+0.5*(Candidates[I].Angles-Candidates[0].Angles));
				}
			}
			Candidates.Sort([](const FContactCandidate& A,const FContactCandidate& B){ return A.Value<B.Value; });
			for (int32 J=0;J<3;++J) Angles[J]=float(Candidates[0].Angles[J]);
			float Heights[3]; Measure(Heights);
			if (Digit==0) SupportTop=FMath::Max(PalmTop,FMath::Max3(Heights[0],Heights[1],Heights[2]));
			for (int32 J=0;J<3;++J) Output.Pose[Joints[J]].SetRotation(FQuat::Slerp(Source[J],Output.Pose[Joints[J]].GetRotation(),IKAlpha).GetNormalized());
		}

        // While approaching, use the already blended wrist as the correction
        // reference. Re-solving toward the final grasp several times applies
        // the reach blend repeatedly and pulls an oblique forearm into the box.
        const bool bLocalApproach = bPickupApproach && IKAlpha < 0.999f;
        FCSPose<FCompactPose> ApproachPose; ApproachPose.InitPose(Output.Pose);
        const FVector ApproachWrist = ApproachPose.GetComponentSpaceTransform(Wrist).GetLocation();
        FVector Target=bLocalApproach ? ApproachWrist : (Hand==0?LeftTargetComponent:RightTargetComponent);
        if(bPickupApproach && bLocalApproach && PickupGripRetraction[Hand]>KINDA_SMALL_NUMBER)
        {
            Target-=Fingers[Hand]*PickupGripRetraction[Hand];
            TGuardValue<float> FullSolve(IKAlpha,1.0f);
            TGuardValue<float> PreserveWrist(PalmAlignmentAlpha,bLocalApproach ? 0.0f : PalmAlignmentAlpha);
            SolveArm(Output,FName(*FString::Printf(TEXT("%s_shoulder"),Side)),FName(*FString::Printf(TEXT("%s_elbow"),Side)),WristRef.BoneName,
                Target,AlignedPalm,AlignedFinger,FingerAxes[Hand],PalmAxes[Hand],true,false,true,bLocalApproach);
        }
        if(bPickupApproach && !bLocalApproach) Target-=Fingers[Hand]*PickupGripRetraction[Hand];
        for (int32 Iteration=0;Iteration<3;++Iteration)
        {
            FCSPose<FCompactPose> Pose; Pose.InitPose(Output.Pose);
            float Intrusion=-FLT_MAX;
            const auto MeasureVertex = [&](const FHandVertex& V)
            {
                const FVector P=Skin(V,Pose);
                if(bLocalApproach)
                {
                    if(PickupObstacleExtent.IsNearlyZero()) return;
                    const FVector Local=PickupObstacleToComponent.InverseTransformPosition(P);
                    const FVector Scale=PickupObstacleToComponent.GetScale3D().GetAbs().ComponentMax(FVector(0.0001f));
                    const FVector Margin=FVector(0.2f*Unit)/Scale;
                    // Conservative oriented bounds. This first check is for a
                    // bottom pickup; do not project an infinite bottom plane
                    // onto a hand or forearm that is still outside the object.
                    if(FMath::Abs(Local.X)>PickupObstacleExtent.X+Margin.X
                        || FMath::Abs(Local.Y)>PickupObstacleExtent.Y+Margin.Y
                        || Local.Z>PickupObstacleExtent.Z+Margin.Z) return;
                }
                Intrusion=FMath::Max(Intrusion,float(FVector::DotProduct(P-CarrySurfacePoints[Hand],Palms[Hand])));
            };
            for(const FHandVertex& V:CarrySkinVertices[Hand]) MeasureVertex(V);
            if(bLocalApproach) for(const FHandVertex& V:CarryForearmVertices[Hand]) MeasureVertex(V);
            if(Intrusion==-FLT_MAX) break;
            const float Correction=bLocalApproach ? FMath::Max(0.0f,Intrusion+0.2f*Unit)
                : (Intrusion+0.15f*Unit)*FMath::SmoothStep(0.5f,1.0f,IKAlpha);
            if(FMath::Abs(Correction)<0.005f*Unit) break;
            Target-=Palms[Hand]*FMath::Clamp(Correction,-4.0f*Unit,4.0f*Unit);
            if(bLocalApproach)
            {
                // This is a small displacement of the current rigid arm,
                // preserving its wrist rotation and elbow bending plane.
                TGuardValue<float> FullSolve(IKAlpha,1.0f);
                TGuardValue<float> PreserveWrist(PalmAlignmentAlpha,0.0f);
                SolveArm(Output,FName(*FString::Printf(TEXT("%s_shoulder"),Side)),FName(*FString::Printf(TEXT("%s_elbow"),Side)),WristRef.BoneName,
                    Target,AlignedPalm,AlignedFinger,FingerAxes[Hand],PalmAxes[Hand],true,false,true,true);
            }
            else
                SolveArm(Output,FName(*FString::Printf(TEXT("%s_shoulder"),Side)),FName(*FString::Printf(TEXT("%s_elbow"),Side)),WristRef.BoneName,
                    Target,AlignedPalm,AlignedFinger,FingerAxes[Hand],PalmAxes[Hand],true,false,true);
        }


        // Anticipate the moving forearm just before touch, then remove the
        // vertical safety margin at the final support pose so the palm can
        // remain flush with the underside. The actual contact gate is unchanged.
        bool bForearmContactClear=true;
        if(bPickupApproach && IKAlpha>0.5f && !PickupObstacleExtent.IsNearlyZero())
        {
            const auto ForearmIntrusion = [&]()
            {
                FCSPose<FCompactPose> Candidate; Candidate.InitPose(Output.Pose);
                float Penetration=0.0f;
                for(const FHandVertex& V:CarryForearmVertices[Hand])
                {
                    const FVector Local=PickupObstacleToComponent.InverseTransformPosition(Skin(V,Candidate));
                    const FVector Gap=(PickupObstacleExtent-Local.GetAbs())*PickupObstacleToComponent.GetScale3D().GetAbs()+FVector((bLocalApproach ? 2.0f : 1.0f)*Unit,(bLocalApproach ? 2.0f : 1.0f)*Unit,bLocalApproach ? 1.5f*Unit : 0.0f);
                    Penetration=FMath::Max(Penetration,float(Gap.GetMin()));
                }
                return Penetration;
            };
            float Penetration=ForearmIntrusion();
            const float Start=PickupGripRetraction[Hand];
            // Evaluate may run more than once per update. Bound the change by
            // elapsed time, not the number of pose evaluations/render frames.
            const float Budget=PickupGripUpdateSerial[Hand]!=PoleUpdateSerial
                ? 22.5f*PoleDeltaSeconds*Unit : 0.0f;
            PickupGripUpdateSerial[Hand]=PoleUpdateSerial;
            while(Penetration>0.02f*Unit && PickupGripRetraction[Hand]<5.0f*Unit
                && PickupGripRetraction[Hand]-Start<Budget)
            {
                const float Step=FMath::Min3(0.25f*Unit,5.0f*Unit-PickupGripRetraction[Hand],
                    Budget-(PickupGripRetraction[Hand]-Start));
                if(Step<=KINDA_SMALL_NUMBER) break;
                PickupGripRetraction[Hand]+=Step;
                Target-=Fingers[Hand]*Step;
                TGuardValue<float> FullSolve(IKAlpha,1.0f);
                TGuardValue<float> PreserveWrist(PalmAlignmentAlpha,bLocalApproach ? 0.0f : PalmAlignmentAlpha);
                SolveArm(Output,FName(*FString::Printf(TEXT("%s_shoulder"),Side)),FName(*FString::Printf(TEXT("%s_elbow"),Side)),WristRef.BoneName,
                    Target,AlignedPalm,AlignedFinger,FingerAxes[Hand],PalmAxes[Hand],true,false,true,bLocalApproach);
                Penetration=ForearmIntrusion();
            }
            bForearmContactClear=Penetration<=0.02f*Unit;
        }
        ForearmsClear &= bForearmContactClear;

		// The grounded-body reach solve must include the skin-derived wrist
		// offset on the following frame, not only the old bone-centre target.
		BottomWristNormalOffset[Hand]=FMath::Clamp(float(FVector::DotProduct(Target-(bLocalApproach?ApproachWrist:(Hand==0?LeftTargetComponent:RightTargetComponent)),Palms[Hand])), -6.0f*Unit,4.0f*Unit);
		CarrySkinContact.WristTargets[Hand]=Target; CarrySkinContact.VertexCounts[Hand]=CarrySkinVertices[Hand].Num();
		FCSPose<FCompactPose> Final; Final.InitPose(Output.Pose);
		float PalmIntrusion=-FLT_MAX,SkinIntrusion=-FLT_MAX,UndividedIntrusion=-FLT_MAX;
		float PadIntrusion[5][2];
		for (auto& Digit:PadIntrusion) for (float& H:Digit) H=-FLT_MAX;
		const FVector FinalWrist=Final.GetComponentSpaceTransform(Wrist).GetLocation();
		for (const FHandVertex& V:CarrySkinVertices[Hand])
		{
			const FVector P=Skin(V,Final);
			const float H=FVector::DotProduct(P-CarrySurfacePoints[Hand],Palms[Hand]);
			SkinIntrusion=FMath::Max(SkinIntrusion,H);
			const float Along=FVector::DotProduct(P-FinalWrist,Fingers[Hand])/Unit;
			if (V.Digit==-1)
			{
				UndividedIntrusion=FMath::Max(UndividedIntrusion,H);
				if (Along>1.0f && Along<12.0f) PalmIntrusion=FMath::Max(PalmIntrusion,H);
			}
			if (V.Digit>=0 && V.Segment>=1) PadIntrusion[V.Digit][V.Segment-1]=FMath::Max(PadIntrusion[V.Digit][V.Segment-1],H);
		}
		float PadGap=0;
		for (const auto& Digit:PadIntrusion) for (const float H:Digit)
		{
			if (H!=-FLT_MAX) PadGap=FMath::Max(PadGap,-H/Unit);
		}
		if (PalmIntrusion == -FLT_MAX) PalmIntrusion = UndividedIntrusion;
		Valid &= PalmIntrusion != -FLT_MAX;
		CarrySkinContact.PalmGapCm[Hand]=-PalmIntrusion/Unit;
		CarrySkinContact.MinimumGapCm[Hand]=-SkinIntrusion/Unit;
		CarrySkinContact.FingerPadMaxGapCm[Hand]=PadGap;
	}
	if (!bBottomGripFrozen)
	{
		SavedCarryFingerRotations.SetNum(CarryFingerBones.Num());
		for (int32 I=0;I<CarryFingerBones.Num();++I)
		{
			const FCompactPoseBoneIndex Index=Compact(CarryFingerBones[I]);
			SavedCarryFingerRotations[I]=Index!=INDEX_NONE?Output.Pose[Index].GetRotation():FQuat::Identity;
		}
	}
	Valid &= FitBottomContactBody(Output, ForearmsClear);
	CarrySkinContact.bValid=!bBottomRelease && Valid && IKAlpha>0.99f && (!bPickupApproach || IKAlpha>=0.999f);
}


bool FHumanoidInteractionAnimInstanceProxy::FitBottomContactBody(
    FPoseContext& Output, bool bOriginalForearmsClear)
{
    const bool bAcquire = bPickupApproach && IKAlpha >= 0.999f;
    if ((!bAcquire && BottomContactBody.IsNearlyZero())
        || !bConstrainRealBoneLengths || !bCarrySkinCacheReady
        || PickupObstacleExtent.IsNearlyZero()) return bOriginalForearmsClear;

    const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
    const float Unit = CarrySkinUnitsPerCm;
    const auto Index = [&Bones](FName Name)
    {
        FBoneReference Ref(Name); Ref.Initialize(Bones);
        return Ref.GetCompactPoseIndex(Bones);
    };
    const auto Pelvis = Index(TEXT("pelvis"));
    FCompactPoseBoneIndex Collar[2], Arm[2][3], Leg[2][3];
    const TCHAR* Sides[2] = {TEXT("left"), TEXT("right")};
    for (int32 H=0; H<2; ++H)
    {
        Collar[H]=Index(FName(*FString::Printf(TEXT("%s_collar"),Sides[H])));
        const TCHAR* A[3]={TEXT("shoulder"),TEXT("elbow"),TEXT("wrist")};
        const TCHAR* L[3]={TEXT("hip"),TEXT("knee"),TEXT("ankle")};
        if (Collar[H]==INDEX_NONE) return bOriginalForearmsClear;
        for (int32 J=0; J<3; ++J)
        {
            Arm[H][J]=Index(FName(*FString::Printf(TEXT("%s_%s"),Sides[H],A[J])));
            Leg[H][J]=Index(FName(*FString::Printf(TEXT("%s_%s"),Sides[H],L[J])));
            if (Arm[H][J]==INDEX_NONE || Leg[H][J]==INDEX_NONE) return bOriginalForearmsClear;
        }
    }
    if (Pelvis==INDEX_NONE) return bOriginalForearmsClear;
    TArray<FTransform> Base;
    Base.SetNumUninitialized(Output.Pose.GetNumBones());
    for (const auto I:Output.Pose.ForEachBoneIndex()) Base[I.GetInt()]=Output.Pose[I];
    FCSPose<FCompactPose> Original; Original.InitPose(Output.Pose);
    FTransform Wrists[2], Ankles[2];
    FVector Palm[2], Finger[2];
    const FVector PalmAxis[2]={LeftPalmAxisInWrist,RightPalmAxisInWrist};
    const FVector FingerAxis[2]={LeftFingerAxisInWrist,RightFingerAxisInWrist};
    const FVector SurfaceNormals[2]={LeftPalmDirectionComponent,RightPalmDirectionComponent};
    const FVector SurfaceFingers[2]={LeftFingerDirectionComponent,RightFingerDirectionComponent};
    for (int32 H=0; H<2; ++H)
    {
        Wrists[H]=Original.GetComponentSpaceTransform(Arm[H][2]);
        Ankles[H]=Original.GetComponentSpaceTransform(Leg[H][2]);
        Palm[H]=Wrists[H].GetRotation().RotateVector(PalmAxis[H]);
        Finger[H]=Wrists[H].GetRotation().RotateVector(FingerAxis[H]);
    }
    const FVector Forward=(LeftFingerDirectionComponent+RightFingerDirectionComponent).GetSafeNormal2D();
    const auto Reset = [&]() { for (const auto I:Output.Pose.ForEachBoneIndex()) Output.Pose[I]=Base[I.GetInt()]; };
    const auto Skin = [&Bones](const FHandVertex& V, FCSPose<FCompactPose>& Pose)
    {
        FVector P=FVector::ZeroVector;
        for (const auto& Influence:V.Influences)
        {
            const auto I=Bones.MakeCompactPoseIndex(FMeshPoseBoneIndex(Influence.Bone));
            if (I!=INDEX_NONE) P+=Pose.GetComponentSpaceTransform(I).TransformPosition(Influence.ReferenceInBone)*Influence.Weight;
        }
        return P;
    };
    // Every trial starts from the same pose. Trials must not advance temporal
    // elbow filtering or alter the already fitted hand targets/finger shape.
    const auto Apply = [&](FVector Parameters)
    {
        Reset();
        const FVector Delta=(-Forward*Parameters.X-FVector::UpVector*Parameters.Y)*Unit;
        const auto Parent=Bones.GetParentBoneIndex(Pelvis);
        const FTransform ParentCS=Parent!=INDEX_NONE ? Original.GetComponentSpaceTransform(Parent) : FTransform::Identity;
        Output.Pose[Pelvis].AddToTranslation(ParentCS.InverseTransformVector(Delta));
        for (int32 H=0; H<2; ++H)
        {
            FCSPose<FCompactPose> Pose; Pose.InitPose(Output.Pose);
            const FTransform C=Pose.GetComponentSpaceTransform(Collar[H]);
            const FVector V=Pose.GetComponentSpaceTransform(Arm[H][0]).GetLocation()-C.GetLocation();
            const FVector Axis=FVector::CrossProduct(V,-FVector::UpVector).GetSafeNormal();
            const auto CP=Bones.GetParentBoneIndex(Collar[H]);
            const FQuat Q=CP!=INDEX_NONE ? Pose.GetComponentSpaceTransform(CP).GetRotation() : FQuat::Identity;
            Output.Pose[Collar[H]].SetRotation((Q.Inverse()*FQuat(Axis,FMath::DegreesToRadians(Parameters.Z))*C.GetRotation()).GetNormalized());
        }
        TGuardValue<float> FullSolve(IKAlpha,1.0f);
        TGuardValue<float> Align(PalmAlignmentAlpha,1.0f);
        TGuardValue<FVector> LeftPole(LeftFilteredCarryPole,LeftFilteredCarryPole);
        TGuardValue<FVector> RightPole(RightFilteredCarryPole,RightFilteredCarryPole);
        TGuardValue<uint64> LeftSerial(LeftPoleAppliedSerial,LeftPoleAppliedSerial);
        TGuardValue<uint64> RightSerial(RightPoleAppliedSerial,RightPoleAppliedSerial);
        for (int32 H=0; H<2; ++H)
        {
            SolveArm(Output,FName(*FString::Printf(TEXT("%s_shoulder"),Sides[H])),
                FName(*FString::Printf(TEXT("%s_elbow"),Sides[H])),FName(*FString::Printf(TEXT("%s_wrist"),Sides[H])),
                Wrists[H].GetLocation(),Palm[H],Finger[H],FingerAxis[H],PalmAxis[H],true,false,true,bBottomRelease);
            const bool bLeft = H == 0;
            if (SolveLeg(Output, HumanoidRig::SidedRole(bLeft, TEXT("hip")),
                HumanoidRig::SidedRole(bLeft, TEXT("knee")), HumanoidRig::SidedRole(bLeft, TEXT("ankle")),
                Ankles[H].GetLocation(), FVector::ZeroVector, 1.0f))
            {
                FCSPose<FCompactPose> RestoredSupport;
                RestoredSupport.InitPose(Output.Pose);
                const auto AnkleParent = Bones.GetParentBoneIndex(Leg[H][2]);
                const FQuat ParentRotation = AnkleParent == INDEX_NONE ? FQuat::Identity
                    : RestoredSupport.GetComponentSpaceTransform(AnkleParent).GetRotation();
                Output.Pose[Leg[H][2]].SetRotation(
                    (ParentRotation.Inverse() * Ankles[H].GetRotation()).GetNormalized());
            }
        }
        ConstrainRealBoneLengths(Output);
    };
    struct FFitMeasure { float Violation=0.0f; float OtherViolation=0.0f; float Forearm=-FLT_MAX; float RawForearm=-FLT_MAX; };
    const auto Measure = [&](bool bPublish)
    {
        FFitMeasure M;
        FCSPose<FCompactPose> Pose; Pose.InitPose(Output.Pose);
        const auto Check=[&](float Value) { M.Violation=FMath::Max(M.Violation,Value); };
        for (int32 H=0; H<2; ++H)
        {
            for (const FHandVertex& V:CarryForearmVertices[H])
            {
                const FVector Local=PickupObstacleToComponent.InverseTransformPosition(Skin(V,Pose));
                const FVector Raw=(PickupObstacleExtent-Local.GetAbs())*PickupObstacleToComponent.GetScale3D().GetAbs();
                const FVector Gap=Raw+FVector(Unit,Unit,0);
                M.Forearm=FMath::Max(M.Forearm,float(Gap.GetMin()/Unit));
                M.RawForearm=FMath::Max(M.RawForearm,float(Raw.GetMin()/Unit));
            }
            Check(float(FVector::Distance(Pose.GetComponentSpaceTransform(Arm[H][2]).GetLocation(),Wrists[H].GetLocation())/Unit)-0.02f);
            Check(float(FVector::Distance(Pose.GetComponentSpaceTransform(Leg[H][2]).GetLocation(),Ankles[H].GetLocation())/Unit)-0.02f);
            if (bAcquire)
            for (int32 L=0; L<2; ++L)
            {
                const FVector A=Pose.GetComponentSpaceTransform(Arm[H][1]).GetLocation();
                const FVector B=Pose.GetComponentSpaceTransform(Arm[H][2]).GetLocation();
                const FVector C=Pose.GetComponentSpaceTransform(Leg[L][0]).GetLocation();
                const FVector D=Pose.GetComponentSpaceTransform(Leg[L][1]).GetLocation();
                FVector AP,LP; FMath::SegmentDistToSegmentSafe(A,B,C,D,AP,LP);
                Check(1.5f+float((0.12*FVector::Distance(A,B)+0.23*FVector::Distance(C,D)-FVector::Distance(AP,LP))/Unit));
            }
            float PalmTop=-FLT_MAX,Top=-FLT_MAX,UndividedTop=-FLT_MAX,Pad[5][2];
            for (auto& Digit:Pad) for (float& V:Digit) V=-FLT_MAX;
            const FVector W=Pose.GetComponentSpaceTransform(Arm[H][2]).GetLocation();
            for (const auto& V:CarrySkinVertices[H])
            {
                const FVector P=Skin(V,Pose);
                const float Height=FVector::DotProduct(P-CarrySurfacePoints[H],SurfaceNormals[H])/Unit;
                const float Along=FVector::DotProduct(P-W,SurfaceFingers[H])/Unit;
                Top=FMath::Max(Top,Height);
                if (V.Digit==-1)
                {
                    UndividedTop=FMath::Max(UndividedTop,Height);
                    if (Along>1 && Along<12) PalmTop=FMath::Max(PalmTop,Height);
                }
                if (V.Digit>=0 && V.Segment>=1) Pad[V.Digit][V.Segment-1]=FMath::Max(Pad[V.Digit][V.Segment-1],Height);
            }
            float PadGap=0;
            for (const auto& Digit:Pad) for (float V:Digit)
                if (V!=-FLT_MAX) PadGap=FMath::Max(PadGap,-V);
            if (PalmTop == -FLT_MAX) PalmTop = UndividedTop;
            if (!bBottomRelease)
            {
                Check(Top-0.02f); Check(-PalmTop-0.8f); Check(PadGap-0.6f);
                if (bPublish)
                {
                    CarrySkinContact.MinimumGapCm[H]=-Top;
                    CarrySkinContact.PalmGapCm[H]=-PalmTop;
                    CarrySkinContact.FingerPadMaxGapCm[H]=PadGap;
                }
            }
        }
        M.OtherViolation=M.Violation;
        Check(M.Forearm+0.05f); // Small clearance reserve; acquisition thresholds stay unchanged.
        return M;
    };
    const auto Cost = [](FVector P) { return P.X*P.X+3.0*P.Y*P.Y+0.10*P.Z*P.Z; };
    const auto Clamp = [](FVector P) { return FVector(FMath::Clamp(P.X,-4.0,6.0),FMath::Clamp(P.Y,0.0,6.0),FMath::Clamp(P.Z,0.0,22.0)); };
    const FFitMeasure BaseMeasure=Measure(false);
    FVector Goal=FVector::ZeroVector;
    if (!bBottomRelease && (bAcquire || bFreezeBottomGrip) && BaseMeasure.Violation>0)
    {
        float Best=FLT_MAX;
        const auto Try = [&](FVector P)
        {
            P=Clamp(P); Apply(P);
            const FFitMeasure M=Measure(false);
            const float Value=10000.0f*FMath::Square(M.Violation)+float(Cost(P));
            if (Value<Best) { Best=Value; Goal=P; }
        };
        Try(BottomContactBodyGoal);
        const FFitMeasure Previous=Measure(false);
        if (Previous.Violation>0)
        {
            for (float Back:{-4.f,0.f,3.f,6.f})
                for (float Down:{0.f,2.f,4.f,6.f})
                    for (float Shoulder:{0.f,6.f,12.f,18.f,22.f}) Try(FVector(Back,Down,Shoulder));
            for (float Step:{1.f,0.5f})
            for (int32 Iteration=0;Iteration<3;++Iteration)
            {
                const FVector Start=Goal;
                for (int32 Axis=0;Axis<3;++Axis)
                    for (float Sign:{-1.f,1.f}) { FVector P=Goal; P[Axis]+=Sign*Step*(Axis==2?3.0f:1.0f); Try(P); }
                if (Goal.Equals(Start,0.001f)) break;
            }
        }
    }
    BottomContactBodyGoal=Goal;
    if (BottomContactBodySerial!=PoleUpdateSerial)
    {
        const float Alpha=1.0f-FMath::Exp(-8.0f*PoleDeltaSeconds);
        for (int32 A=0;A<3;++A)
        {
            const float Rate=A==2?30.0f:10.0f;
            BottomContactBody[A]+=FMath::Clamp(float((Goal[A]-BottomContactBody[A])*Alpha),-Rate*PoleDeltaSeconds,Rate*PoleDeltaSeconds);
        }
        if (Goal.IsNearlyZero() && BottomContactBody.Size()<0.01f) BottomContactBody=FVector::ZeroVector;
        BottomContactBodySerial=PoleUpdateSerial;
    }
    const FVector Applied=BottomContactBody*(bBottomRelease?IKAlpha:1.0f);
    if (Applied.IsNearlyZero()) Reset(); else Apply(Applied);
    const FFitMeasure Final=Measure(true);
    AppliedCarryBodyOffset+=(-Forward*Applied.X-FVector::UpVector*Applied.Y)*Unit;
    if ((bAcquire || !Applied.IsNearlyZero()) && PoleUpdateSerial%5==0)
        UE_LOG(LogTemp,Display,TEXT("[CarryBodyFit] serial=%llu acquiring=%d base_forearm=%.4f final_forearm=%.4f raw_forearm=%.4f violation=%.4f params=%s goal=%s"),
            PoleUpdateSerial,bAcquire?1:0,BaseMeasure.Forearm,Final.Forearm,Final.RawForearm,Final.Violation,*Applied.ToString(),*Goal.ToString());
    return bAcquire ? Final.Forearm<=2.0f && Final.OtherViolation<=0.001f : bOriginalForearmsClear;
}


void FHumanoidInteractionAnimInstanceProxy::ApplyPickupForearmClearance(FPoseContext& Output)
{
    if (!bPickupApproach || bFreezeBottomGrip)
    {
        PickupArmClearanceAngles[0] = PickupArmClearanceAngles[1] = 0.0f;
        return;
    }
    const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
    const auto Index = [&Bones](const TCHAR* Name)
    {
        FBoneReference Ref{FName(Name)}; Ref.Initialize(Bones);
        return Ref.GetCompactPoseIndex(Bones);
    };
    const FCompactPoseBoneIndex Shoulders[2] = {Index(TEXT("left_shoulder")), Index(TEXT("right_shoulder"))};
    const FCompactPoseBoneIndex Elbows[2] = {Index(TEXT("left_elbow")), Index(TEXT("right_elbow"))};
    const FCompactPoseBoneIndex Wrists[2] = {Index(TEXT("left_wrist")), Index(TEXT("right_wrist"))};
    const FCompactPoseBoneIndex Hips[2] = {Index(TEXT("left_hip")), Index(TEXT("right_hip"))};
    const FCompactPoseBoneIndex Knees[2] = {Index(TEXT("left_knee")), Index(TEXT("right_knee"))};
    for (int32 I=0; I<2; ++I)
        if (Shoulders[I]==INDEX_NONE || Elbows[I]==INDEX_NONE || Wrists[I]==INDEX_NONE
            || Hips[I]==INDEX_NONE || Knees[I]==INDEX_NONE) return;
    FCSPose<FCompactPose> Pose; Pose.InitPose(Output.Pose);
    const FVector Leftward = (Pose.GetComponentSpaceTransform(Shoulders[0]).GetLocation()
        - Pose.GetComponentSpaceTransform(Shoulders[1]).GetLocation()).GetSafeNormal();
    for (int32 Hand=0; Hand<2; ++Hand)
    {
        const FTransform Shoulder = Pose.GetComponentSpaceTransform(Shoulders[Hand]);
        const FVector Origin=Shoulder.GetLocation();
        const FVector Elbow=Pose.GetComponentSpaceTransform(Elbows[Hand]).GetLocation();
        const FVector Wrist=Pose.GetComponentSpaceTransform(Wrists[Hand]).GetLocation();
        const FVector Outward=Hand==0 ? Leftward : -Leftward;
        const FVector Axis=FVector::CrossProduct(-FVector::UpVector,Outward).GetSafeNormal();
        if(Axis.IsNearlyZero()) continue;
        const float ForearmRadius=FVector::Distance(Elbow,Wrist)*0.12f;
        const auto Clearance = [&](float Angle)
        {
            const FQuat Rotation(Axis,Angle);
            const FVector A=Origin+Rotation.RotateVector(Elbow-Origin);
            const FVector B=Origin+Rotation.RotateVector(Wrist-Origin);
            float Gap=FLT_MAX;
            for(int32 Leg=0;Leg<2;++Leg)
            {
                const FVector Hip=Pose.GetComponentSpaceTransform(Hips[Leg]).GetLocation();
                const FVector Knee=Pose.GetComponentSpaceTransform(Knees[Leg]).GetLocation();
                FVector ArmPoint,LegPoint;
                FMath::SegmentDistToSegmentSafe(A,B,Hip,Knee,ArmPoint,LegPoint);
                const float ThighRadius=FVector::Distance(Hip,Knee)*0.23f;
                Gap=FMath::Min(Gap,float(FVector::Distance(ArmPoint,LegPoint))-ForearmRadius-ThighRadius);
            }
            return Gap;
        };
        // A small outward shoulder swing preserves the existing elbow/wrist
        // relation. Only the brief ungrasped forearm/thigh overlap is corrected.
        // Start before contact so temporal smoothing does not first react inside
        // the leg. This is a capsule clearance bound, not exact mesh collision.
        const float Margin=1.5f*CarrySkinUnitsPerCm;
        const float MaximumAngle=FMath::DegreesToRadians(22.0f);
        float Desired=0.0f;
        if(Clearance(0.0f)<Margin)
        {
            float Low=0.0f,High=MaximumAngle;
            if(Clearance(High)>Clearance(0.0f))
            {
                for(int32 I=0;I<10;++I)
                {
                    const float Mid=0.5f*(Low+High);
                    if(Clearance(Mid)<Margin) Low=Mid; else High=Mid;
                }
                Desired=High;
            }
        }
        float& Angle=PickupArmClearanceAngles[Hand];
        if(PickupClearanceSerial!=PoleUpdateSerial)
        {
            const float Speed=FMath::DegreesToRadians(Desired>Angle ? 180.0f : 120.0f);
            Angle+=FMath::Clamp(Desired-Angle,-Speed*PoleDeltaSeconds,Speed*PoleDeltaSeconds);
        }
        if(Angle>KINDA_SMALL_NUMBER)
        {
            const FCompactPoseBoneIndex Parent=Bones.GetParentBoneIndex(Shoulders[Hand]);
            const FQuat ParentRotation=Parent!=INDEX_NONE
                ? Pose.GetComponentSpaceTransform(Parent).GetRotation() : FQuat::Identity;
            Output.Pose[Shoulders[Hand]].SetRotation((ParentRotation.Inverse()
                * FQuat(Axis,Angle) * Shoulder.GetRotation()).GetNormalized());
            // Do not acquire the object using pre-correction contact telemetry.
            // Full grasp can begin once this temporary clearance has returned.
            CarrySkinContact.bValid=false;
        }
    }
    PickupClearanceSerial=PoleUpdateSerial;
}

void FHumanoidInteractionAnimInstanceProxy::CurlFingers(
	FPoseContext& Output, const TCHAR* Side,
	const FVector& PalmDirectionComponent, const float CurlAlpha) const
{
	if (CurlAlpha <= KINDA_SMALL_NUMBER) return;
	// Long fingers are rendered with their native three-joint curl.  The mesh
	// exposes only two positional segments to SolveFinger; using incomplete
	// two-bone IK on every digit leaves its visible terminal phalanx unbounded
	// and creates the broken, sideways-finger artifact.  Thumb and index keep
	// positional surface contact below, while these three digits close in their
	// skeleton-local anatomical plane around the same held object.
	const bool bFullGrip = FCString::Strcmp(Side, TEXT("left")) == 0
		? bLeftHandGripTargets : bRightHandGripTargets;
	if (bFullGrip) return;
	const bool bExplicitIndex = FCString::Strcmp(Side, TEXT("left")) == 0
		? bLeftIndexTargetValid : bRightIndexTargetValid;
	const bool bPointingIndex = !bFullGrip && (FCString::Strcmp(Side, TEXT("left")) == 0
		? bLeftIndexTargetValid : bRightIndexTargetValid);
	const bool bSolvingThumb = FCString::Strcmp(Side, TEXT("left")) == 0
		? bLeftThumbTargetValid : bRightThumbTargetValid;
	const FVector AxisComponent = FVector::CrossProduct(
		FingerUpComponent.GetSafeNormal(),
		PalmDirectionComponent.GetSafeNormal()).GetSafeNormal();
	if (AxisComponent.IsNearlyZero()) return;
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	for (const TCHAR* Finger : {TEXT("index"), TEXT("middle"),
		TEXT("ring"), TEXT("pinky")})
	{
		// When an explicit index target is active, leave that chain in its
		// authored pose for SolveIndexFinger below.  Pre-curling it changes the
		// solver's chain root and shortens the usable reach toward the button.
		if (bExplicitIndex && FCString::Strcmp(Finger, TEXT("index")) == 0)
		{
			continue;
		}
		for (int32 Joint = 1; Joint <= 3; ++Joint)
		{
			const FName BoneName(*FString::Printf(TEXT("%s_%s%d"),
				Side, Finger, Joint));
			FBoneReference BoneRef(BoneName);
			BoneRef.Initialize(Bones);
			const FCompactPoseBoneIndex Index = BoneRef.GetCompactPoseIndex(Bones);
			if (Index == INDEX_NONE) continue;
			FCSPose<FCompactPose> ComponentPose;
			ComponentPose.InitPose(Output.Pose);
			const FQuat BoneRotation = ComponentPose
				.GetComponentSpaceTransform(Index).GetRotation();
			const FVector AxisBone = BoneRotation.Inverse()
				.RotateVector(AxisComponent).GetSafeNormal();
			// Let the proximal phalanx reach over the rail before bending
			// the middle and distal joints around its far side. Curling the
			// proximal joint too far folds the fingertip back toward the wrist.
			// A pointing hand tucks the other digits into the palm before they
			// reach the contact plane.  The ordinary grip values remain unchanged
			// for carry, door and rail interactions.
			const float JointDegrees = bPointingIndex
				? (Joint == 1 ? 100.0f : Joint == 2 ? 100.0f : 45.0f)
				: (Joint == 1 ? 45.0f : Joint == 2 ? 65.0f : 30.0f);
			FTransform& Local = Output.Pose[Index];
			Local.SetRotation((Local.GetRotation() * FQuat(
				AxisBone, FMath::DegreesToRadians(JointDegrees * CurlAlpha)))
				.GetNormalized());
		}
	}
	// An explicit narrow-grasp target owns the complete thumb chain below.
	// Otherwise keep the thumb beside the rail with a modest base splay. A large
	// opposition angle bends it backwards visually even when its bones clear
	// the collision cylinder.
	if (bSolvingThumb) return;
	FBoneReference ThumbRef(FName(*FString::Printf(TEXT("%s_thumb1"), Side)));
	ThumbRef.Initialize(Bones);
	const FCompactPoseBoneIndex ThumbIndex = ThumbRef.GetCompactPoseIndex(Bones);
	if (ThumbIndex != INDEX_NONE)
	{
		FCSPose<FCompactPose> ComponentPose;
		ComponentPose.InitPose(Output.Pose);
		const FQuat ThumbRotation = ComponentPose
			.GetComponentSpaceTransform(ThumbIndex).GetRotation();
		// Ordinary grips twist the thumb around the palm normal. A pointing hand
		// needs an actual bend away from the contact plane, so use the same
		// tangential curl axis as the tucked fingers instead of a pure twist.
		const FVector ThumbAxisComponent = bPointingIndex
			? AxisComponent : -PalmDirectionComponent.GetSafeNormal();
		const FVector ThumbAxis = ThumbRotation.Inverse()
			.RotateVector(ThumbAxisComponent).GetSafeNormal();
		const float Sign = FCString::Strcmp(Side, TEXT("left")) == 0 ? 1.0f : -1.0f;
		FTransform& Local = Output.Pose[ThumbIndex];
		const FCompactPoseBoneIndex ThumbParent = Bones.GetParentBoneIndex(ThumbIndex);
		if (ThumbParent != INDEX_NONE)
		{
			const FVector ThumbOutward = (
				-FingerUpComponent.GetSafeNormal()
				- PalmDirectionComponent.GetSafeNormal()).GetSafeNormal();
			const FQuat ParentRotation = ComponentPose
				.GetComponentSpaceTransform(ThumbParent).GetRotation();
			// Pose-local translations use the skeleton's native units, which
			// need not be world centimetres (SMPL-X is scaled by its mesh).
			// Express the clearance as a fraction of the thumb-base span.
			Local.AddToTranslation(ParentRotation.Inverse().RotateVector(
				ThumbOutward * (Local.GetTranslation().Size()
					* 0.60f * CurlAlpha)));
		}
		const float ThumbDegrees = bPointingIndex ? -45.0f : Sign * 25.0f;
		Local.SetRotation((Local.GetRotation() * FQuat(ThumbAxis,
			FMath::DegreesToRadians(ThumbDegrees * CurlAlpha))).GetNormalized());
	}
}

bool FHumanoidInteractionAnimInstanceProxy::AlignWristForGrip(
	FPoseContext& Output, const TCHAR* Side,
	const FVector& SurfaceNormalComponent, const float Alpha) const
{
	const float BlendAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	const FVector OutwardNormal = SurfaceNormalComponent.GetSafeNormal();
	if (BlendAlpha <= KINDA_SMALL_NUMBER || OutwardNormal.IsNearlyZero())
	{
		return false;
	}
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	FBoneReference WristRef(FName(*FString::Printf(TEXT("%s_wrist"), Side)));
	WristRef.Initialize(Bones);
	const FCompactPoseBoneIndex WristIndex = WristRef.GetCompactPoseIndex(Bones);
	if (WristIndex == INDEX_NONE)
	{
		return false;
	}
	FCSPose<FCompactPose> Pose;
	Pose.InitPose(Output.Pose);
	FVector BaseCentroid = FVector::ZeroVector;
	FVector IndexBase = FVector::ZeroVector;
	FVector PinkyBase = FVector::ZeroVector;
	int32 FingerCount = 0;
	for (const TCHAR* Finger : {TEXT("index"), TEXT("middle"),
		TEXT("ring"), TEXT("pinky")})
	{
		FBoneReference BaseRef(FName(*FString::Printf(
			TEXT("%s_%s1"), Side, Finger)));
		FBoneReference TipRef(FName(*FString::Printf(
			TEXT("%s_%s3"), Side, Finger)));
		BaseRef.Initialize(Bones);
		TipRef.Initialize(Bones);
		const FCompactPoseBoneIndex BaseIndex = BaseRef.GetCompactPoseIndex(Bones);
		const FCompactPoseBoneIndex TipIndex = TipRef.GetCompactPoseIndex(Bones);
		if (BaseIndex == INDEX_NONE || TipIndex == INDEX_NONE)
		{
			continue;
		}
		const FVector BaseLocation =
			Pose.GetComponentSpaceTransform(BaseIndex).GetLocation();
		BaseCentroid += BaseLocation;
		if (FCString::Stricmp(Finger, TEXT("index")) == 0) IndexBase = BaseLocation;
		if (FCString::Stricmp(Finger, TEXT("pinky")) == 0) PinkyBase = BaseLocation;
		++FingerCount;
	}
	if (FingerCount == 0)
	{
		return false;
	}
	const FVector WristLocation =
		Pose.GetComponentSpaceTransform(WristIndex).GetLocation();
	const FVector CurrentRay =
		(BaseCentroid / static_cast<float>(FingerCount) - WristLocation).GetSafeNormal();
	FVector Across = IndexBase - PinkyBase;
	Across = (Across - CurrentRay
		* FVector::DotProduct(Across, CurrentRay)).GetSafeNormal();
	FVector CurrentPalm = FVector::CrossProduct(Across, CurrentRay).GetSafeNormal();
	if (FCString::Stricmp(Side, TEXT("right")) == 0) CurrentPalm *= -1.0f;
	FVector SurfaceTangent = CurrentRay - OutwardNormal
		* FVector::DotProduct(CurrentRay, OutwardNormal);
	if (!SurfaceTangent.Normalize() || CurrentPalm.IsNearlyZero())
	{
		return false;
	}
	const FVector DesiredPalm = OutwardNormal;
	const FQuat PalmDelta = FQuat::FindBetweenNormals(CurrentPalm, DesiredPalm);
	FVector RotatedRay = FVector::VectorPlaneProject(
		PalmDelta.RotateVector(CurrentRay), DesiredPalm).GetSafeNormal();
	if (RotatedRay.IsNearlyZero())
	{
		return false;
	}
	const float TwistAngle = FMath::Atan2(
		FVector::DotProduct(DesiredPalm,
			FVector::CrossProduct(RotatedRay, SurfaceTangent)),
		FVector::DotProduct(RotatedRay, SurfaceTangent));
	FQuat Delta = (FQuat(DesiredPalm, TwistAngle) * PalmDelta).GetNormalized();
	FVector DeltaAxis = FVector::ForwardVector;
	float DeltaAngle = 0.0f;
	Delta.ToAxisAndAngle(DeltaAxis, DeltaAngle);
	if (DeltaAngle > PI) DeltaAngle -= 2.0f * PI;
	const float AppliedAngle = DeltaAngle * BlendAlpha;
	Delta = FQuat(DeltaAxis, AppliedAngle);
	const FTransform WristCS = Pose.GetComponentSpaceTransform(WristIndex);
	FTransform AlignedWristCS = WristCS;
	AlignedWristCS.SetRotation((Delta
		* WristCS.GetRotation()).GetNormalized());
	const FCompactPoseBoneIndex ParentIndex = Bones.GetParentBoneIndex(WristIndex);
	const FTransform ParentCS = ParentIndex != INDEX_NONE
		? Pose.GetComponentSpaceTransform(ParentIndex) : FTransform::Identity;
	FTransform AlignedLocal = AlignedWristCS.GetRelativeTransform(ParentCS);
	AlignedLocal.SetTranslation(Output.Pose[WristIndex].GetTranslation());
	AlignedLocal.SetScale3D(Output.Pose[WristIndex].GetScale3D());
	Output.Pose[WristIndex] = AlignedLocal;
	return true;
}

bool FHumanoidInteractionAnimInstanceProxy::SolveFinger(
	FPoseContext& Output, const TCHAR* Side, const TCHAR* Finger,
	const FVector& TargetComponent, const float Alpha, FVector& LastSolvedPole) const
{
	const float BlendAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	if (BlendAlpha <= KINDA_SMALL_NUMBER) return false;
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	FBoneReference Index1Ref(ResolveInteractionBoneName(Bones, FName(*FString::Printf(TEXT("%s_%s1"), Side, Finger))));
	FBoneReference Index2Ref(ResolveInteractionBoneName(Bones, FName(*FString::Printf(TEXT("%s_%s2"), Side, Finger))));
	FBoneReference Index3Ref(ResolveInteractionBoneName(Bones, FName(*FString::Printf(TEXT("%s_%s3"), Side, Finger))));
	Index1Ref.Initialize(Bones);
	Index2Ref.Initialize(Bones);
	Index3Ref.Initialize(Bones);
	const FCompactPoseBoneIndex Index1 = Index1Ref.GetCompactPoseIndex(Bones);
	const FCompactPoseBoneIndex Index2 = Index2Ref.GetCompactPoseIndex(Bones);
	const FCompactPoseBoneIndex Index3 = Index3Ref.GetCompactPoseIndex(Bones);
	if (Index1 == INDEX_NONE || Index2 == INDEX_NONE || Index3 == INDEX_NONE)
	{
		return false;
	}

	FCSPose<FCompactPose> CSPose;
	CSPose.InitPose(Output.Pose);
	FTransform Index1CS = CSPose.GetComponentSpaceTransform(Index1);
	FTransform Index2CS = CSPose.GetComponentSpaceTransform(Index2);
	FTransform Index3CS = CSPose.GetComponentSpaceTransform(Index3);
	const FTransform AuthoredIndex1CS = Index1CS;
	const FTransform AuthoredIndex2CS = Index2CS;
	const FTransform AuthoredIndex3CS = Index3CS;
	const float ProximalLength = FVector::Distance(
		AuthoredIndex1CS.GetLocation(), AuthoredIndex2CS.GetLocation());
	const float DistalLength = FVector::Distance(
		AuthoredIndex2CS.GetLocation(), AuthoredIndex3CS.GetLocation());
	// The interaction component already moves the button target continuously
	// from the authored fingertip to contact and back.  Solve that trajectory
	// directly here, then fade the solved local rotations below.  Interpolating
	// the target a second time while applying the complete solved pose caused the
	// short finger chain to leave its maximum-reach clamp in a single frame.
	FVector SolveTarget = TargetComponent;
	if (ProximalLength > KINDA_SMALL_NUMBER && DistalLength > KINDA_SMALL_NUMBER)
	{
		FVector FingerAxis = SolveTarget - AuthoredIndex1CS.GetLocation();
		const float RequestedDistance = FingerAxis.Size();
		if (!FingerAxis.Normalize()) FingerAxis =
			(AuthoredIndex3CS.GetLocation() - AuthoredIndex1CS.GetLocation()).GetSafeNormal();
		if (!FingerAxis.IsNearlyZero())
		{
			// Finger IK uses the same rigid-link rule as the arm.  The wider
			// interior-angle range leaves room for a natural press while avoiding
			// a folded or hyperextended index chain when the button is tiny.
			constexpr float MinFingerInteriorDegrees = 25.0f;
			// Keep a visible bend reserve.  At 175 degrees the two links are almost
			// collinear: a millimetre-scale target change can rotate the distal link
			// by tens of degrees even though the fingertip itself barely moves.
			// 165 degrees still reads as an extended pressing finger while keeping
			// the two-bone solve away from that geometric singularity.
			constexpr float MaxFingerInteriorDegrees = 165.0f;
			const float TriangleMinReach = FMath::Abs(ProximalLength - DistalLength) + 0.001f;
			const float TriangleMaxReach = ProximalLength + DistalLength - 0.001f;
			const float MinAngleReach = FMath::Sqrt(FMath::Max(0.0f,
				FMath::Square(ProximalLength) + FMath::Square(DistalLength)
				- 2.0f * ProximalLength * DistalLength * FMath::Cos(
					FMath::DegreesToRadians(MinFingerInteriorDegrees))));
			const float MaxAngleReach = FMath::Sqrt(FMath::Max(0.0f,
				FMath::Square(ProximalLength) + FMath::Square(DistalLength)
				- 2.0f * ProximalLength * DistalLength * FMath::Cos(
					FMath::DegreesToRadians(MaxFingerInteriorDegrees))));
			const float MinReach = FMath::Max(TriangleMinReach, MinAngleReach);
			const float MaxReach = FMath::Min(TriangleMaxReach, MaxAngleReach);
			const float ReachDistance = FMath::Clamp(
				RequestedDistance, MinReach, FMath::Max(MinReach, MaxReach));
			SolveTarget = AuthoredIndex1CS.GetLocation() + FingerAxis * ReachDistance;
		}
	}
	FVector Pole = Index2CS.GetLocation();
	const FVector ChainAxis = SolveTarget - Index1CS.GetLocation();
	if (ChainAxis.SizeSquared() > KINDA_SMALL_NUMBER)
	{
		// The idle source finger is almost straight, so its tiny authored bend can
		// cross zero between frames. Prefer the task-stable palm half-plane and use
		// the authored bend only when that plane is degenerate.
		const FVector SidePalmDirection =
			FCString::Strcmp(Side, TEXT("left")) == 0
				? LeftPalmDirectionComponent : RightPalmDirectionComponent;
		FVector StableBend = -SidePalmDirection.GetSafeNormal();
		StableBend -= ChainAxis * (FVector::DotProduct(
			StableBend, ChainAxis) / ChainAxis.SizeSquared());
		if (!StableBend.Normalize())
		{
			StableBend = Index2CS.GetLocation() - Index1CS.GetLocation();
			StableBend -= ChainAxis * (FVector::DotProduct(
				StableBend, ChainAxis) / ChainAxis.SizeSquared());
			if (!StableBend.Normalize())
			{
				StableBend = FVector::CrossProduct(
					ChainAxis, FingerUpComponent).GetSafeNormal();
			}
		}
		if (!StableBend.IsNearlyZero())
		{
			// Enter and leave task IK through the currently authored bending plane.
			// Changing only the fingertip target is insufficient: at a tiny alpha a
			// full task pole can put index2 on the opposite side of the chord while
			// index3 remains almost stationary.  Blend the pole itself before the
			// rigid solve so alpha zero is exactly the source finger pose.
			FVector AuthoredBend = AuthoredIndex2CS.GetLocation()
				- AuthoredIndex1CS.GetLocation();
			AuthoredBend -= ChainAxis * (FVector::DotProduct(
				AuthoredBend, ChainAxis) / ChainAxis.SizeSquared());
			if (bTaskStableArmBasis && AuthoredBend.Normalize())
			{
				// A pole and its negation describe the two mirrored two-bone
				// solutions.  Keep the task direction in the authored half-plane
				// before interpolation; FindBetweenNormals is axis-ambiguous when
				// the two inputs approach 180 degrees apart.
				if (FVector::DotProduct(AuthoredBend, StableBend) < 0.0f)
				{
					StableBend *= -1.0f;
				}
				const FQuat ToTaskPole = FQuat::FindBetweenNormals(
					AuthoredBend, StableBend);
				StableBend = FQuat::Slerp(
					FQuat::Identity, ToTaskPole,
					FMath::SmoothStep(0.0f, 1.0f, BlendAlpha))
					.RotateVector(AuthoredBend).GetSafeNormal();
			}
			const FVector ReachAxis = ChainAxis.GetSafeNormal();
			FVector PreviousInPlane = LastSolvedPole
				- ReachAxis * FVector::DotProduct(LastSolvedPole, ReachAxis);
			if (PreviousInPlane.Normalize())
			{
				if (FVector::DotProduct(PreviousInPlane, StableBend) < 0.0f)
				{
					StableBend *= -1.0f;
				}
				const float Angle = FMath::Acos(FMath::Clamp(
					static_cast<float>(FVector::DotProduct(
						PreviousInPlane, StableBend)), -1.0f, 1.0f));
				const float MaxAngle = FMath::DegreesToRadians(
					180.0f * FMath::Max(PoleDeltaSeconds, 1.0f / 120.0f));
				if (Angle > MaxAngle && MaxAngle > KINDA_SMALL_NUMBER)
				{
					StableBend = FQuat::Slerp(
						FQuat::Identity,
						FQuat::FindBetweenNormals(PreviousInPlane, StableBend),
						MaxAngle / Angle).RotateVector(
							PreviousInPlane).GetSafeNormal();
				}
			}
			LastSolvedPole = StableBend;
			Pole = Index1CS.GetLocation() + StableBend * 5.0f;
		}
	}
	AnimationCore::SolveTwoBoneIK(Index1CS, Index2CS, Index3CS, Pole,
		SolveTarget, false, 1.0f, 1.0f);

	const FVector AuthoredUpper = (AuthoredIndex2CS.GetLocation()
		- AuthoredIndex1CS.GetLocation()).GetSafeNormal();
	const FVector SolvedUpper = (Index2CS.GetLocation()
		- Index1CS.GetLocation()).GetSafeNormal();
	if (!AuthoredUpper.IsNearlyZero() && !SolvedUpper.IsNearlyZero())
	{
		Index1CS.SetRotation((FQuat::FindBetweenNormals(AuthoredUpper, SolvedUpper)
			* AuthoredIndex1CS.GetRotation()).GetNormalized());
	}
	const FVector AuthoredLower = (AuthoredIndex3CS.GetLocation()
		- AuthoredIndex2CS.GetLocation()).GetSafeNormal();
	const FVector SolvedLower = (Index3CS.GetLocation()
		- Index2CS.GetLocation()).GetSafeNormal();
	if (!AuthoredLower.IsNearlyZero() && !SolvedLower.IsNearlyZero())
	{
		Index2CS.SetRotation((FQuat::FindBetweenNormals(AuthoredLower, SolvedLower)
			* AuthoredIndex2CS.GetRotation()).GetNormalized());
		// The terminal phalanx has no additional positional degree of freedom in
		// this two-link solve, but it is visible geometry.  Leaving it in the
		// authored extension pose makes a fingertip stick sideways out of an
		// otherwise correctly closed chain.  Carry the final solved-link rotation
		// into that last phalanx so the entire digit follows the grasp arc.
		Index3CS.SetRotation((FQuat::FindBetweenNormals(AuthoredLower, SolvedLower)
			* AuthoredIndex3CS.GetRotation()).GetNormalized());
	}

	const FCompactPoseBoneIndex Index1Parent = Bones.GetParentBoneIndex(Index1);
	const FTransform ParentCS = Index1Parent != INDEX_NONE
		? CSPose.GetComponentSpaceTransform(Index1Parent) : FTransform::Identity;
	const FTransform SolvedIndex1Local = Index1CS.GetRelativeTransform(ParentCS);
	const FTransform SolvedIndex2Local = Index2CS.GetRelativeTransform(Index1CS);
	const FTransform SolvedIndex3Local = Index3CS.GetRelativeTransform(Index2CS);
	const float OutputBlendAlpha = bTaskStableArmBasis
		? FMath::SmoothStep(0.0f, 1.0f, BlendAlpha) : BlendAlpha;
	const auto BlendFingerBone = [&Output, &Bones, OutputBlendAlpha](
		const FCompactPoseBoneIndex Index, const FTransform& Solved)
	{
		FTransform& Local = Output.Pose[Index];
		Local.SetRotation(FQuat::Slerp(Local.GetRotation(), Solved.GetRotation(),
			OutputBlendAlpha).GetNormalized());
		Local.SetTranslation(Bones.GetRefPoseTransform(Index).GetTranslation());
		Local.SetScale3D(Bones.GetRefPoseTransform(Index).GetScale3D());
	};
	BlendFingerBone(Index1, SolvedIndex1Local);
	BlendFingerBone(Index2, SolvedIndex2Local);
	BlendFingerBone(Index3, SolvedIndex3Local);
	return true;
}

bool FHumanoidInteractionAnimInstanceProxy::SolveCurlFingerCCD(
	FPoseContext& Output, const TCHAR* Side, const TCHAR* Finger,
	const FVector& TargetComponent, const float Alpha) const
{
	const float BlendAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	if (BlendAlpha <= KINDA_SMALL_NUMBER) return false;
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	const auto BoneIndex = [&Bones, Side, Finger](const int32 Joint) {
		FBoneReference Ref(FName(*FString::Printf(TEXT("%s_%s%d"), Side, Finger, Joint)));
		Ref.Initialize(Bones);
		return Ref.GetCompactPoseIndex(Bones);
	};
	const FCompactPoseBoneIndex Index1 = BoneIndex(1);
	const FCompactPoseBoneIndex Index2 = BoneIndex(2);
	const FCompactPoseBoneIndex Index3 = BoneIndex(3);
	if (Index1 == INDEX_NONE || Index2 == INDEX_NONE || Index3 == INDEX_NONE) return false;
	const FVector SidePalm = FCString::Strcmp(Side, TEXT("left")) == 0
		? LeftPalmDirectionComponent : RightPalmDirectionComponent;
	const FVector CurlAxis = FVector::CrossProduct(
		FingerUpComponent.GetSafeNormal(), SidePalm.GetSafeNormal()).GetSafeNormal();
	if (CurlAxis.IsNearlyZero()) return false;

	FCSPose<FCompactPose> CSPose;
	CSPose.InitPose(Output.Pose);
	const FTransform Initial2 = CSPose.GetComponentSpaceTransform(Index2);
	const FTransform Initial3 = CSPose.GetComponentSpaceTransform(Index3);
	const FVector LowerDirection = (Initial3.GetLocation() - Initial2.GetLocation()).GetSafeNormal();
	const float TerminalLength = FVector::Distance(Initial2.GetLocation(), Initial3.GetLocation()) * 0.65f;
	if (LowerDirection.IsNearlyZero() || TerminalLength <= KINDA_SMALL_NUMBER) return false;
	// SMPL-X exposes the third phalanx but no fingertip bone.  Model the final
	// visible segment explicitly, then rotate all three anatomical joints in a
	// single palm-tangential plane.  This avoids the missing-endpoint artifact
	// of treating a three-joint digit as a two-link chain.
	const FVector TerminalAxisLocal = Initial3.GetRotation().Inverse()
		.RotateVector(LowerDirection).GetSafeNormal();
	const TArray<FCompactPoseBoneIndex, TInlineAllocator<3>> Joints = {Index3, Index2, Index1};
	for (int32 Iteration = 0; Iteration < 3; ++Iteration)
	{
		for (const FCompactPoseBoneIndex Joint : Joints)
		{
			CSPose.InitPose(Output.Pose);
			const FTransform JointCS = CSPose.GetComponentSpaceTransform(Joint);
			const FTransform Current3 = CSPose.GetComponentSpaceTransform(Index3);
			const FVector End = Current3.GetLocation()
				+ Current3.GetRotation().RotateVector(TerminalAxisLocal) * TerminalLength;
			FVector From = End - JointCS.GetLocation();
			FVector To = TargetComponent - JointCS.GetLocation();
			From -= CurlAxis * FVector::DotProduct(From, CurlAxis);
			To -= CurlAxis * FVector::DotProduct(To, CurlAxis);
			if (!From.Normalize() || !To.Normalize()) continue;
			const float SignedAngle = FMath::Atan2(
				FVector::DotProduct(CurlAxis, FVector::CrossProduct(From, To)),
				FVector::DotProduct(From, To));
			const float Step = FMath::Clamp(SignedAngle,
				-FMath::DegreesToRadians(22.0f), FMath::DegreesToRadians(22.0f)) * BlendAlpha;
			if (FMath::Abs(Step) <= KINDA_SMALL_NUMBER) continue;
			FTransform SolvedCS = JointCS;
			SolvedCS.SetRotation((FQuat(CurlAxis, Step) * JointCS.GetRotation()).GetNormalized());
			const FCompactPoseBoneIndex Parent = Bones.GetParentBoneIndex(Joint);
			const FTransform ParentCS = Parent != INDEX_NONE
				? CSPose.GetComponentSpaceTransform(Parent) : FTransform::Identity;
			Output.Pose[Joint].SetRotation(SolvedCS.GetRelativeTransform(ParentCS).GetRotation());
		}
	}
	return true;
}

void FHumanoidInteractionAnimInstanceProxy::ApplyPoseBlend(FPoseContext& Output)
{
	if (bExternalBlendSourcePending)
	{
		const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
		TMap<FName, int32> SnapshotBoneIndices;
		SnapshotBoneIndices.Reserve(ExternalBlendSourceSnapshot.BoneNames.Num());
		for (int32 SnapshotIndex = 0;
			SnapshotIndex < ExternalBlendSourceSnapshot.BoneNames.Num(); ++SnapshotIndex)
		{
			SnapshotBoneIndices.Add(
				ExternalBlendSourceSnapshot.BoneNames[SnapshotIndex], SnapshotIndex);
		}
		PoseBlendSource.SetNum(Output.Pose.GetNumBones());
		for (const FCompactPoseBoneIndex BoneIndex : Output.Pose.ForEachBoneIndex())
		{
			const int32 MeshIndex = Bones.MakeMeshPoseIndex(BoneIndex).GetInt();
			const FName BoneName = Bones.GetReferenceSkeleton().GetBoneName(MeshIndex);
			const int32* SnapshotIndex = SnapshotBoneIndices.Find(BoneName);
			PoseBlendSource[BoneIndex.GetInt()] =
				SnapshotIndex
				&& ExternalBlendSourceSnapshot.LocalTransforms.IsValidIndex(*SnapshotIndex)
				? ExternalBlendSourceSnapshot.LocalTransforms[*SnapshotIndex]
				: Output.Pose[BoneIndex];
		}
		bExternalBlendSourcePending = false;
	}
	if (PoseBlendSource.Num() != Output.Pose.GetNumBones()
		|| (!bManualPoseBlend && PoseBlendDurationSeconds <= KINDA_SMALL_NUMBER))
	{
		return;
	}
	const float LinearAlpha = bManualPoseBlend
		? ManualPoseBlendAlpha
		: FMath::Clamp(PoseBlendElapsedSeconds / PoseBlendDurationSeconds, 0.0f, 1.0f);
	const float Alpha = bManualPoseBlend
		? LinearAlpha
		: FMath::InterpEaseInOut(0.0f, 1.0f, LinearAlpha, 2.0f);
	TSet<int32> PreservedArmIndices;
	if (bPreserveArmPoseDuringBlend || bUseAuthoredArmPoseDuringBlend)
	{
		const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
		for (const FName BoneName : {
			FName(TEXT("spine1")), FName(TEXT("spine2")),
			FName(TEXT("spine3")), FName(TEXT("neck")),
			FName(TEXT("left_collar")), FName(TEXT("left_shoulder")),
			FName(TEXT("left_elbow")), FName(TEXT("left_wrist")),
			FName(TEXT("right_collar")), FName(TEXT("right_shoulder")),
			FName(TEXT("right_elbow")), FName(TEXT("right_wrist"))})
		{
			FBoneReference BoneRef(ResolveInteractionBoneName(Bones, BoneName));
			BoneRef.Initialize(Bones);
			const FCompactPoseBoneIndex BoneIndex = BoneRef.GetCompactPoseIndex(Bones);
			if (BoneIndex != INDEX_NONE) PreservedArmIndices.Add(BoneIndex.GetInt());
		}
	}
	const FBoneContainer& BlendBones = Output.Pose.GetBoneContainer();
	const FName FacingBasisBone = bPreserveRootBonesDuringBlend
		? ResolveInteractionBoneName(BlendBones, TEXT("pelvis")) : NAME_None;
	FPlacementChain PlacementIndices;
	if (bKeepAuthoredPlacementDuringBlend) PlacementIndices = ResolvePlacementChain(BlendBones);
	for (const FCompactPoseBoneIndex BoneIndex : Output.Pose.ForEachBoneIndex())
	{
		if (bKeepAuthoredPlacementDuringBlend
			&& (BlendBones.GetParentBoneIndex(BoneIndex) == INDEX_NONE
				|| PlacementIndices.Contains(BoneIndex))) continue;
		if (!FacingBasisBone.IsNone())
		{
			const int32 MeshIndex = BlendBones.MakeMeshPoseIndex(BoneIndex).GetInt();
			if (BlendBones.GetReferenceSkeleton().GetBoneName(MeshIndex) == FacingBasisBone)
			{
				// Keep the visible facing inherited from the gait while accepting
				// target translation, pitch, roll and scale.
				const FVector TargetTranslation = Output.Pose[BoneIndex].GetTranslation();
				FTransform BlendedRoot;
				BlendedRoot.Blend(
					PoseBlendSource[BoneIndex.GetInt()], Output.Pose[BoneIndex], Alpha);
				BlendedRoot.SetTranslation(TargetTranslation);
				// Keep the route/locomotion-facing yaw that owned the pose at handoff.
				// In particular, a backward carry must remain backward: rotating the
				// pelvis through the nearly 180-degree authored delta twists the whole
				// upper body even though the contact pose itself is already correct.
				FRotator StableRotation = BlendedRoot.Rotator();
				StableRotation.Yaw =
					PoseBlendSource[BoneIndex.GetInt()].Rotator().Yaw;
				BlendedRoot.SetRotation(StableRotation.Quaternion());
				Output.Pose[BoneIndex] = BlendedRoot;
				continue;
			}
		}
		FTransform Blended;
		Blended.Blend(
			PoseBlendSource[BoneIndex.GetInt()], Output.Pose[BoneIndex],
			PreservedArmIndices.Contains(BoneIndex.GetInt())
				? (bUseAuthoredArmPoseDuringBlend ? 1.0f : 0.0f)
				: Alpha);
		Output.Pose[BoneIndex] = Blended;
	}
}

void FHumanoidInteractionAnimInstanceProxy::CacheEvaluatedPose(
	const FPoseContext& Output)
{
	LastEvaluatedPose.SetNumUninitialized(Output.Pose.GetNumBones());
	for (const FCompactPoseBoneIndex BoneIndex : Output.Pose.ForEachBoneIndex())
	{
		LastEvaluatedPose[BoneIndex.GetInt()] = Output.Pose[BoneIndex];
		if (bPickupBodyAdaptation && PickupBodySourcePose.Num() == Output.Pose.GetNumBones())
		{
			const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
			const FName Name = Bones.GetReferenceSkeleton().GetBoneName(Bones.MakeMeshPoseIndex(BoneIndex).GetInt());
			if (Name == TEXT("pelvis") || Name == TEXT("spine1")
				|| Name == TEXT("left_collar") || Name == TEXT("right_collar")
				|| Name == TEXT("left_hip") || Name == TEXT("right_hip")
				|| Name == TEXT("left_knee") || Name == TEXT("right_knee")
				|| Name == TEXT("left_ankle") || Name == TEXT("right_ankle"))
				LastEvaluatedPose[BoneIndex.GetInt()] = PickupBodySourcePose[BoneIndex.GetInt()];
		}
	}
}

bool FHumanoidInteractionAnimInstanceProxy::SolveLeg(
	FPoseContext& Output, const FName Hip, const FName Knee,
	const FName Ankle, const FVector& EffectorComponent,
	const FVector& KneePoleComponent, const float Alpha) const
{
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	FBoneReference HipRef(Hip), KneeRef(Knee), AnkleRef(Ankle);
	HipRef.Initialize(Bones);
	KneeRef.Initialize(Bones);
	AnkleRef.Initialize(Bones);
	const FCompactPoseBoneIndex HipIndex = HipRef.GetCompactPoseIndex(Bones);
	const FCompactPoseBoneIndex KneeIndex = KneeRef.GetCompactPoseIndex(Bones);
	const FCompactPoseBoneIndex AnkleIndex = AnkleRef.GetCompactPoseIndex(Bones);
	if (HipIndex == INDEX_NONE || KneeIndex == INDEX_NONE || AnkleIndex == INDEX_NONE)
	{
		return false;
	}

	FCSPose<FCompactPose> CSPose;
	CSPose.InitPose(Output.Pose);
	FTransform HipCS = CSPose.GetComponentSpaceTransform(HipIndex);
	FTransform KneeCS = CSPose.GetComponentSpaceTransform(KneeIndex);
	FTransform AnkleCS = CSPose.GetComponentSpaceTransform(AnkleIndex);
	const FTransform AuthoredHipCS = HipCS;
	const FTransform AuthoredKneeCS = KneeCS;
	const FTransform AuthoredAnkleCS = AnkleCS;
	const FVector Pole = KneePoleComponent.IsNearlyZero()
		? KneeCS.GetLocation() : KneePoleComponent;
	AnimationCore::SolveTwoBoneIK(
		HipCS, KneeCS, AnkleCS, Pole, EffectorComponent,
		false, 1.0f, 1.0f);

	// Keep the authored twist and apply only the swing required to aim each
	// rigid segment. This avoids the upside-down limb solution seen when a
	// mirrored SMPL-X chain is allowed to choose arbitrary axial roll.
	const FVector AuthoredThigh = (AuthoredKneeCS.GetLocation()
		- AuthoredHipCS.GetLocation()).GetSafeNormal();
	const FVector SolvedThigh = (KneeCS.GetLocation()
		- HipCS.GetLocation()).GetSafeNormal();
	if (!AuthoredThigh.IsNearlyZero() && !SolvedThigh.IsNearlyZero())
	{
		HipCS.SetRotation((FQuat::FindBetweenNormals(AuthoredThigh, SolvedThigh)
			* AuthoredHipCS.GetRotation()).GetNormalized());
	}
	const FVector AuthoredShin = (AuthoredAnkleCS.GetLocation()
		- AuthoredKneeCS.GetLocation()).GetSafeNormal();
	const FVector SolvedShin = (AnkleCS.GetLocation()
		- KneeCS.GetLocation()).GetSafeNormal();
	if (!AuthoredShin.IsNearlyZero() && !SolvedShin.IsNearlyZero())
	{
		KneeCS.SetRotation((FQuat::FindBetweenNormals(AuthoredShin, SolvedShin)
			* AuthoredKneeCS.GetRotation()).GetNormalized());
	}
	AnkleCS.SetRotation(AuthoredAnkleCS.GetRotation());

	const FCompactPoseBoneIndex HipParent = Bones.GetParentBoneIndex(HipIndex);
	const FCompactPoseBoneIndex KneeParent = Bones.GetParentBoneIndex(KneeIndex);
	const FCompactPoseBoneIndex AnkleParent = Bones.GetParentBoneIndex(AnkleIndex);
	if (KneeParent == INDEX_NONE || AnkleParent == INDEX_NONE) return false;
	const FTransform ParentCS = HipParent != INDEX_NONE
		? CSPose.GetComponentSpaceTransform(HipParent) : FTransform::Identity;
	const FTransform SolvedHipLocal = HipCS.GetRelativeTransform(ParentCS);
	const FTransform KneeParentInHip = CSPose.GetComponentSpaceTransform(KneeParent).GetRelativeTransform(AuthoredHipCS);
	const FTransform AnkleParentInKnee = CSPose.GetComponentSpaceTransform(AnkleParent).GetRelativeTransform(AuthoredKneeCS);
	const FTransform SolvedKneeLocal = KneeCS.GetRelativeTransform(KneeParentInHip * HipCS);
	const FTransform SolvedAnkleLocal = AnkleCS.GetRelativeTransform(AnkleParentInKnee * KneeCS);
	const float BlendAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	const auto BlendRigid = [&Output, BlendAlpha](
		const FCompactPoseBoneIndex Index, const FTransform& Solved)
	{
		FTransform& Local = Output.Pose[Index];
		Local.SetRotation(FQuat::Slerp(Local.GetRotation(), Solved.GetRotation(),
			BlendAlpha).GetNormalized());
		// The solve measured the evaluated segment lengths. Keep those same
		// offsets and scales when applying its rotations.
	};
	BlendRigid(HipIndex, SolvedHipLocal);
	BlendRigid(KneeIndex, SolvedKneeLocal);
	BlendRigid(AnkleIndex, SolvedAnkleLocal);
	return true;
}

void FHumanoidInteractionAnimInstanceProxy::ApplyGroundedFootLock(
	FPoseContext& Output)
{
	if (!bGroundedFootLockEnabled)
	{
		GroundedKneeDirections[0] = GroundedKneeDirections[1] = FVector::ZeroVector;
		return;
	}
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	const USkeletalMesh* Asset = Bones.GetSkeletalMeshAsset();
	HumanoidRig::FLeg Legs[2];
	FCompactPoseBoneIndex HipIndices[2];
	FCompactPoseBoneIndex KneeIndices[2];
	FCompactPoseBoneIndex AnkleIndices[2];
	const auto Compact = [&Bones](FName Name)
	{
		const int32 Index = Bones.GetReferenceSkeleton().FindBoneIndex(Name);
		return Bones.MakeCompactPoseIndex(FMeshPoseBoneIndex(Index));
	};
	for (int32 Side = 0; Side < 2; ++Side)
	{
		const auto Leg = Asset ? HumanoidRig::ResolveLeg(*Asset, Side == 0)
			: HumanoidRig::ResolveLeg(Bones.GetReferenceSkeleton(), Side == 0);
		if (!Leg.IsValid()) return;
		Legs[Side] = Leg;
		HipIndices[Side] = Compact(Leg.Hip);
		KneeIndices[Side] = Compact(Leg.Knee);
		AnkleIndices[Side] = Compact(Leg.Ankle);
		if (HipIndices[Side] == INDEX_NONE || KneeIndices[Side] == INDEX_NONE
			|| AnkleIndices[Side] == INDEX_NONE)
		{
			return;
		}
	}
	FBoneReference PelvisRef(TEXT("pelvis"));
	PelvisRef.Initialize(Bones);
	const FCompactPoseBoneIndex PelvisIndex =
		PelvisRef.GetCompactPoseIndex(Bones);
	if (PelvisIndex == INDEX_NONE)
	{
		return;
	}

	const FVector TargetsComponent[2] = {
		GroundedFootComponentWorld.InverseTransformPosition(
			GroundedFootAnchorsWorld[0]),
		GroundedFootComponentWorld.InverseTransformPosition(
			GroundedFootAnchorsWorld[1])};
	FCSPose<FCompactPose> AuthoredPose;
	AuthoredPose.InitPose(Output.Pose);
	FVector PelvisCorrection = FVector::ZeroVector;
	float MaxPelvisCorrectionCm = 20.0f;
	if (GroundedPelvisTargetAlpha > 0.0f && !GroundedPelvisTargetWorld.ContainsNaN())
	{
		const FVector Pelvis = AuthoredPose.GetComponentSpaceTransform(PelvisIndex).GetLocation();
		FVector TargetWorld = GroundedPelvisTargetWorld;
		if (!bMatchGroundedPelvisHeight)
		{
			TargetWorld.Z = GroundedFootComponentWorld.TransformPosition(Pelvis).Z;
		}
		PelvisCorrection = (GroundedFootComponentWorld.InverseTransformPosition(TargetWorld) - Pelvis)
			* GroundedPelvisTargetAlpha;
		const FVector Hip = AuthoredPose.GetComponentSpaceTransform(HipIndices[0]).GetLocation();
		const FVector Knee = AuthoredPose.GetComponentSpaceTransform(KneeIndices[0]).GetLocation();
		const FVector Ankle = AuthoredPose.GetComponentSpaceTransform(AnkleIndices[0]).GetLocation();
		MaxPelvisCorrectionCm = FMath::Max(MaxPelvisCorrectionCm,
			0.65f * float(FVector::Dist(Hip, Knee) + FVector::Dist(Knee, Ankle)));
	}
	// A place clip can translate its pelvis farther than one planted leg can
	// reach, especially after a route ends at a different heading. Move the
	// complete authored body by the smallest iterative correction that places
	// both anchors inside their real two-bone reach spheres. This preserves every
	// authored rotation and avoids stretching or selecting a different IK branch.
	for (int32 Iteration = 0; Iteration < 4; ++Iteration)
	{
		bool bAdjusted = false;
		for (int32 Side = 0; Side < 2; ++Side)
		{
			const FVector Hip = AuthoredPose.GetComponentSpaceTransform(
				HipIndices[Side]).GetLocation();
			const FVector Knee = AuthoredPose.GetComponentSpaceTransform(
				KneeIndices[Side]).GetLocation();
			const FVector Ankle = AuthoredPose.GetComponentSpaceTransform(
				AnkleIndices[Side]).GetLocation();
			const float Reach = FMath::Max(0.0f,
				FVector::Distance(Hip, Knee) + FVector::Distance(Knee, Ankle) - 0.1f);
			const FVector HipToTarget =
				TargetsComponent[Side] - (Hip + PelvisCorrection);
			const float Distance = HipToTarget.Size();
			if (Distance > Reach && Distance > KINDA_SMALL_NUMBER)
			{
				PelvisCorrection += HipToTarget / Distance * (Distance - Reach);
				bAdjusted = true;
			}
		}
		if (!bAdjusted)
		{
			break;
		}
	}
	PelvisCorrection = PelvisCorrection.GetClampedToMaxSize(MaxPelvisCorrectionCm);
	if (!PelvisCorrection.IsNearlyZero())
	{
		const FCompactPoseBoneIndex PelvisParent =
			Bones.GetParentBoneIndex(PelvisIndex);
		const FTransform ParentComponent = PelvisParent != INDEX_NONE
			? AuthoredPose.GetComponentSpaceTransform(PelvisParent)
			: FTransform::Identity;
		Output.Pose[PelvisIndex].AddToTranslation(
			ParentComponent.InverseTransformVector(PelvisCorrection));
	}

	// Solve only the two leg chains after the shared reach correction. SolveLeg
	// preserves authored ankle rotations, so each foot can still pivot in place.
	for (int32 FootIndex = 0; FootIndex < 2; ++FootIndex)
	{
		FCSPose<FCompactPose> CorrectedPose;
		CorrectedPose.InitPose(Output.Pose);
		const FVector Hip = CorrectedPose.GetComponentSpaceTransform(HipIndices[FootIndex]).GetLocation();
		const FVector Knee = CorrectedPose.GetComponentSpaceTransform(KneeIndices[FootIndex]).GetLocation();
		const FVector Ankle = CorrectedPose.GetComponentSpaceTransform(AnkleIndices[FootIndex]).GetLocation();
		const FVector AuthoredAxis = (Ankle - Hip).GetSafeNormal();
		const FVector Bend = FVector::VectorPlaneProject(Knee - Hip, AuthoredAxis);
		FVector& Direction = GroundedKneeDirections[FootIndex];
		if (Bend.SizeSquared() > 1.0)
		{
			const FVector Candidate = Bend.GetSafeNormal();
			if (Direction.IsNearlyZero())
				Direction = Candidate;
			else if (FVector::DotProduct(Direction, Candidate) > 0.0)
				Direction = FMath::Lerp(Direction, Candidate, 0.35).GetSafeNormal();
		}
		const FVector Pole = Direction.IsNearlyZero() ? Knee : Hip + Direction * 30.0;
		const auto& Leg = Legs[FootIndex];
		SolveLeg(Output, Leg.Hip, Leg.Knee, Leg.Ankle, TargetsComponent[FootIndex], Pole, 1.0f);
	}
}

void FHumanoidInteractionAnimInstanceProxy::ConstrainRealBoneLengths(
	FPoseContext& Output) const
{
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	const auto PlacementIndices = ResolvePlacementChain(Bones);
	for (const FCompactPoseBoneIndex BoneIndex : Output.Pose.ForEachBoneIndex())
	{
		FTransform& Local = Output.Pose[BoneIndex];
		const FTransform& Reference = Bones.GetRefPoseTransform(BoneIndex);
		// Scale on any ancestor changes all physical segment lengths. Carry may
		// translate/rotate its structural roots, but never scales the body.
		Local.SetScale3D(Reference.GetScale3D());
		if (Bones.GetParentBoneIndex(BoneIndex) == INDEX_NONE || PlacementIndices.Contains(BoneIndex))
		{
			// The placement chain carries root motion and shared support corrections.
			continue;
		}
		Local.SetTranslation(Reference.GetTranslation());
	}
}

void FHumanoidInteractionAnimInstanceProxy::ApplyDoorTorsoLean(
	FPoseContext& Output) const
{
	if (FMath::Abs(DoorTorsoLeanDegrees) <= KINDA_SMALL_NUMBER
		&& FMath::Abs(DoorTorsoSideLeanDegrees) <= KINDA_SMALL_NUMBER) return;
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	// Spread a small forward flexion through the three SMPL-X spine links. A
	// yaw twist mostly slides a cross-body shoulder sideways, leaving its elbow
	// inside the ribcage. Flexing about the component right axis advances the
	// shoulder girdle toward the handle while the pelvis and feet stay planted.
	const struct { const TCHAR* Name; float Weight; } SpineBones[] = {
		{TEXT("spine1"), 0.20f}, {TEXT("spine2"), 0.35f},
		{TEXT("spine3"), 0.45f}};
	for (const auto& Spine : SpineBones)
	{
		FBoneReference Ref(FName(Spine.Name));
		Ref.Initialize(Bones);
		const FCompactPoseBoneIndex Index = Ref.GetCompactPoseIndex(Bones);
		if (Index == INDEX_NONE) continue;
		FTransform& Local = Output.Pose[Index];
		const FQuat Twist(FVector::RightVector,
			FMath::DegreesToRadians(DoorTorsoLeanDegrees * Spine.Weight));
		const FQuat SideTwist(FVector::ForwardVector,
			FMath::DegreesToRadians(DoorTorsoSideLeanDegrees * Spine.Weight));
		Local.SetRotation((SideTwist * Twist * Local.GetRotation()).GetNormalized());
	}
}

namespace
{
bool ReadPushGeometry(const FPoseContext& Output, const FVector& LeftTarget,
    const FVector& RightTarget, const FVector& Forward, PushPosture::FGeometry& G)
{
    const FBoneContainer& Bones=Output.Pose.GetBoneContainer();
    FCSPose<FCompactPose> Pose; Pose.InitPose(Output.Pose);
    const auto Read=[&](const FName Name,FVector& Point)
    {
        FBoneReference Ref(Name);Ref.Initialize(Bones);
        const FCompactPoseBoneIndex Index=Ref.GetCompactPoseIndex(Bones);
        if(Index==INDEX_NONE)return false;
        Point=Pose.GetComponentSpaceTransform(Index).GetLocation();return true;
    };
    if(!Read(TEXT("pelvis"),G.Pelvis)||!Read(TEXT("spine1"),G.Pivot)||!Read(TEXT("head"),G.Head))return false;
    G.Forward=Forward.GetSafeNormal2D();if(G.Forward.IsNearlyZero())return false;
    G.Target[0]=LeftTarget;G.Target[1]=RightTarget;
    for(int32 Side=0;Side<2;++Side)
    {
        const TCHAR* Prefix=Side==0 ? TEXT("left") : TEXT("right");
        const TCHAR* Names[]={TEXT("shoulder"),TEXT("elbow"),TEXT("wrist"),TEXT("hip"),TEXT("knee"),TEXT("ankle")};
        FVector* Points[]={&G.Shoulder[Side],&G.Elbow[Side],&G.Wrist[Side],&G.Hip[Side],&G.Knee[Side],&G.Ankle[Side]};
        for(int32 I=0;I<6;++I)
            if(!Read(FName(*FString::Printf(TEXT("%s_%s"),Prefix,Names[I])),*Points[I]))return false;
    }
    return true;
}
}

void FHumanoidInteractionAnimInstanceProxy::ApplyPushEntryClearance(FPoseContext& Output)
{
    if(!bAdaptivePushPosture || !bTargetsValid)return;
    // The final contact solve is already clear. Check the ACTUALLY blended arm
    // while raising the hands; quaternion interpolation can cross the abdomen.
    if(IKAlpha>=1.f-UE_KINDA_SMALL_NUMBER
        && PushEntryClearanceAngles[0]<=.01f && PushEntryClearanceAngles[1]<=.01f)return;
    PushPosture::FGeometry G;
    if(!ReadPushGeometry(Output,LeftTargetComponent,RightTargetComponent,
        LeftPalmDirectionComponent+RightPalmDirectionComponent,G))return;
    const FBoneContainer& Bones=Output.Pose.GetBoneContainer();
    FCSPose<FCompactPose> Pose;Pose.InitPose(Output.Pose);
    const FVector Chest=(G.Shoulder[0]+G.Shoulder[1])*.5;
    const float TorsoRadius=FMath::Clamp(float(FVector::Distance(G.Shoulder[0],G.Shoulder[1])*.37),10.f,15.f);
    for(int32 Side=0;Side<2;++Side)
    {
        const TCHAR* Prefix=Side==0 ? TEXT("left") : TEXT("right");
        FBoneReference ShoulderRef(FName(*FString::Printf(TEXT("%s_shoulder"),Prefix)));
        ShoulderRef.Initialize(Bones);
        const FCompactPoseBoneIndex Shoulder=ShoulderRef.GetCompactPoseIndex(Bones);
        if(Shoulder==INDEX_NONE)continue;
        FVector Hand=FVector::ZeroVector;int32 Knuckles=0;
        for(const TCHAR* Finger : {TEXT("index1"),TEXT("middle1"),TEXT("ring1"),TEXT("pinky1")})
        {
            FBoneReference Ref(FName(*FString::Printf(TEXT("%s_%s"),Prefix,Finger)));Ref.Initialize(Bones);
            const FCompactPoseBoneIndex I=Ref.GetCompactPoseIndex(Bones);
            if(I!=INDEX_NONE){Hand+=Pose.GetComponentSpaceTransform(I).GetLocation();++Knuckles;}
        }
        Hand=Knuckles>0 ? Hand/Knuckles : G.Wrist[Side];
        const FVector S=G.Shoulder[Side];
        const FVector Out=(S-G.Shoulder[1-Side]).GetSafeNormal();
        const FVector Axis=FVector::CrossProduct(-FVector::UpVector,Out).GetSafeNormal();
        if(Axis.IsNearlyZero())continue;
        const auto Clearance=[&](float Degrees)
        {
            const FQuat Q(Axis,FMath::DegreesToRadians(Degrees));
            const FVector P[]={S,S+Q.RotateVector(G.Elbow[Side]-S),
                S+Q.RotateVector(G.Wrist[Side]-S),S+Q.RotateVector(Hand-S)};
            float Gap=1000.f;
            for(int32 Segment=0;Segment<3;++Segment)
            for(int32 Sample=Segment==0 ? 3 : 0;Sample<=12;++Sample)
            {
                const FVector V=FMath::Lerp(P[Segment],P[Segment+1],Sample/12.f);
                Gap=FMath::Min(Gap,PushPosture::PointSegment(V,G.Pelvis,Chest)-TorsoRadius-3.2f);
                for(int32 Leg=0;Leg<2;++Leg)
                    Gap=FMath::Min(Gap,PushPosture::PointSegment(V,G.Hip[Leg],G.Knee[Leg])-10.f);
            }
            return Gap;
        };
        // Extra skin clearance while the arm passes the waist. Return to the
        // original contact margin smoothly so the planted push pose is unchanged.
        const float ContactBlend=FMath::SmoothStep(.70f,1.f,IKAlpha);
        const float Margin=FMath::Lerp(2.5f,.75f,ContactBlend);
        float Required=0.f;
        const float Before=Clearance(0.f);
        if(IKAlpha<1.f-UE_KINDA_SMALL_NUMBER && Before<Margin)
        {
            float Low=0.f,High=0.f,BestGap=Before;
            for(float Angle=5.f;Angle<=45.f;Angle+=5.f)
            {
                const float Gap=Clearance(Angle);
                if(Gap>BestGap){BestGap=Gap;Required=Angle;}
                if(Gap>=Margin){High=Angle;Low=Angle-5.f;break;}
            }
            if(High>0.f)
            {
                for(int32 I=0;I<9;++I)
                {
                    const float Mid=(Low+High)*.5f;
                    if(Clearance(Mid)>=Margin)High=Mid;else Low=Mid;
                }
                Required=High;
            }
        }
        if(PushEntryClearanceSerial!=PoleUpdateSerial)
        {
            // Allow the minimum clearance immediately, but release it over a
            // short arc instead of dropping a several-degree correction in one frame.
            PushEntryClearanceAngles[Side]=FMath::Max(Required,
                PushEntryClearanceAngles[Side]-180.f*PoleDeltaSeconds);
            if(Required>.01f)
                UE_LOG(LogTemp,Display,TEXT("[PushEntryClearance] side=%d alpha=%.3f angle=%.3f before=%.3f after=%.3f"),
                    Side,IKAlpha,PushEntryClearanceAngles[Side],Before,Clearance(PushEntryClearanceAngles[Side]));
        }
        const FQuat Swing(Axis,FMath::DegreesToRadians(PushEntryClearanceAngles[Side]));
        const FCompactPoseBoneIndex Parent=Bones.GetParentBoneIndex(Shoulder);
        const FQuat ParentQ=Parent!=INDEX_NONE ? Pose.GetComponentSpaceTransform(Parent).GetRotation() : FQuat::Identity;
        Output.Pose[Shoulder].SetRotation((ParentQ.Inverse()*Swing*
            Pose.GetComponentSpaceTransform(Shoulder).GetRotation()).GetNormalized());
    }
    PushEntryClearanceSerial=PoleUpdateSerial;
}


void FHumanoidInteractionAnimInstanceProxy::ApplyPushHeadClearance(FPoseContext& Output)
{
    // A high box does not enable the low-contact hinge, but the authored push
    // itself still leans forward. Check the evaluated head independently of
    // that hinge. Only Push supplies obstacle bounds; Pull/Carry are untouched.
    if (!bTargetsValid || IKAlpha <= KINDA_SMALL_NUMBER || PushObstacleExtent.IsNearlyZero())
    {
        PushHeadClearanceAngle = 0.f;
        return;
    }
    const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
    const auto IndexOf = [&Bones](const TCHAR* Name)
    {
        FBoneReference Ref(Name); Ref.Initialize(Bones);
        return Ref.GetCompactPoseIndex(Bones);
    };
    const FCompactPoseBoneIndex Spine = IndexOf(TEXT("spine1"));
    const FCompactPoseBoneIndex Head = IndexOf(TEXT("head"));
    const FCompactPoseBoneIndex LeftEye = IndexOf(TEXT("left_eye_smplhf"));
    const FCompactPoseBoneIndex RightEye = IndexOf(TEXT("right_eye_smplhf"));
    if (Spine == INDEX_NONE || Head == INDEX_NONE) return;
    FCSPose<FCompactPose> Pose; Pose.InitPose(Output.Pose);
    const FVector Pivot = Pose.GetComponentSpaceTransform(Spine).GetLocation();
    const FVector HeadPoint = Pose.GetComponentSpaceTransform(Head).GetLocation();
    const bool bEyes = LeftEye != INDEX_NONE && RightEye != INDEX_NONE;
    const FVector EyePoint = bEyes ? .5 * (Pose.GetComponentSpaceTransform(LeftEye).GetLocation()
        + Pose.GetComponentSpaceTransform(RightEye).GetLocation()) : HeadPoint;
    const FVector Forward = (LeftPalmDirectionComponent + RightPalmDirectionComponent).GetSafeNormal2D();
    const FVector Axis = FVector::CrossProduct(Forward, FVector::UpVector).GetSafeNormal();
    if (Axis.IsNearlyZero()) return;
    const auto DistanceToBox = [&](const FVector& Point)
    {
        const FVector D = PushObstacleToComponent.InverseTransformPosition(Point).GetAbs() - PushObstacleExtent;
        const FVector Outside(FMath::Max(D.X,0.0),FMath::Max(D.Y,0.0),FMath::Max(D.Z,0.0));
        return float(Outside.Size() + FMath::Min(FMath::Max3(D.X,D.Y,D.Z),0.0));
    };
    const auto Gap = [&](float Angle)
    {
        const FQuat Q(Axis,FMath::DegreesToRadians(Angle));
        const float HeadGap = DistanceToBox(Pivot + Q.RotateVector(HeadPoint-Pivot)) - 10.f;
        // The actual eye midpoint also protects the near plane and the face.
        const float EyeGap = bEyes ? DistanceToBox(Pivot + Q.RotateVector(EyePoint-Pivot))-2.f : HeadGap;
        return FMath::Min(HeadGap,EyeGap);
    };
    constexpr float Margin = 2.5f;
    float Required = 0.f;
    if (Gap(0.f) < Margin)
    {
        float Best = Gap(0.f);
        for (float Angle=1.f; Angle<=18.f; Angle+=1.f)
        {
            const float Candidate = Gap(Angle);
            if (Candidate>Best) { Best=Candidate; Required=Angle; }
            if (Candidate>=Margin)
            {
                float Low=Angle-1.f,High=Angle;
                for (int32 I=0;I<12;++I)
                {
                    const float Mid=(Low+High)*.5f;
                    if (Gap(Mid)>=Margin) High=Mid; else Low=Mid;
                }
                Required=High;
                break;
            }
        }
    }
    if (PushHeadClearanceSerial!=PoleUpdateSerial)
    {
        // Minimum collision correction on approach; gradual release avoids
        // snapping when the authored gait starts moving the head away again.
        PushHeadClearanceAngle=FMath::Max(Required,PushHeadClearanceAngle-30.f*PoleDeltaSeconds);
        PushHeadClearanceSerial=PoleUpdateSerial;
        if (PoleUpdateSerial%10==0 && PushHeadClearanceAngle>.01f)
            UE_LOG(LogTemp,Display,TEXT("[PushHeadClearance] angle=%.3f before=%.3f after=%.3f"),
                PushHeadClearanceAngle,Gap(0.f),Gap(PushHeadClearanceAngle));
    }
    if (PushHeadClearanceAngle<=KINDA_SMALL_NUMBER) return;
    const FCompactPoseBoneIndex Parent = Bones.GetParentBoneIndex(Spine);
    const FQuat ParentQ = Parent != INDEX_NONE ? Pose.GetComponentSpaceTransform(Parent).GetRotation() : FQuat::Identity;
    const FQuat Correction(Axis,FMath::DegreesToRadians(PushHeadClearanceAngle));
    // Rotate only; keep local offsets and scale. Arm IK runs afterwards so the
    // palms retain their contact targets. No camera relocation or clip edits.
    Output.Pose[Spine].SetRotation((ParentQ.Inverse()*Correction*
        Pose.GetComponentSpaceTransform(Spine).GetRotation()).GetNormalized());
}

// Pull uses its own reach planner. Grip frames and bone offsets are immutable;
// only a bounded spine hinge and grounded pelvis lowering supply missing reach.
void FHumanoidInteractionAnimInstanceProxy::UpdatePullPosture(FPoseContext& Output)
{
    if(!bAdaptivePullPosture)return;
    BodyLoweringCm=0.f;
    if(!bTargetsValid || IKAlpha<=KINDA_SMALL_NUMBER)return;
    PushPosture::FGeometry G;
    if(!ReadPushGeometry(Output,LeftTargetComponent,RightTargetComponent,
        FVector::ForwardVector,G))return;
    G.BoxToComponent=PullObstacleToComponent;G.BoxExtent=PullObstacleExtent;
    // Use target direction: pull palm normals need not point toward the object.
    G.Forward=((G.Target[0]+G.Target[1]-G.Shoulder[0]-G.Shoulder[1])*.5).GetSafeNormal2D();
    if(G.Forward.IsNearlyZero())return;
    if(PullPostureSerial!=PoleUpdateSerial)
    {
        FVector Best=FVector::ZeroVector;
        double BestCost=1.e30;
        const auto Consider=[&](double Lean,double Drop)
        {
            Lean=FMath::Clamp(Lean,0.0,18.0);Drop=FMath::Clamp(Drop,0.0,20.0);
            const PushPosture::FBody B{float(Lean),float(Drop),0.f};
            if(PushPosture::HeadClearance(G,B)<3.f)return;
            double Cost=.04*Lean*Lean+.16*Drop*Drop;
            for(int32 Side=0;Side<2;++Side)
            {
                const double Reach=FVector::Distance(G.Shoulder[Side],G.Elbow[Side])
                    +FVector::Distance(G.Elbow[Side],G.Wrist[Side])-1.0;
                const double Gap=FMath::Max(0.0,FVector::Distance(
                    PushPosture::UpperPoint(G,B,G.Shoulder[Side]),G.Target[Side])-Reach);
                Cost+=400.0*Gap*Gap;
                const double LegLength=FVector::Distance(G.Hip[Side],G.Knee[Side])+FVector::Distance(G.Knee[Side],G.Ankle[Side]);
                if(FVector::Distance(G.Hip[Side]-FVector::UpVector*Drop,G.Ankle[Side])>LegLength+.01)return;
            }
            if(Cost<BestCost){BestCost=Cost;Best=FVector(Lean,Drop,0);}
        };
        for(double Lean=0;Lean<=18;Lean+=3)
            for(double Drop=0;Drop<=20;Drop+=2)Consider(Lean,Drop);
        for(double Step : {1.0,.25})
        {
            const FVector Center=Best;
            for(double X : {-Step,0.0,Step})
                for(double Y : {-Step,0.0,Step})Consider(Center.X+X,Center.Y+Y);
        }
        const FVector Goal=Best*IKAlpha;
        const double Dt=FMath::Clamp(double(PoleDeltaSeconds),0.0,.1),Omega=12.0;
        const double Decay=FMath::Exp(-Omega*Dt);
        const FVector Offset=PullBodySettings-Goal,C=PullBodyVelocity+Omega*Offset;
        PullBodySettings=Goal+(Offset+C*Dt)*Decay;
        PullBodyVelocity=(PullBodyVelocity-Omega*C*Dt)*Decay;
        PullPostureSerial=PoleUpdateSerial;
        if(PoleUpdateSerial%15==0)UE_LOG(LogTemp,Display,TEXT("[PullPosture] lean=%.3f drop=%.3f head=%.3f"),
            PullBodySettings.X,PullBodySettings.Y,PushPosture::HeadClearance(G,{float(PullBodySettings.X),float(PullBodySettings.Y),0}));
    }
    BodyLoweringCm=PullBodySettings.Y;
    const FBoneContainer& Bones=Output.Pose.GetBoneContainer();
    FBoneReference Ref(TEXT("spine1"));Ref.Initialize(Bones);
    const FCompactPoseBoneIndex Spine=Ref.GetCompactPoseIndex(Bones);
    if(Spine==INDEX_NONE)return;
    FCSPose<FCompactPose> Pose;Pose.InitPose(Output.Pose);
    const FCompactPoseBoneIndex Parent=Bones.GetParentBoneIndex(Spine);
    const FQuat ParentQ=Parent!=INDEX_NONE ? Pose.GetComponentSpaceTransform(Parent).GetRotation() : FQuat::Identity;
    const FQuat Tilt=PushPosture::Rotation(G,{float(PullBodySettings.X),0,0});
    Output.Pose[Spine].SetRotation((ParentQ.Inverse()*Tilt*Pose.GetComponentSpaceTransform(Spine).GetRotation()).GetNormalized());
}

void FHumanoidInteractionAnimInstanceProxy::UpdatePushPosture(FPoseContext& Output)
{
    if(!bAdaptivePushPosture)return;
    BodyLoweringCm=0.0f;PushBodyTranslation=FVector::ZeroVector;
    if(!bTargetsValid || IKAlpha<=KINDA_SMALL_NUMBER)return;
    PushPosture::FGeometry G;
    if(!ReadPushGeometry(Output,LeftTargetComponent,RightTargetComponent,
        LeftPalmDirectionComponent+RightPalmDirectionComponent,G))return;
    G.BoxToComponent=PushObstacleToComponent;G.BoxExtent=PushObstacleExtent;
    if(PushPostureSerial!=PoleUpdateSerial)
    {
        const PushPosture::FBody Previous{float(PushBodyGoal.X),float(PushBodyGoal.Y),float(PushBodyGoal.Z)};
        const PushPosture::FBody Best=PushPosture::Plan(G,Previous);
        PushBodyGoal=FVector(Best.Lean,Best.Drop,Best.Back);
        const FVector Goal=PushBodyGoal*IKAlpha;
        // Critically damped compensation: continuous position AND velocity,
        // instead of snapping between fixed-rate ramps each time a seed wins.
        const double Dt=FMath::Clamp(double(PoleDeltaSeconds),0.0,.1);
        constexpr double Omega=14.0;
        const double Decay=FMath::Exp(-Omega*Dt);
        const FVector Offset=PushBodySettings-Goal;
        const FVector C=PushBodyVelocity+Omega*Offset;
        PushBodySettings=Goal+(Offset+C*Dt)*Decay;
        PushBodyVelocity=(PushBodyVelocity-Omega*C*Dt)*Decay;
        PushBodySettings.X=FMath::Clamp(PushBodySettings.X,0.0,25.0);
        PushBodySettings.Y=FMath::Clamp(PushBodySettings.Y,0.0,8.0);
        PushBodySettings.Z=FMath::Clamp(PushBodySettings.Z,0.0,8.0);
        // Project only to the actual clearance boundary. Repeated *=0.8 cuts
        // made the head jump up, then the next frame's planner bent it back.
        const auto GapAt=[&](double Scale)
        {
            return PushPosture::HeadClearance(G,{float(PushBodySettings.X*Scale),
                float(PushBodySettings.Y*Scale),float(PushBodySettings.Z)});
        };
        if(GapAt(1.0)<2.5f && GapAt(0.0)>=2.5f)
        {
            double Safe=0.0,Unsafe=1.0;
            for(int32 I=0;I<14;++I)
            {
                const double Mid=(Safe+Unsafe)*.5;
                if(GapAt(Mid)>=2.5f)Safe=Mid;else Unsafe=Mid;
            }
            PushBodySettings.X*=Safe;PushBodySettings.Y*=Safe;
            PushBodyVelocity.X=FMath::Min(PushBodyVelocity.X,0.0);
            PushBodyVelocity.Y=FMath::Min(PushBodyVelocity.Y,0.0);
        }
        PushPostureSerial=PoleUpdateSerial;
        if(PoleUpdateSerial%10==0) UE_LOG(LogTemp,Display,TEXT("[PushPosture] serial=%llu lean=%.3f drop=%.3f back=%.3f goal=(%.3f,%.3f,%.3f) head=%.3f alpha=%.3f"),
            PoleUpdateSerial,PushBodySettings.X,PushBodySettings.Y,PushBodySettings.Z,
            PushBodyGoal.X,PushBodyGoal.Y,PushBodyGoal.Z,GapAt(1.0),IKAlpha);
    }
    BodyLoweringCm=PushBodySettings.Y;
    PushBodyTranslation=-G.Forward*PushBodySettings.Z;
    // Hinge above the pelvis; legs are subsequently solved to their original
    // ankle anchors. Do not rotate the wrists away from the contact frame.
    const FBoneContainer& Bones=Output.Pose.GetBoneContainer();
    FBoneReference SpineRef(TEXT("spine1"));SpineRef.Initialize(Bones);
    const FCompactPoseBoneIndex Spine=SpineRef.GetCompactPoseIndex(Bones);
    FCSPose<FCompactPose> Pose;Pose.InitPose(Output.Pose);
    const FCompactPoseBoneIndex Parent=Bones.GetParentBoneIndex(Spine);
    const FQuat ParentQ=Parent!=INDEX_NONE ? Pose.GetComponentSpaceTransform(Parent).GetRotation() : FQuat::Identity;
    const FQuat Tilt=PushPosture::Rotation(G,{float(PushBodySettings.X),0,0});
    Output.Pose[Spine].SetRotation((ParentQ.Inverse()*Tilt*Pose.GetComponentSpaceTransform(Spine).GetRotation()).GetNormalized());
}

void FHumanoidInteractionAnimInstanceProxy::ApplyGroundedBodyLowering(
	FPoseContext& Output) const
{
	AppliedCarryBodyOffset = FVector::ZeroVector;
	if (FMath::Abs(BodyLoweringCm) <= KINDA_SMALL_NUMBER && !bAdaptiveCarryBody
		&& (!bAdaptivePushPosture || PushBodyTranslation.IsNearlyZero())) return;
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	FBoneReference PelvisRef(ResolveInteractionBoneName(Bones, TEXT("pelvis")));
	PelvisRef.Initialize(Bones);
	const FCompactPoseBoneIndex PelvisIndex = PelvisRef.GetCompactPoseIndex(Bones);
	if (PelvisIndex == INDEX_NONE) return;
	struct FLegIndices
	{
		FCompactPoseBoneIndex Hip;
		FCompactPoseBoneIndex Knee;
		FCompactPoseBoneIndex Ankle;
	};
	FLegIndices Legs[2];
	for (int32 Side = 0; Side < 2; ++Side)
	{
		const USkeletalMesh* Asset = Bones.GetSkeletalMeshAsset();
		const auto Leg = Asset ? HumanoidRig::ResolveLeg(*Asset, Side == 0)
			: HumanoidRig::ResolveLeg(Bones.GetReferenceSkeleton(), Side == 0);
		if (!Leg.IsValid()) return;
		const auto Compact = [&](FName Name)
		{
			// The semantic binding has already been resolved against this mesh.
			const int32 Bone = Bones.GetReferenceSkeleton().FindBoneIndex(Name);
			return Bones.MakeCompactPoseIndex(FMeshPoseBoneIndex(Bone));
		};
		Legs[Side] = {Compact(Leg.Hip), Compact(Leg.Knee), Compact(Leg.Ankle)};
		if (Legs[Side].Hip == INDEX_NONE || Legs[Side].Knee == INDEX_NONE
			|| Legs[Side].Ankle == INDEX_NONE) return;
	}

    FBoneReference SpineRef(TEXT("spine1")); SpineRef.Initialize(Bones);
    const FCompactPoseBoneIndex Spine=SpineRef.GetCompactPoseIndex(Bones);
    if (Spine!=INDEX_NONE && bBottomSurfaceEnabled)
    {
        FCSPose<FCompactPose> BeforeLean; BeforeLean.InitPose(Output.Pose);
        const FTransform SpineCS=BeforeLean.GetComponentSpaceTransform(Spine);
        float Excess=0.0f;
        for(const TCHAR* Side : {TEXT("left"), TEXT("right")})
        {
            FCompactPoseBoneIndex Arm[3];
            const TCHAR* Joints[3]={TEXT("shoulder"),TEXT("elbow"),TEXT("wrist")};
            bool Valid=true;
            for(int32 I=0;I<3;++I)
            {
                FBoneReference Ref(FName(*FString::Printf(TEXT("%s_%s"),Side,Joints[I]))); Ref.Initialize(Bones);
                Arm[I]=Ref.GetCompactPoseIndex(Bones); Valid &= Arm[I]!=INDEX_NONE;
            }
            if(!Valid) continue;
            const FVector A=BeforeLean.GetComponentSpaceTransform(Arm[0]).GetLocation();
            const FVector B=BeforeLean.GetComponentSpaceTransform(Arm[1]).GetLocation();
            const FVector C=BeforeLean.GetComponentSpaceTransform(Arm[2]).GetLocation();
            const FVector Target=FCString::Strcmp(Side,TEXT("left"))==0 ? LeftTargetComponent : RightTargetComponent;
            const float Span=FVector::Distance(A,B)+FVector::Distance(B,C)-2.0f;
            Excess=FMath::Max(Excess,float(FVector::Distance(A-FVector::UpVector*BodyLoweringCm,Target))-Span);
        }
        const float Desired=bPickupBodyAdaptation && bTargetsValid
            ? FMath::DegreesToRadians(FMath::Clamp(Excess*0.8f,0.0f,12.0f))*FMath::Clamp(IKAlpha,0.0f,1.0f) : 0.0f;
        if(BodyUpdateSerial!=PoleUpdateSerial)
            SmoothedPickupLean+=FMath::Clamp(Desired-SmoothedPickupLean,
                -FMath::DegreesToRadians(40.0f)*PoleDeltaSeconds,FMath::DegreesToRadians(40.0f)*PoleDeltaSeconds);
        const FVector Forward=((LeftTargetComponent+RightTargetComponent)*0.5f-SpineCS.GetLocation()).GetSafeNormal2D();
        const FVector Axis=FVector::CrossProduct(FVector::UpVector,Forward).GetSafeNormal();
        if(!Axis.IsNearlyZero() && SmoothedPickupLean>KINDA_SMALL_NUMBER)
        {
            const FCompactPoseBoneIndex Parent=Bones.GetParentBoneIndex(Spine);
            const FQuat ParentQ=Parent!=INDEX_NONE ? BeforeLean.GetComponentSpaceTransform(Parent).GetRotation() : FQuat::Identity;
            Output.Pose[Spine].SetRotation((ParentQ.Inverse()*FQuat(Axis,SmoothedPickupLean)*SpineCS.GetRotation()).GetNormalized());
        }
    }
    else SmoothedPickupLean=0.0f;

	FCSPose<FCompactPose> OriginalPose;
	OriginalPose.InitPose(Output.Pose);
	const FVector AnkleAnchors[2] = {
		OriginalPose.GetComponentSpaceTransform(Legs[0].Ankle).GetLocation(),
		OriginalPose.GetComponentSpaceTransform(Legs[1].Ankle).GetLocation()};
	FVector StableKneeForward = FVector::CrossProduct(
		OriginalPose.GetComponentSpaceTransform(Legs[1].Hip).GetLocation()
			- OriginalPose.GetComponentSpaceTransform(Legs[0].Hip).GetLocation(),
		FVector::UpVector).GetSafeNormal2D();
	if (bTargetsValid && !StableKneeForward.IsNearlyZero())
	{
		const FVector TargetForward = (0.5f * (LeftTargetComponent
			+ RightTargetComponent)
			- OriginalPose.GetComponentSpaceTransform(PelvisIndex).GetLocation())
			.GetSafeNormal2D();
		if (!TargetForward.IsNearlyZero()
			&& FVector::DotProduct(StableKneeForward, TargetForward) < 0.0f)
		{
			StableKneeForward *= -1.0f;
		}
	}
	// A two-bone solver has two mathematical solutions and becomes unstable as
	// hip and ankle approach each other. Keep a physically useful minimum span,
	// equivalent to 125 degrees of knee flexion, before solving either leg.
	const auto ConstrainPelvisToLegFlexion = [&](FVector& Delta)
	{
		constexpr float MaxKneeFlexionRadians = 125.0f * PI / 180.0f;
		for (int32 Iteration = 0; Iteration < 3; ++Iteration)
		{
			for (int32 Side = 0; Side < 2; ++Side)
			{
				const FVector Hip = OriginalPose.GetComponentSpaceTransform(
					Legs[Side].Hip).GetLocation();
				const FVector Knee = OriginalPose.GetComponentSpaceTransform(
					Legs[Side].Knee).GetLocation();
				const float UpperLength = FVector::Distance(Hip, Knee);
				const float LowerLength = FVector::Distance(
					Knee, AnkleAnchors[Side]);
				const float MinimumSpan = FMath::Sqrt(FMath::Max(0.0f,
					FMath::Square(UpperLength) + FMath::Square(LowerLength)
					+ 2.0f * UpperLength * LowerLength
						* FMath::Cos(MaxKneeFlexionRadians)));
				const FVector HipFromAnkle = Hip + Delta - AnkleAnchors[Side];
				const float Span = HipFromAnkle.Size();
				if (Span < MinimumSpan && Span > KINDA_SMALL_NUMBER)
				{
					Delta += HipFromAnkle / Span * (MinimumSpan - Span);
				}
			}
		}
	};
	FVector BodyDelta = -FVector::UpVector * BodyLoweringCm;
	if (bAdaptivePushPosture) BodyDelta += PushBodyTranslation;
	if (bAdaptiveCarryBody)
	{
		FVector DesiredDelta = BodyDelta;
		const TCHAR* ArmNames[2][3] = {
			{TEXT("left_shoulder"), TEXT("left_elbow"), TEXT("left_wrist")},
			{TEXT("right_shoulder"), TEXT("right_elbow"), TEXT("right_wrist")}};
		FVector Shoulders[2];
		float Reach[2] = {0.0f, 0.0f};
		for (int32 Hand = 0; Hand < 2; ++Hand)
		{
			FVector Points[3];
			bool Valid = true;
			for (int32 Joint = 0; Joint < 3; ++Joint)
			{
				FBoneReference Ref{ResolveInteractionBoneName(Bones, FName(ArmNames[Hand][Joint]))};
				Ref.Initialize(Bones);
				const FCompactPoseBoneIndex Index = Ref.GetCompactPoseIndex(Bones);
				if (Index == INDEX_NONE) { Valid = false; break; }
				Points[Joint] = OriginalPose.GetComponentSpaceTransform(Index).GetLocation();
			}
			if (Valid)
			{
				Shoulders[Hand] = Points[0];
				Reach[Hand] = FVector::Dist(Points[0], Points[1])
					+ FVector::Dist(Points[1], Points[2]) - 2.0f;
			}
		}
		const FVector Targets[2] = {
			LeftTargetComponent + (bBottomSurfaceEnabled ? LeftPalmDirectionComponent * BottomWristNormalOffset[0] : FVector::ZeroVector),
			RightTargetComponent + (bBottomSurfaceEnabled ? RightPalmDirectionComponent * BottomWristNormalOffset[1] : FVector::ZeroVector)};
		if (bTargetsValid && IKAlpha > 0.05f)
		{
			// Project one common pelvis translation into both arm reach spheres.
			// Use the current source pose, never last frame's IK wrist error.
			for (int32 Iteration = 0; Iteration < (bPickupBodyAdaptation ? 24 : 12); ++Iteration)
			{
				for (int32 Hand = 0; Hand < 2; ++Hand)
				{
					if (Reach[Hand] <= 0.0f) continue;
					const FVector Difference = Targets[Hand] - (Shoulders[Hand] + DesiredDelta);
					if (Difference.Size() > Reach[Hand])
                    {
                        // Prefer the already bounded forward compensation to
                        // additional deep squatting during pickup.
                        FVector Direction=Difference.GetSafeNormal();
                        if(bPickupBodyAdaptation)
                        {
                            FVector Weighted(Direction.X,Direction.Y,Direction.Z*0.35f);
                            Direction=Weighted/FMath::Max(0.1f,float(FVector::DotProduct(Direction,Weighted)));
                        }
                        DesiredDelta += Direction * (Difference.Size() - Reach[Hand]);
                    }
				}
				FVector Horizontal(DesiredDelta.X, DesiredDelta.Y, 0.0f);
				Horizontal = Horizontal.GetClampedToMaxSize(14.0f);
				DesiredDelta = FVector(Horizontal.X, Horizontal.Y,
					FMath::Clamp(DesiredDelta.Z, -45.0f, 8.0f));
				// Fixed feet constrain pelvis height and forward displacement too.
				for (int32 Side = 0; Side < 2; ++Side)
				{
					const FVector Hip = OriginalPose.GetComponentSpaceTransform(Legs[Side].Hip).GetLocation();
					const FVector Knee = OriginalPose.GetComponentSpaceTransform(Legs[Side].Knee).GetLocation();
					const float Span = FVector::Distance(Hip, Knee) + FVector::Distance(Knee, AnkleAnchors[Side]) - 0.1f;
					const FVector Difference = Hip + DesiredDelta - AnkleAnchors[Side];
					if (Difference.Size() > Span)
						DesiredDelta -= Difference.GetSafeNormal() * (Difference.Size() - Span);
				}
				ConstrainPelvisToLegFlexion(DesiredDelta);
			}
		}
		const FVector Correction = (DesiredDelta - BodyDelta) * FMath::Clamp(IKAlpha, 0.0f, 1.0f);
		if (BodyUpdateSerial != PoleUpdateSerial)
		{
			SmoothedCarryCorrection += (Correction - SmoothedCarryCorrection)
				.GetClampedToMaxSize(70.0f * PoleDeltaSeconds);
			BodyUpdateSerial = PoleUpdateSerial;
		}
		BodyDelta += SmoothedCarryCorrection;
	}
	ConstrainPelvisToLegFlexion(BodyDelta);
	AppliedCarryBodyOffset = BodyDelta;
	// Imported SMPL clips may scale their root by 100. Convert the requested
	// component-space centimetres through the pelvis parent before editing the
	// local pose; applying centimetres directly can bury the whole character.
	const FCompactPoseBoneIndex PelvisParent = Bones.GetParentBoneIndex(PelvisIndex);
	const FTransform PelvisParentCS = PelvisParent != INDEX_NONE
		? OriginalPose.GetComponentSpaceTransform(PelvisParent) : FTransform::Identity;
	Output.Pose[PelvisIndex].AddToTranslation(PelvisParentCS.InverseTransformVector(
		BodyDelta));
	for (int32 Side = 0; Side < 2; ++Side)
	{
		FCSPose<FCompactPose> ShiftedPose;
		ShiftedPose.InitPose(Output.Pose);
		const FLegIndices& Leg = Legs[Side];
		FTransform Hip = ShiftedPose.GetComponentSpaceTransform(Leg.Hip);
		FTransform Knee = ShiftedPose.GetComponentSpaceTransform(Leg.Knee);
		FTransform Ankle = ShiftedPose.GetComponentSpaceTransform(Leg.Ankle);
		const FTransform SourceHip = Hip;
		const FTransform SourceKnee = Knee;
		const FTransform SourceAnkle = Ankle;
		const FVector HipToAnkle = Ankle.GetLocation() - Hip.GetLocation();
		const FVector ProjectedKnee = Hip.GetLocation()
			+ HipToAnkle * FVector::DotProduct(
				Knee.GetLocation() - Hip.GetLocation(), HipToAnkle)
				/ FMath::Max(HipToAnkle.SizeSquared(), KINDA_SMALL_NUMBER);
		FVector KneeBend = Knee.GetLocation() - ProjectedKnee;
		if (KneeBend.SizeSquared() < 1.0f)
		{
			KneeBend = StableKneeForward;
		}
		else
		{
			KneeBend.Normalize();
			if (!StableKneeForward.IsNearlyZero()
				&& FVector::DotProduct(KneeBend, StableKneeForward) < 0.0f)
			{
				KneeBend *= -1.0f;
			}
		}
		if (KneeBend.IsNearlyZero()) KneeBend = FVector::ForwardVector;
		const FVector KneePole = Knee.GetLocation()
			+ KneeBend.GetSafeNormal() * FMath::Max(
				50.0f, FVector::Distance(Hip.GetLocation(), Knee.GetLocation())
					+ FVector::Distance(Knee.GetLocation(), Ankle.GetLocation()));
		AnimationCore::SolveTwoBoneIK(Hip, Knee, Ankle, KneePole,
			AnkleAnchors[Side], false, 1.0f, 1.0f);
		const FVector SourceUpper =
			(SourceKnee.GetLocation() - SourceHip.GetLocation()).GetSafeNormal();
		const FVector SolvedUpper =
			(Knee.GetLocation() - Hip.GetLocation()).GetSafeNormal();
		if (!SourceUpper.IsNearlyZero() && !SolvedUpper.IsNearlyZero())
			Hip.SetRotation((FQuat::FindBetweenNormals(SourceUpper, SolvedUpper)
				* SourceHip.GetRotation()).GetNormalized());
		const FVector SourceLower =
			(SourceAnkle.GetLocation() - SourceKnee.GetLocation()).GetSafeNormal();
		const FVector SolvedLower =
			(AnkleAnchors[Side] - Knee.GetLocation()).GetSafeNormal();
		if (!SourceLower.IsNearlyZero() && !SolvedLower.IsNearlyZero())
			Knee.SetRotation((FQuat::FindBetweenNormals(SourceLower, SolvedLower)
				* SourceKnee.GetRotation()).GetNormalized());
		// G1 inserts hip-roll/hip-yaw links before the knee. Writing a knee local
		// transform relative to Hip directly corrupts that hierarchy and is what
		// made the shin pop through its limits. Apply only component-space rotations,
		// recomputing each bone's real parent after its ancestor has changed.
		const auto ApplyComponentRotation = [&](const FCompactPoseBoneIndex Index,
			const FQuat& Rotation)
		{
			FCSPose<FCompactPose> CurrentPose;
			CurrentPose.InitPose(Output.Pose);
			FTransform Desired = CurrentPose.GetComponentSpaceTransform(Index);
			Desired.SetRotation(Rotation.GetNormalized());
			const FCompactPoseBoneIndex ParentIndex = Bones.GetParentBoneIndex(Index);
			const FTransform ParentTransform = ParentIndex != INDEX_NONE
				? CurrentPose.GetComponentSpaceTransform(ParentIndex)
				: FTransform::Identity;
			Output.Pose[Index].SetRotation(
				Desired.GetRelativeTransform(ParentTransform).GetRotation());
		};
		ApplyComponentRotation(Leg.Hip, Hip.GetRotation());
		ApplyComponentRotation(Leg.Knee, Knee.GetRotation());
		// Counter-rotate ankle pitch against the folded hip/knee chain. The ankle
		// roll link remains untouched, so the complete foot keeps its authored
		// ground orientation instead of following the shin upward.
		ApplyComponentRotation(Leg.Ankle, SourceAnkle.GetRotation());
	}
}



bool FHumanoidInteractionAnimInstanceProxy::SolveArm(
	FPoseContext& Output, const FName Shoulder, const FName Elbow,
	const FName Wrist, const FVector& EffectorComponent,
	const FVector& PalmDirectionComponent, const FVector& InFingerUpComponent,
	const FVector& FingerAxisInWrist, const FVector& PalmAxisInWrist,
	const FVector& PreferredElbowPoleComponent, const float PreferredElbowPoleAlpha,
	const bool bPinWrist, const bool bRailGrip,
	const bool bLimitNaturalReach, const float ArmIKAlpha,
	const float ArmPalmAlignmentAlpha, const bool bPreserveBend) const
{
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	FBoneReference ShoulderRef(ResolveInteractionBoneName(Bones, Shoulder));
	FBoneReference ElbowRef(ResolveInteractionBoneName(Bones, Elbow));
	FBoneReference WristRef(ResolveInteractionBoneName(Bones, Wrist));
	ShoulderRef.Initialize(Bones);
	ElbowRef.Initialize(Bones);
	WristRef.Initialize(Bones);
	const FCompactPoseBoneIndex ShoulderIndex = ShoulderRef.GetCompactPoseIndex(Bones);
	const FCompactPoseBoneIndex ElbowIndex = ElbowRef.GetCompactPoseIndex(Bones);
	const FCompactPoseBoneIndex WristIndex = WristRef.GetCompactPoseIndex(Bones);
	if (ShoulderIndex == INDEX_NONE || ElbowIndex == INDEX_NONE || WristIndex == INDEX_NONE)
	{
		return false;
	}

	FCSPose<FCompactPose> CSPose;
	CSPose.InitPose(Output.Pose);
	FTransform ShoulderCS = CSPose.GetComponentSpaceTransform(ShoulderIndex);
	FTransform ElbowCS = CSPose.GetComponentSpaceTransform(ElbowIndex);
	FTransform WristCS = CSPose.GetComponentSpaceTransform(WristIndex);
	const FTransform AuthoredShoulderCS = ShoulderCS;
	const FTransform AuthoredElbowCS = ElbowCS;
	const FTransform AuthoredWristCS = WristCS;
	const FCompactPoseBoneIndex ElbowParent = Bones.GetParentBoneIndex(ElbowIndex);
	const FCompactPoseBoneIndex WristParent = Bones.GetParentBoneIndex(WristIndex);
	const auto DescendsFrom = [&Bones](FCompactPoseBoneIndex Bone, const FCompactPoseBoneIndex Ancestor)
	{
		for (; Bone != INDEX_NONE; Bone = Bones.GetParentBoneIndex(Bone))
			if (Bone == Ancestor) return true;
		return false;
	};
	if (!DescendsFrom(ElbowParent, ShoulderIndex) || !DescendsFrom(WristParent, ElbowIndex)) return false;
	const FVector ShoulderToWrist = WristCS.GetLocation() - ShoulderCS.GetLocation();
	const FVector ShoulderToEffector = EffectorComponent - ShoulderCS.GetLocation();
	FVector Bend = ElbowCS.GetLocation() - ShoulderCS.GetLocation();
	if (ShoulderToWrist.SizeSquared() > KINDA_SMALL_NUMBER)
	{
		Bend -= ShoulderToWrist *
			(FVector::DotProduct(Bend, ShoulderToWrist) / ShoulderToWrist.SizeSquared());
	}
	// Project component-space down into the plane perpendicular to the arm.
	// Bottom carry is identified by an upward palm target. Some retargeted
	// pickup frames contain an authored upward elbow even when the arm is not
	// perfectly straight, so a zero-length fallback alone is insufficient.
	FVector DownBend = -FVector::UpVector;
	if (ShoulderToWrist.SizeSquared() > KINDA_SMALL_NUMBER)
	{
		DownBend -= ShoulderToWrist * (
			FVector::DotProduct(DownBend, ShoulderToWrist)
			/ ShoulderToWrist.SizeSquared());
	}
	DownBend.Normalize();
	// A door handle is a rail grip even when the authored palm frame briefly
	// points upward during the reach/press transition.  Letting that transient
	// orientation enter the bottom-carry branch replaces the transported rail
	// pole with a different bend plane and produces a one-frame elbow snap.
	const bool bBottomPalm = !bRailGrip
		&& FVector::DotProduct(PalmDirectionComponent.GetSafeNormal(),
			FVector::UpVector) > 0.70f;
	if (bBottomPalm && !bPreserveBend)
	{
		// The authored carry-walk clip still swings its wrists. Building the pole
		// from ShoulderToWrist therefore rotates it through a singularity once per
		// gait half-cycle and makes the elbow jump above/below the arm. The IK
		// constraint is the object contact, so its stable shoulder-to-effector axis
		// must define the pole plane during a bottom hold.
		FVector ConstraintDown = -FVector::UpVector;
		if (ShoulderToEffector.SizeSquared() > KINDA_SMALL_NUMBER)
		{
			ConstraintDown -= ShoulderToEffector * (
				FVector::DotProduct(ConstraintDown, ShoulderToEffector)
				/ ShoulderToEffector.SizeSquared());
		}
		// Near a vertical shoulder-to-grip line the projected down vector tends
		// to zero. Normalizing it would turn millimetre-scale lateral movement
		// into a different elbow pole each frame. Add a stable anatomical outward
		// component before normalization, using the evaluated shoulder pair.
		const bool bLeftArm = Shoulder == FName(TEXT("left_shoulder"));
		FBoneReference OppositeShoulderRef(bLeftArm
			? FName(TEXT("right_shoulder"))
			: FName(TEXT("left_shoulder")));
		OppositeShoulderRef.Initialize(Bones);
		const FCompactPoseBoneIndex OppositeShoulderIndex =
			OppositeShoulderRef.GetCompactPoseIndex(Bones);
		FVector AnatomicalOutward = FVector::ZeroVector;
		if (OppositeShoulderIndex != INDEX_NONE)
		{
			AnatomicalOutward = ShoulderCS.GetLocation()
				- CSPose.GetComponentSpaceTransform(
					OppositeShoulderIndex).GetLocation();
			AnatomicalOutward -= ShoulderToEffector * (
				FVector::DotProduct(AnatomicalOutward, ShoulderToEffector)
				/ FMath::Max(ShoulderToEffector.SizeSquared(), KINDA_SMALL_NUMBER));
			AnatomicalOutward.Normalize();
		}
		const float NearVertical = 1.0f - FMath::SmoothStep(
			0.15f, 0.40f, static_cast<float>(ConstraintDown.Size()));
		const float OutwardWeight = FMath::Lerp(0.05f, 0.40f, NearVertical);
		FVector StablePole = ConstraintDown + AnatomicalOutward * OutwardWeight;
		if (StablePole.Normalize())
		{
			DownBend = StablePole;
		}
		else
		{
			const FVector TorsoRight = bLeftArm
				? -AnatomicalOutward : AnatomicalOutward;
			FVector TorsoForward = FVector::CrossProduct(
				FVector::UpVector, TorsoRight).GetSafeNormal();
			TorsoForward -= ShoulderToEffector * (
				FVector::DotProduct(TorsoForward, ShoulderToEffector)
				/ FMath::Max(ShoulderToEffector.SizeSquared(), KINDA_SMALL_NUMBER));
			if (TorsoForward.Normalize())
			{
				DownBend = TorsoForward;
			}
		}
		FVector& FilteredPole = bLeftArm
			? LeftFilteredCarryPole : RightFilteredCarryPole;
		uint64& AppliedSerial = bLeftArm
			? LeftPoleAppliedSerial : RightPoleAppliedSerial;
		if (bPinWrist)
		{
			if (FilteredPole.IsNearlyZero())
			{
				FilteredPole = DownBend;
			}
			else if (AppliedSerial != PoleUpdateSerial)
			{
				const float Angle = FMath::Acos(FMath::Clamp(
					static_cast<float>(FVector::DotProduct(
						FilteredPole, DownBend)), -1.0f, 1.0f));
				const float MaxAngle = FMath::DegreesToRadians(
					360.0f * PoleDeltaSeconds);
				if (Angle > MaxAngle && MaxAngle > KINDA_SMALL_NUMBER)
				{
					const FQuat Increment = FQuat::Slerp(
						FQuat::Identity,
						FQuat::FindBetweenNormals(FilteredPole, DownBend),
						MaxAngle / Angle);
					FilteredPole = Increment.RotateVector(FilteredPole).GetSafeNormal();
				}
				else if (MaxAngle > KINDA_SMALL_NUMBER)
				{
					FilteredPole = DownBend;
				}
			}
			AppliedSerial = PoleUpdateSerial;
			FVector PoleInArmPlane = FilteredPole - ShoulderToEffector * (
				FVector::DotProduct(FilteredPole, ShoulderToEffector)
				/ FMath::Max(ShoulderToEffector.SizeSquared(), KINDA_SMALL_NUMBER));
			if (PoleInArmPlane.Normalize())
			{
				FilteredPole = PoleInArmPlane;
				DownBend = PoleInArmPlane;
			}
		}
		else
		{
			FilteredPole = FVector::ZeroVector;
		}
	}
	// Side carry deliberately keeps the bottom-carry authored elbow plane.
	// bSideCarryGrip only prevents the unrelated rail/button pole solver below;
	// the selected object face must not create a second carry motion pipeline.
	// A button contact needs a continuous elbow half-plane for every possible
	// reach direction. Seed it from the real entry pose, then parallel-transport
	// that plane as the reach axis moves. Unlike a fixed down/outward vector,
	// this construction cannot become parallel to its own reach axis mid-action.
	if (bRailGrip && !bBottomPalm && !bSideCarryGrip)
	{
		const bool bLeftArm = Shoulder == FName(TEXT("left_shoulder"));
		const FVector ReachAxis = ShoulderToEffector.GetSafeNormal();
		FVector AuthoredPole = Bend;
		if (!ReachAxis.IsNearlyZero())
		{
			AuthoredPole -= ReachAxis * FVector::DotProduct(
				AuthoredPole, ReachAxis);
		}
		if (!AuthoredPole.Normalize())
		{
			FBoneReference OtherShoulderRef(bLeftArm
				? FName(TEXT("right_shoulder")) : FName(TEXT("left_shoulder")));
			OtherShoulderRef.Initialize(Bones);
			const FCompactPoseBoneIndex OtherShoulderIndex =
				OtherShoulderRef.GetCompactPoseIndex(Bones);
			if (OtherShoulderIndex != INDEX_NONE)
			{
				AuthoredPole = ShoulderCS.GetLocation()
					- CSPose.GetComponentSpaceTransform(
						OtherShoulderIndex).GetLocation();
				AuthoredPole -= ReachAxis * FVector::DotProduct(
					AuthoredPole, ReachAxis);
				AuthoredPole.Normalize();
			}
		}
		if (!AuthoredPole.Normalize())
		{
			AuthoredPole = -FVector::UpVector
				- ReachAxis * FVector::DotProduct(-FVector::UpVector, ReachAxis);
			AuthoredPole.Normalize();
		}
		FVector StablePole = AuthoredPole;
		if (bTaskStableArmBasis && !ReachAxis.IsNearlyZero()
			&& !AuthoredPole.IsNearlyZero())
		{
			FVector& PreviousTaskPole = bLeftArm
				? LeftLastSolvedTaskPole : RightLastSolvedTaskPole;
			FVector& PreviousReachAxis = bLeftArm
				? LeftLastTaskReachAxis : RightLastTaskReachAxis;
			uint64& AppliedSerial = bLeftArm
				? LeftTaskPoleAppliedSerial : RightTaskPoleAppliedSerial;
			FVector PreviousInPlane = PreviousTaskPole
				- ReachAxis * FVector::DotProduct(PreviousTaskPole, ReachAxis);
			const bool bHasPreviousInPlane = PreviousInPlane.Normalize();
			if (AppliedSerial == PoleUpdateSerial && bHasPreviousInPlane)
			{
				// A pose can be evaluated more than once during one game frame.
				// Reuse the already accepted pole so repeated evaluation cannot
				// advance the filter or choose the mirrored two-bone solution.
				StablePole = PreviousInPlane;
			}
			else if (!PreviousReachAxis.IsNearlyZero()
				&& !PreviousTaskPole.IsNearlyZero())
			{
				StablePole = FQuat::FindBetweenNormals(
					PreviousReachAxis, ReachAxis).RotateVector(PreviousTaskPole);
				StablePole -= ReachAxis * FVector::DotProduct(
					StablePole, ReachAxis);
				if (!StablePole.Normalize()) StablePole = AuthoredPole;
				PreviousInPlane = PreviousTaskPole
					- ReachAxis * FVector::DotProduct(PreviousTaskPole, ReachAxis);
				if (PreviousInPlane.Normalize())
				{
					// On release, return to the animation's evaluated bending plane
					// while the active arm remains owned by the task solver.  Rotating
					// about the reach chord gives a deterministic path even near 180
					// degrees and avoids the one-frame IK/authored-pose branch change.
					const float ReturnToAuthoredAlpha = 1.0f - FMath::SmoothStep(
						0.0f, 0.35f, FMath::Clamp(ArmIKAlpha, 0.0f, 1.0f));
					const bool bReturningToAuthored =
						ReturnToAuthoredAlpha > KINDA_SMALL_NUMBER;
					if (bReturningToAuthored)
					{
						const float SignedReturnAngle = FMath::Atan2(
							FVector::DotProduct(ReachAxis, FVector::CrossProduct(
								StablePole, AuthoredPole)),
							FVector::DotProduct(StablePole, AuthoredPole));
						StablePole = FQuat(ReachAxis,
							SignedReturnAngle * ReturnToAuthoredAlpha)
							.RotateVector(StablePole).GetSafeNormal();
					}
					// A pole and its negation are the two mirrored elbow solves.
					// Never cross to the opposite half-plane as the wrist target
					// moves around a rotating handle.
					if (!bReturningToAuthored
						&& FVector::DotProduct(PreviousInPlane, StablePole) < 0.0f)
					{
						StablePole *= -1.0f;
					}
					const float SignedAngle = FMath::Atan2(
						FVector::DotProduct(ReachAxis, FVector::CrossProduct(
							PreviousInPlane, StablePole)),
						FVector::DotProduct(PreviousInPlane, StablePole));
					const float Angle = FMath::Abs(SignedAngle);
					// Door contact is a high-gain visual constraint.  A 120 deg/s
					// pole limit still permits a visible elbow snap when the authored
					// reach axis crosses the door leaf.  Keep the bend plane continuous
					// at a human-scale turn rate while the wrist target remains exact.
					const float MaxAngle = FMath::DegreesToRadians(
						60.0f * FMath::Max(PoleDeltaSeconds, 1.0f / 120.0f));
					if (Angle > MaxAngle && MaxAngle > KINDA_SMALL_NUMBER)
					{
						StablePole = FQuat(ReachAxis,
							FMath::Clamp(SignedAngle, -MaxAngle, MaxAngle))
							.RotateVector(PreviousInPlane).GetSafeNormal();
						StablePole -= ReachAxis * FVector::DotProduct(
							StablePole, ReachAxis);
						StablePole.Normalize();
					}
				}
			}
			PreviousTaskPole = StablePole;
			PreviousReachAxis = ReachAxis;
			AppliedSerial = PoleUpdateSerial;
		}
		if (!StablePole.IsNearlyZero()) Bend = StablePole;
	}
	// Door handles are a cross-body rail grip: the source clip's elbow can be
	// behind the shoulder, which routes the solved forearm through the chest.
	// A caller-provided pole keeps the elbow in a chosen, continuous exterior
	// half-plane while the wrist remains exactly at the mechanical contact.
	if (PreferredElbowPoleAlpha > KINDA_SMALL_NUMBER)
	{
		FVector PreferredPole = PreferredElbowPoleComponent - ShoulderToEffector
			* (FVector::DotProduct(PreferredElbowPoleComponent,
				ShoulderToEffector) / FMath::Max(
				ShoulderToEffector.SizeSquared(), KINDA_SMALL_NUMBER));
		if (PreferredPole.Normalize())
		{
			FVector CurrentPole = Bend - ShoulderToEffector * (
				FVector::DotProduct(Bend, ShoulderToEffector) / FMath::Max(
					ShoulderToEffector.SizeSquared(), KINDA_SMALL_NUMBER));
			if (!CurrentPole.Normalize()) CurrentPole = PreferredPole;
			Bend = FMath::Lerp(CurrentPole, PreferredPole,
				FMath::Clamp(PreferredElbowPoleAlpha, 0.0f, 1.0f)).GetSafeNormal();
		}
	}
	// For other contact types, keep the authored bending plane whenever it is
	// measurable. A nearly straight arm needs the stable fallback above.
	// Task poles are normalized unit vectors.  Testing their squared length
	// against 1.0 makes ordinary floating-point roundoff (0.999999...) look like
	// a degenerate pole for one frame and selects the unrelated fallback plane.
	// Only a genuinely near-zero vector needs that fallback.
	if (Bend.SizeSquared() < UE_SMALL_NUMBER || (bBottomPalm && !bPreserveBend))
	{
		Bend = DownBend;
	}
	// Other contacts preserve their authored bending plane. The side grip uses
	// the stable task pole above, independent of source gait and torso turns.

    if(bAdaptivePushPosture)
    {
        PushPosture::FGeometry G;
        if(ReadPushGeometry(Output,LeftTargetComponent,RightTargetComponent,
            LeftPalmDirectionComponent+RightPalmDirectionComponent,G))
        {
            const int32 Side=Shoulder==FName(TEXT("left_shoulder")) ? 0 : 1;
            const PushPosture::FArm Plan=PushPosture::Arm(G,{},Side,PushElbowPoles[Side]);
            if(Plan.bReachable)
            {
                const FVector Axis=ShoulderToEffector.GetSafeNormal();
                FVector Previous=PushElbowPoles[Side];
                if(Previous.IsNearlyZero())Previous=Bend.GetSafeNormal();
                Previous=(Previous-Axis*FVector::DotProduct(Previous,Axis)).GetSafeNormal();
                if(Previous.IsNearlyZero())Previous=Plan.Pole;
                if(PushElbowSerial[Side]!=PoleUpdateSerial)
                {
                    const float Angle=FMath::Acos(FMath::Clamp(float(FVector::DotProduct(Previous,Plan.Pole)),-1.f,1.f));
                    const float Follow=1.f-FMath::Exp(-PoleDeltaSeconds/.10f);
                    const float Rate=FMath::DegreesToRadians(90.f)*PoleDeltaSeconds;
                    const float Fraction=Angle>UE_SMALL_NUMBER ? FMath::Min(Follow,Rate/Angle) : 1.f;
                    PushElbowPoles[Side]=FQuat::Slerp(FQuat::Identity,
                        FQuat::FindBetweenNormals(Previous,Plan.Pole),Fraction).RotateVector(Previous).GetSafeNormal();
                    PushElbowSerial[Side]=PoleUpdateSerial;
                }
                Bend=(PushElbowPoles[Side]-Axis*FVector::DotProduct(PushElbowPoles[Side],Axis)).GetSafeNormal();
            }
        }
    }

	const FVector AuthoredBend = Bend.GetSafeNormal();
	const FVector JointTarget =
		ShoulderCS.GetLocation() + AuthoredBend * 50.0f;
	if (ArmIKAlpha > KINDA_SMALL_NUMBER)
	{
		if (bConstrainRealBoneLengths)
		{
			// Solve a rigid two-link arm. A distant grip is clamped to the
			// anatomical reach instead of lengthening either segment.
			const float UpperLength = FVector::Distance(
				AuthoredShoulderCS.GetLocation(), AuthoredElbowCS.GetLocation());
			const float ForearmLength = FVector::Distance(
				AuthoredElbowCS.GetLocation(), AuthoredWristCS.GetLocation());
			if (UpperLength > KINDA_SMALL_NUMBER
				&& ForearmLength > KINDA_SMALL_NUMBER)
			{
				const FVector ShoulderPosition = ShoulderCS.GetLocation();
				const FVector EffectiveEffector = bTaskStableArmBasis
					? FMath::Lerp(AuthoredWristCS.GetLocation(),
						EffectorComponent, FMath::Clamp(ArmIKAlpha, 0.0f, 1.0f))
					: EffectorComponent;
				FVector ReachAxis = EffectiveEffector - ShoulderPosition;
				const float RequestedDistance = ReachAxis.Size();
				if (!ReachAxis.Normalize())
				{
					ReachAxis = (AuthoredWristCS.GetLocation()
						- ShoulderPosition).GetSafeNormal();
				}
				if (ReachAxis.IsNearlyZero()) ReachAxis = FVector::ForwardVector;
				const float TriangleMinReach = FMath::Abs(UpperLength - ForearmLength) + 0.01f;
				const float TriangleMaxReach = UpperLength + ForearmLength - 0.1f;
				// Keep the elbow inside a broad human range.  The lower bound avoids
				// a folded-in arm, while the upper bound avoids a hyperextended,
				// visually unstable straight-line solution.  This changes only the
				// target distance; the two segment translations remain reference
				// lengths throughout the solve.
				// A high button may require a nearly straight elbow, but a 25-degree
				// interior floor prevents the folded-in solution seen at close targets.
				constexpr float MinElbowInteriorDegrees = 25.0f;
				constexpr float MaxElbowInteriorDegrees = 165.0f;
				const float MinAngleReach = FMath::Sqrt(FMath::Max(0.0f,
					FMath::Square(UpperLength) + FMath::Square(ForearmLength)
					- 2.0f * UpperLength * ForearmLength * FMath::Cos(
						FMath::DegreesToRadians(MinElbowInteriorDegrees))));
				const float MaxAngleReach = FMath::Sqrt(FMath::Max(0.0f,
					FMath::Square(UpperLength) + FMath::Square(ForearmLength)
					- 2.0f * UpperLength * ForearmLength * FMath::Cos(
						FMath::DegreesToRadians(MaxElbowInteriorDegrees))));
				const float MinReach = FMath::Max(TriangleMinReach, MinAngleReach);
				const float MaxReach = FMath::Min(TriangleMaxReach, MaxAngleReach);
					const float ReachDistance = FMath::Clamp(
					RequestedDistance, MinReach, FMath::Max(MinReach, MaxReach));
				const float Along = (FMath::Square(UpperLength)
					- FMath::Square(ForearmLength) + FMath::Square(ReachDistance))
					/ (2.0f * ReachDistance);
				const float BendHeight = FMath::Sqrt(FMath::Max(
					0.0f, FMath::Square(UpperLength) - FMath::Square(Along)));
				FVector Pole = AuthoredBend - ReachAxis
					* FVector::DotProduct(AuthoredBend, ReachAxis);
				if (!Pole.Normalize())
				{
					Pole = FVector::CrossProduct(
						ReachAxis, FVector::UpVector).GetSafeNormal();
				}
				if (Pole.IsNearlyZero()) Pole = FVector::RightVector;
				ElbowCS.SetLocation(ShoulderPosition
					+ ReachAxis * Along + Pole * BendHeight);
				WristCS.SetLocation(ShoulderPosition
					+ ReachAxis * ReachDistance);
			}
		}
		else
		{
		FVector ReachableEffector = EffectorComponent;
		float SolveReachScale = MaxReachScale;
		if (bLimitNaturalReach)
		{
			// A carry grip cannot create a longer arm. If the chosen stand
			// point is unreachable, leave a measurable contact gap so the
			// interaction can reject that placement instead of stretching skin.
			const float NaturalReach = FVector::Distance(
				AuthoredShoulderCS.GetLocation(), AuthoredElbowCS.GetLocation())
				+ FVector::Distance(
					AuthoredElbowCS.GetLocation(), AuthoredWristCS.GetLocation());
			const float ReachLimit = NaturalReach * 1.05f;
			const FVector ReachDirection = EffectorComponent
				- ShoulderCS.GetLocation();
			if (ReachDirection.Size() > ReachLimit)
			{
				ReachableEffector = ShoulderCS.GetLocation()
					+ ReachDirection.GetSafeNormal() * ReachLimit;
			}
			SolveReachScale = FMath::Min(MaxReachScale, 1.05f);
		}
		AnimationCore::SolveTwoBoneIK(
			ShoulderCS, ElbowCS, WristCS, JointTarget, ReachableEffector, true, 0.98,
			SolveReachScale);
		if (bPinWrist)
		{
			// Full-strength IK must preserve the task-space wrist contact even
			// when the authored arm bends too far inward for the generic solver.
			WristCS.SetLocation(ReachableEffector);
			// Near full reach the generic two-bone solution becomes straight,
			// which reads as an inverted elbow in the hand close-up. Give the
			// constrained elbow a small anatomical outward bend while keeping
			// the contact wrist fixed. This is a small controlled adjustment to
			// the native segment lengths, limited to the rail-grip pose.
			if (bRailGrip)
			{
			const bool bLeftArm = Shoulder == FName(TEXT("left_shoulder"));
			FBoneReference OtherShoulderRef(bLeftArm
				? FName(TEXT("right_shoulder"))
				: FName(TEXT("left_shoulder")));
			OtherShoulderRef.Initialize(Bones);
			const FCompactPoseBoneIndex OtherShoulderIndex =
				OtherShoulderRef.GetCompactPoseIndex(Bones);
			if (OtherShoulderIndex != INDEX_NONE)
			{
				const FVector Span = WristCS.GetLocation() - ShoulderCS.GetLocation();
				FVector Outward = ShoulderCS.GetLocation()
					- CSPose.GetComponentSpaceTransform(OtherShoulderIndex).GetLocation();
				Outward -= Span * (FVector::DotProduct(Outward, Span)
					/ FMath::Max(Span.SizeSquared(), KINDA_SMALL_NUMBER));
				if (Outward.Normalize())
				{
					const float UpperFraction = FVector::Distance(
						AuthoredShoulderCS.GetLocation(), AuthoredElbowCS.GetLocation())
						/ FMath::Max(FVector::Distance(
							AuthoredShoulderCS.GetLocation(), AuthoredElbowCS.GetLocation())
							+ FVector::Distance(AuthoredElbowCS.GetLocation(),
								AuthoredWristCS.GetLocation()), KINDA_SMALL_NUMBER);
					const FVector BentElbow = ShoulderCS.GetLocation()
						+ Span * UpperFraction + Outward * 5.0f;
					ElbowCS.SetLocation(BentElbow);
				}
			}
			}
		}
		}

		// SolveTwoBoneIK gives us the desired joint locations, but its generated
		// bone rotations can also choose a different roll around each bone's long
		// axis.  Mirrored SMPL-X arms make that especially visible on the right:
		// the elbow position is correct while the skinned arm looks upside down.
		// Rebuild each segment rotation as the minimum swing from the authored
		// direction to the solved direction.  This preserves the animation's
		// anatomical twist and lets IK own only the segment direction.
		// Use one coherent evaluated source basis for both directions and
		// rotations.  The click animation is paused, and its entry snapshot is
		// already blended smoothly into that neutral pose.  Freezing the first
		// locomotion-frame direction while retaining a later target direction can
		// make the two vectors antiparallel mid-reach; FindBetweenNormals then has
		// no unique rotation axis and can produce a one-frame elbow flip.
		const FTransform& RotationSourceShoulderCS = AuthoredShoulderCS;
		const FTransform& RotationSourceElbowCS = AuthoredElbowCS;
		const FTransform& RotationSourceWristCS = AuthoredWristCS;
		const FVector AuthoredUpperDirection =
			(RotationSourceElbowCS.GetLocation()
				- RotationSourceShoulderCS.GetLocation()).GetSafeNormal();
		const FVector SolvedUpperDirection =
			(ElbowCS.GetLocation() - ShoulderCS.GetLocation()).GetSafeNormal();
		if (!AuthoredUpperDirection.IsNearlyZero() && !SolvedUpperDirection.IsNearlyZero())
		{
			const FQuat UpperSwing = FQuat::FindBetweenNormals(
				AuthoredUpperDirection, SolvedUpperDirection);
			ShoulderCS.SetRotation((UpperSwing
				* RotationSourceShoulderCS.GetRotation()).GetNormalized());
		}
		const FVector AuthoredForearmDirection =
			(RotationSourceWristCS.GetLocation()
				- RotationSourceElbowCS.GetLocation()).GetSafeNormal();
		const FVector SolvedForearmDirection =
			(WristCS.GetLocation() - ElbowCS.GetLocation()).GetSafeNormal();
		// FindBetweenNormals has no unique solution when the two directions are
		// nearly antiparallel.  Its fallback axis can therefore change between
		// adjacent evaluated poses, which flips the skinned arm roll even though
		// the elbow and wrist positions remain continuous.  Use the task's stable
		// elbow pole to choose one deterministic half-turn axis in that case.
		auto StableDirectionSwing = [&Bend](const FVector& From,
			const FVector& To) -> FQuat
		{
			const FVector SafeFrom = From.GetSafeNormal();
			const FVector SafeTo = To.GetSafeNormal();
			if (SafeFrom.IsNearlyZero() || SafeTo.IsNearlyZero())
			{
				return FQuat::Identity;
			}
			const float Dot = FVector::DotProduct(SafeFrom, SafeTo);
			if (Dot < -0.95f)
			{
				FVector Axis = Bend - SafeFrom
					* FVector::DotProduct(Bend, SafeFrom);
				if (!Axis.Normalize())
				{
					Axis = FVector::CrossProduct(SafeFrom, FVector::UpVector);
					if (!Axis.Normalize())
					{
						Axis = FVector::CrossProduct(SafeFrom,
							FVector::RightVector).GetSafeNormal();
					}
				}
				return FQuat(Axis, PI);
			}
			return FQuat::FindBetweenNormals(SafeFrom, SafeTo);
		};
		if (!AuthoredForearmDirection.IsNearlyZero() && !SolvedForearmDirection.IsNearlyZero())
		{
			const FQuat ForearmSwing = StableDirectionSwing(
				AuthoredForearmDirection, SolvedForearmDirection);
			ElbowCS.SetRotation((ForearmSwing
				* RotationSourceElbowCS.GetRotation()).GetNormalized());
		}
	}

	// Two-bone IK places the wrist but intentionally preserves the source
	// animation's end-bone rotation. Rotate the wrist's fixed anatomical frame
	// (calibrated once from the first push pose) so the fingers point up and the
	// palm normal points into the contacted surface. The source animation may
	// still curl fingers, but cannot redefine the palm frame later in the clip.
	const float EffectivePalmAlignmentAlpha = FMath::Clamp(
		ArmPalmAlignmentAlpha * ArmIKAlpha, 0.0f, 1.0f);
	if (!FingerAxisInWrist.IsNearlyZero() && !PalmAxisInWrist.IsNearlyZero()
		&& EffectivePalmAlignmentAlpha > KINDA_SMALL_NUMBER)
	{
		const FQuat CurrentRotation = WristCS.GetRotation();
		const FVector CurrentFinger =
			CurrentRotation.RotateVector(FingerAxisInWrist).GetSafeNormal();
		const FVector CurrentPalm =
			CurrentRotation.RotateVector(PalmAxisInWrist).GetSafeNormal();

		const FVector TargetPalm = PalmDirectionComponent.GetSafeNormal();
		FVector TargetFinger = InFingerUpComponent
			- TargetPalm * FVector::DotProduct(InFingerUpComponent, TargetPalm);
		TargetFinger.Normalize();
		if (!CurrentFinger.IsNearlyZero() && !CurrentPalm.IsNearlyZero()
			&& !TargetFinger.IsNearlyZero() && !TargetPalm.IsNearlyZero())
		{
		FQuat DesiredRotation = FQuat::Identity;
		if (bRailGrip && bTaskStableArmBasis)
		{
			// Construct the complete wrist frame directly from two calibrated axes.
			// FindBetweenNormals becomes axis-ambiguous when the source and target
			// finger directions pass near 180 degrees; that ambiguity was flipping
			// the whole hand, and therefore all four knuckles, late in a lever press.
			FVector LocalFinger = FingerAxisInWrist.GetSafeNormal();
			FVector LocalPalm = PalmAxisInWrist
				- LocalFinger * FVector::DotProduct(
					PalmAxisInWrist, LocalFinger);
			LocalPalm.Normalize();
			const FVector ProjectedTargetPalm = (TargetPalm - TargetFinger
				* FVector::DotProduct(TargetPalm, TargetFinger)).GetSafeNormal();
			if (!LocalFinger.IsNearlyZero() && !LocalPalm.IsNearlyZero()
				&& !ProjectedTargetPalm.IsNearlyZero())
			{
				const FQuat LocalFrame(FRotationMatrix::MakeFromXZ(
					LocalFinger, LocalPalm));
				const FQuat TargetFrame(FRotationMatrix::MakeFromXZ(
					TargetFinger, ProjectedTargetPalm));
				DesiredRotation = (TargetFrame * LocalFrame.Inverse()).GetNormalized();
			}
			else
			{
				DesiredRotation = CurrentRotation;
			}
		}
		else
		{
			const FQuat FingerAlignment = FQuat::FindBetweenNormals(
				CurrentFinger, TargetFinger);
			FVector RotatedPalm = FingerAlignment.RotateVector(CurrentPalm);
			RotatedPalm = (RotatedPalm - TargetFinger
				* FVector::DotProduct(RotatedPalm, TargetFinger)).GetSafeNormal();
			const FVector ProjectedTargetPalm = (TargetPalm - TargetFinger
				* FVector::DotProduct(TargetPalm, TargetFinger)).GetSafeNormal();
			const float TwistAngle = FMath::Atan2(
				FVector::DotProduct(TargetFinger,
					FVector::CrossProduct(RotatedPalm, ProjectedTargetPalm)),
				FVector::DotProduct(RotatedPalm, ProjectedTargetPalm));
			const FQuat Delta = FQuat(TargetFinger, TwistAngle) * FingerAlignment;
			DesiredRotation = (Delta * CurrentRotation).GetNormalized();
		}
			WristCS.SetRotation(FQuat::Slerp(
				CurrentRotation, DesiredRotation,
				EffectivePalmAlignmentAlpha).GetNormalized());
		}
	}

	const FCompactPoseBoneIndex ShoulderParent =
		Bones.GetParentBoneIndex(ShoulderIndex);
	const FTransform ParentCS = ShoulderParent != INDEX_NONE
		? CSPose.GetComponentSpaceTransform(ShoulderParent)
		: FTransform::Identity;
	const FTransform AuthoredShoulderLocal =
		AuthoredShoulderCS.GetRelativeTransform(ParentCS);
	const FTransform AuthoredElbowLocal =
		AuthoredElbowCS.GetRelativeTransform(AuthoredShoulderCS);
	const FTransform AuthoredWristLocal =
		AuthoredWristCS.GetRelativeTransform(AuthoredElbowCS);
	const FQuat ReferenceShoulderRotation =
		Bones.GetRefPoseTransform(ShoulderIndex).GetRotation();
	const FQuat ReferenceElbowRotation =
		Bones.GetRefPoseTransform(ElbowIndex).GetRotation();
	const FQuat ReferenceWristRotation =
		Bones.GetRefPoseTransform(WristIndex).GetRotation();
	const FVector ShoulderTwistAxis = Bones.GetRefPoseTransform(
		ElbowIndex).GetTranslation().GetSafeNormal();
	const FVector ElbowTwistAxis = Bones.GetRefPoseTransform(
		WristIndex).GetTranslation().GetSafeNormal();
	const FVector WristTwistAxis = FingerAxisInWrist.GetSafeNormal();
	const auto LimitSolvedArm = [this, &Shoulder, &ParentCS,
		&AuthoredShoulderLocal,
		&AuthoredElbowLocal, &AuthoredWristLocal,
		&ReferenceShoulderRotation, &ReferenceElbowRotation,
		&ReferenceWristRotation, &ShoulderTwistAxis,
		&ElbowTwistAxis, &WristTwistAxis](const FTransform& ShoulderComponent,
			const FTransform& ElbowComponent, const FTransform& WristComponent,
			FTransform& ShoulderLocal, FTransform& ElbowLocal,
			FTransform& WristLocal)
	{
		// Limit the hierarchy in order.  After an upstream joint is clamped,
		// recompute the next requested local transform against that limited parent.
		// Otherwise a shoulder clamp silently changes the wrist's world orientation
		// without giving the elbow/wrist their remaining legal chance to compensate.
		ShoulderLocal = ShoulderComponent.GetRelativeTransform(ParentCS);
		const FLimitedJointRotation CorrectionLimitedShoulder =
			LimitLocalJointRotation(
				AuthoredShoulderLocal.GetRotation(), ShoulderLocal.GetRotation(),
				ShoulderTwistAxis, 95.0f, 70.0f);
		FLimitedJointRotation LimitedShoulder = LimitLocalJointRotation(
			ReferenceShoulderRotation, CorrectionLimitedShoulder.Rotation,
			ShoulderTwistAxis, 135.0f, 100.0f);
		LimitedShoulder.bLimited = LimitedShoulder.bLimited
			|| CorrectionLimitedShoulder.bLimited;
		ShoulderLocal.SetRotation(LimitedShoulder.Rotation);
		const FTransform LimitedShoulderComponent = ShoulderLocal * ParentCS;

		const FTransform RequestedElbowLocal =
			ElbowComponent.GetRelativeTransform(LimitedShoulderComponent);
		float BestCost = TNumericLimits<float>::Max();
		FLimitedJointRotation LimitedElbow;
		FLimitedJointRotation LimitedWrist;
		const int32 ArmSideIndex = Shoulder == FName(TEXT("right_shoulder"))
			? 1 : 0;
		// SMPL-X has no dedicated forearm-twist bone, so palm roll has to be shared
		// between the elbow joint and wrist joint. Search the legal forearm range in
		// bone-local space and choose the candidate that leaves the least wrist
		// correction outside its own limits. A small regularizer retains the authored
		// forearm whenever several candidates satisfy the hand equally well.
		for (int32 CandidateIndex = -14; CandidateIndex <= 14; ++CandidateIndex)
		{
			const float CandidateDegrees = CandidateIndex * 5.0f;
			FTransform CandidateElbowLocal = RequestedElbowLocal;
			CandidateElbowLocal.SetRotation((RequestedElbowLocal.GetRotation()
				* FQuat(ElbowTwistAxis,
					FMath::DegreesToRadians(CandidateDegrees))).GetNormalized());
			const FLimitedJointRotation CorrectionLimitedElbow =
				LimitLocalJointRotation(
				AuthoredElbowLocal.GetRotation(), CandidateElbowLocal.GetRotation(),
				ElbowTwistAxis, 105.0f, 70.0f);
			FLimitedJointRotation CandidateElbow = LimitLocalJointRotation(
				ReferenceElbowRotation, CorrectionLimitedElbow.Rotation,
				ElbowTwistAxis, 150.0f, 90.0f);
			CandidateElbow.bLimited = CandidateElbow.bLimited
				|| CorrectionLimitedElbow.bLimited;
			CandidateElbowLocal.SetRotation(CandidateElbow.Rotation);
			const FTransform CandidateElbowComponent =
				CandidateElbowLocal * LimitedShoulderComponent;
			FTransform CandidateWristLocal =
				WristComponent.GetRelativeTransform(CandidateElbowComponent);
			const FLimitedJointRotation CorrectionLimitedWrist =
				LimitLocalJointRotation(
				AuthoredWristLocal.GetRotation(), CandidateWristLocal.GetRotation(),
				WristTwistAxis, 60.0f, 45.0f);
			FLimitedJointRotation CandidateWrist = LimitLocalJointRotation(
				ReferenceWristRotation, CorrectionLimitedWrist.Rotation,
				WristTwistAxis, 70.0f, 55.0f);
			CandidateWrist.bLimited = CandidateWrist.bLimited
				|| CorrectionLimitedWrist.bLimited;
			const float WristLimitErrorDegrees = FMath::RadiansToDegrees(
				CandidateWristLocal.GetRotation().AngularDistance(
					CandidateWrist.Rotation));
			float Cost = FMath::Square(WristLimitErrorDegrees)
				+ 0.01f * FMath::Square(CandidateDegrees);
			// The branch selector and the final output continuity pass must use
			// the same temporal sample.  Keeping a second "last limited" pose
			// here lets a nested contact solve publish a different branch from
			// the pose that was actually rendered on the previous frame.
			if (bReleaseOutputHistoryValid[ArmSideIndex])
			{
				const float ElbowStepDegrees = FMath::RadiansToDegrees(
					LastOutputElbowRotation[ArmSideIndex].AngularDistance(
						CandidateElbow.Rotation));
				const float WristStepDegrees = FMath::RadiansToDegrees(
					LastOutputWristRotation[ArmSideIndex].AngularDistance(
						CandidateWrist.Rotation));
				// The source clip can rotate quickly, but a 30--70 degree local
				// branch change in one frame is never anatomical. Penalize only
				// the excess above 360 deg/s so ordinary authored motion remains
				// unaffected while equivalent twist decompositions stay continuous.
				const float MaximumJointStepDegrees = 360.0f
					* FMath::Max(PoleDeltaSeconds, 1.0f / 120.0f);
				const float ElbowExcess = FMath::Max(
					0.0f, ElbowStepDegrees - MaximumJointStepDegrees);
				const float WristExcess = FMath::Max(
					0.0f, WristStepDegrees - MaximumJointStepDegrees);
				Cost += 20.0f * FMath::Square(ElbowExcess)
					+ 10.0f * FMath::Square(WristExcess);
			}
			if (Cost < BestCost)
			{
				BestCost = Cost;
				ElbowLocal = CandidateElbowLocal;
				WristLocal = CandidateWristLocal;
				LimitedElbow = CandidateElbow;
				LimitedWrist = CandidateWrist;
			}
		}
		WristLocal.SetRotation(LimitedWrist.Rotation);
		FArmJointLimitTelemetry& Telemetry = ArmJointTelemetry[
			ArmSideIndex];
		Telemetry.ShoulderSwingDegrees = LimitedShoulder.SwingDegrees;
		Telemetry.ShoulderTwistDegrees = LimitedShoulder.TwistDegrees;
		Telemetry.ElbowSwingDegrees = LimitedElbow.SwingDegrees;
		Telemetry.ElbowTwistDegrees = LimitedElbow.TwistDegrees;
		Telemetry.WristSwingDegrees = LimitedWrist.SwingDegrees;
		Telemetry.WristTwistDegrees = LimitedWrist.TwistDegrees;
		Telemetry.bLimitActive = LimitedShoulder.bLimited
			|| LimitedElbow.bLimited || LimitedWrist.bLimited;
	};

	// Component-space position blending changes segment lengths at intermediate
	// alphas. Carry blends local rotations and restores reference offsets, so an
	// unreachable target leaves a measurable contact gap rather than stretching.
	if (bConstrainRealBoneLengths)
	{
		FTransform SolvedShoulderLocal;
		FTransform SolvedElbowLocal;
		FTransform SolvedWristLocal;
		if (ElbowParent != ShoulderIndex || WristParent != ElbowIndex)
		{
			// Preserve intermediate articulation. Express the solved component rotations
			// against the actual parents after the upstream IK rotations.
			const FTransform ElbowParentCS = CSPose.GetComponentSpaceTransform(ElbowParent);
			const FTransform WristParentCS = CSPose.GetComponentSpaceTransform(WristParent);
			SolvedShoulderLocal = ShoulderCS.GetRelativeTransform(ParentCS);
			SolvedElbowLocal = ElbowCS.GetRelativeTransform(
				ElbowParentCS.GetRelativeTransform(AuthoredShoulderCS) * ShoulderCS);
			SolvedWristLocal = WristCS.GetRelativeTransform(
				WristParentCS.GetRelativeTransform(AuthoredElbowCS) * ElbowCS);
		}
		else
		{
			LimitSolvedArm(ShoulderCS, ElbowCS, WristCS,
				SolvedShoulderLocal, SolvedElbowLocal, SolvedWristLocal);
		}
		const auto BlendRigidBone = [&Output, &Bones](
			const FCompactPoseBoneIndex Index, const FTransform& Solved,
			const float Alpha)
		{
			FTransform& Local = Output.Pose[Index];
			Local.SetRotation(FQuat::Slerp(
				Local.GetRotation(), Solved.GetRotation(),
				FMath::Clamp(Alpha, 0.0f, 1.0f)).GetNormalized());
			const FTransform& Reference = Bones.GetRefPoseTransform(Index);
			Local.SetTranslation(Reference.GetTranslation());
			Local.SetScale3D(Reference.GetScale3D());
		};
		// A stable task pole selects one continuous two-link solution; it must not
		// bypass the interaction blend. Applying the solved local rotations at full
		// weight for every nonzero task alpha caused both the first reach frame and
		// the final release frame to jump to a different elbow direction. Reference
		// translations below already preserve exact segment lengths at every alpha.
		const float OutputBlendAlpha = FMath::Clamp(ArmIKAlpha, 0.0f, 1.0f);
			BlendRigidBone(ShoulderIndex, SolvedShoulderLocal, OutputBlendAlpha);
			BlendRigidBone(ElbowIndex, SolvedElbowLocal, OutputBlendAlpha);
			BlendRigidBone(WristIndex, SolvedWristLocal, OutputBlendAlpha);
			return true;
	}

	// The historic unconstrained path keeps its component-space chain blend.
	FTransform BlendedShoulderCS;
	FTransform BlendedElbowCS;
	FTransform BlendedWristCS;
	BlendedShoulderCS.Blend(AuthoredShoulderCS, ShoulderCS, ArmIKAlpha);
	BlendedElbowCS.Blend(AuthoredElbowCS, ElbowCS, ArmIKAlpha);
	BlendedWristCS.Blend(AuthoredWristCS, WristCS, ArmIKAlpha);
	ShoulderCS = BlendedShoulderCS;
	ElbowCS = BlendedElbowCS;
	WristCS = BlendedWristCS;

	FTransform SolvedShoulderLocal;
	FTransform SolvedElbowLocal;
	FTransform SolvedWristLocal;
	LimitSolvedArm(ShoulderCS, ElbowCS, WristCS,
		SolvedShoulderLocal, SolvedElbowLocal, SolvedWristLocal);
	Output.Pose[ShoulderIndex] = SolvedShoulderLocal;
	Output.Pose[ElbowIndex] = SolvedElbowLocal;
	Output.Pose[WristIndex] = SolvedWristLocal;
	return true;
}

void FHumanoidInteractionAnimInstanceProxy::ApplyFinalArmContinuity(
	FPoseContext& Output)
{
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	const auto LimitOutputRotation = [](const FQuat& Previous,
		FQuat& Current, const float MaxRadians)
	{
		const float Angle = Previous.AngularDistance(Current);
		if (Angle > MaxRadians && MaxRadians > KINDA_SMALL_NUMBER)
		{
			Current = FQuat::Slerp(Previous, Current,
				MaxRadians / Angle).GetNormalized();
		}
	};
	const float MaxStepDegrees = FMath::Lerp(
		2.0f, 4.0f, FMath::Clamp(InteractionReleaseAlpha, 0.0f, 1.0f));
	const float MaxStepRadians = FMath::DegreesToRadians(MaxStepDegrees);
	if (LastOutputAncestorRotations.Num() != Output.Pose.GetNumBones())
	{
		LastOutputAncestorRotations.SetNum(Output.Pose.GetNumBones());
		LastOutputAncestorHistoryValid.Init(0, Output.Pose.GetNumBones());
		for (FQuat& Rotation : LastOutputAncestorRotations)
			Rotation = FQuat::Identity;
	}
	// Build one shared list of torso/collar ancestors for both arms.  The old
	// per-arm parent/grandparent filters wrote shared spine bones twice, and did
	// not cover spine1/spine2.  A single root-to-shoulder pass makes the visible
	// shoulder chain obey one temporal writer.
	TArray<FCompactPoseBoneIndex> ArmAncestors;
	const auto AddArmAncestors = [this, &Bones, &ArmAncestors](
		const FCompactPoseBoneIndex Shoulder)
	{
		if (Shoulder == INDEX_NONE) return;
		FCompactPoseBoneIndex Bone = Bones.GetParentBoneIndex(Shoulder);
		while (Bone != INDEX_NONE)
		{
			const int32 MeshIndex = Bones.MakeMeshPoseIndex(Bone).GetInt();
			const FName Name = Bones.GetReferenceSkeleton().GetBoneName(MeshIndex);
			if (MotionRootBones.Contains(Name) || MeshIndex == 0) break;
			ArmAncestors.AddUnique(Bone);
			Bone = Bones.GetParentBoneIndex(Bone);
		}
	};
	const auto ApplyArm = [&](const int32 Side)
	{
		const TCHAR* Prefix = Side == 0 ? TEXT("left") : TEXT("right");
		const bool bEnabled = Side == 0 ? bLeftHandEnabled : bRightHandEnabled;
		if (!bEnabled)
		{
			bReleaseOutputHistoryValid[Side] = false;
			ReleaseOutputHistorySerial[Side] = 0;
			return;
		}
		FBoneReference ShoulderRef(FName(*FString::Printf(TEXT("%s_shoulder"), Prefix)));
		FBoneReference ElbowRef(FName(*FString::Printf(TEXT("%s_elbow"), Prefix)));
		FBoneReference WristRef(FName(*FString::Printf(TEXT("%s_wrist"), Prefix)));
		ShoulderRef.Initialize(Bones);
		ElbowRef.Initialize(Bones);
		WristRef.Initialize(Bones);
		const FCompactPoseBoneIndex Shoulder = ShoulderRef.GetCompactPoseIndex(Bones);
		const FCompactPoseBoneIndex Elbow = ElbowRef.GetCompactPoseIndex(Bones);
		const FCompactPoseBoneIndex Wrist = WristRef.GetCompactPoseIndex(Bones);
		if (Shoulder == INDEX_NONE || Elbow == INDEX_NONE || Wrist == INDEX_NONE)
		{
			bReleaseOutputHistoryValid[Side] = false;
			ReleaseOutputHistorySerial[Side] = 0;
			return;
		}

		if (bInteractionReleaseBlend && bReleaseOutputHistoryValid[Side])
		{
			FQuat ShoulderRotation = Output.Pose[Shoulder].GetRotation();
			FQuat ElbowRotation = Output.Pose[Elbow].GetRotation();
			FQuat WristRotation = Output.Pose[Wrist].GetRotation();
			LimitOutputRotation(LastOutputShoulderRotation[Side],
				ShoulderRotation, MaxStepRadians);
			LimitOutputRotation(LastOutputElbowRotation[Side],
				ElbowRotation, MaxStepRadians);
			LimitOutputRotation(LastOutputWristRotation[Side],
				WristRotation, MaxStepRadians);
			Output.Pose[Shoulder].SetRotation(ShoulderRotation);
			Output.Pose[Elbow].SetRotation(ElbowRotation);
			Output.Pose[Wrist].SetRotation(WristRotation);
		}

		// Publish both continuity histories once, after every procedural contact
		// pass has finished. Nested SolveArm calls never mutate these values.
		LastOutputShoulderRotation[Side] = Output.Pose[Shoulder].GetRotation();
		LastOutputElbowRotation[Side] = Output.Pose[Elbow].GetRotation();
		LastOutputWristRotation[Side] = Output.Pose[Wrist].GetRotation();
		bReleaseOutputHistoryValid[Side] = true;
		ReleaseOutputHistorySerial[Side] = PoleUpdateSerial;
	};

	ApplyArm(0);
	ApplyArm(1);
	for (int32 Side = 0; Side < 2; ++Side)
	{
		const bool bEnabled = Side == 0 ? bLeftHandEnabled : bRightHandEnabled;
		if (!bEnabled) continue;
		const TCHAR* Prefix = Side == 0 ? TEXT("left") : TEXT("right");
		FBoneReference ShoulderRef(FName(*FString::Printf(TEXT("%s_shoulder"), Prefix)));
		ShoulderRef.Initialize(Bones);
		AddArmAncestors(ShoulderRef.GetCompactPoseIndex(Bones));
	}
	for (const FCompactPoseBoneIndex Ancestor : ArmAncestors)
	{
		const int32 Index = Ancestor.GetInt();
		if (Index < 0 || Index >= LastOutputAncestorRotations.Num()) continue;
		FQuat Rotation = Output.Pose[Ancestor].GetRotation();
		if (bInteractionReleaseBlend && LastOutputAncestorHistoryValid[Index])
			LimitOutputRotation(LastOutputAncestorRotations[Index],
				Rotation, MaxStepRadians / FMath::Max(1, ArmAncestors.Num()));
		Output.Pose[Ancestor].SetRotation(Rotation);
		LastOutputAncestorRotations[Index] = Rotation;
		LastOutputAncestorHistoryValid[Index] = 1;
	}
}


