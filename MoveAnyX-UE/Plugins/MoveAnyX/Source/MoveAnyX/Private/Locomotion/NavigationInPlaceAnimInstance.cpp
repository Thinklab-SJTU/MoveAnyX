// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "NavigationInPlaceAnimInstance.h"
#include "NavigationFootLock.h"
#include "HumanoidRig.h"

#include "Algo/Find.h"
#include "Animation/AnimSequence.h"
#include "Animation/AnimationAsset.h"
#include "Animation/AnimationPoseData.h"
#include "Animation/BoneReference.h"
#include "Animation/Skeleton.h"
#include "AnimationRuntime.h"
#include "TwoBoneIK.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "GameFramework/Actor.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "HAL/IConsoleManager.h"

namespace
{
TAutoConsoleVariable<int32> CVarNavigationSoleTrace(TEXT("MoveAnyX.Navigation.TraceSoles"), 0,
	TEXT("Collect sole heights before and after each flat-navigation pose stage."));

FName ResolveNavigationBone(const FBoneContainer& Bones, FName Role)
{
	const USkeletalMesh* Mesh = Bones.GetSkeletalMeshAsset();
	return Mesh ? HumanoidRig::ResolveBone(*Mesh, Role)
		: HumanoidRig::ResolveBone(Bones.GetReferenceSkeleton(), Role);
}

struct FContactBoneReference : FBoneReference
{
	using FBoneReference::FBoneReference;
	void Initialize(const FBoneContainer& Bones)
	{
		BoneName = ResolveNavigationBone(Bones, BoneName);
		FBoneReference::Initialize(Bones);
	}
};

TOptional<double> LowestSoleZ(const FPoseContext& Output, FCSPose<FCompactPose>& Pose,
	const FTransform& MeshWorld, const TArray<NavigationFootLock::FSoleSample>& Samples)
{
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	TOptional<double> Result;
	for (const auto& Sample : Samples)
	{
		FVector Position = FVector::ZeroVector;
		float Weight = 0.f;
		for (const auto& Influence : Sample.Weights)
		{
			FBoneReference Bone(Influence.Bone);
			Bone.Initialize(Bones);
			const FCompactPoseBoneIndex Index = Bone.GetCompactPoseIndex(Bones);
			if (Index == INDEX_NONE) continue;
			Position += Pose.GetComponentSpaceTransform(Index).TransformPosition(Influence.Local)
				* Influence.Weight;
			Weight += Influence.Weight;
		}
		if (Weight < 0.999f) continue;
		const double Z = MeshWorld.TransformPosition(Position / Weight).Z;
		if (!Result || Z < Result.GetValue()) Result = Z;
	}
	return Result;
}

using NavigationFootLock::SampleSequenceBoneComponent;
}

void UNavigationInPlaceAnimInstance::RequestPoseBlendFromSnapshot(
	const FPoseSnapshot& Snapshot, const float DurationSeconds,
	const bool bInBlendRootAndPelvis, const bool bInBlendPelvisTranslation,
	const bool bInPreserveFootLocks, const bool bInRebasedEntryPose,
	const TOptional<double> GroundedSourcePelvisZ)
{
	ExternalBlendSourceSnapshot = Snapshot;
	bBlendRootAndPelvis = bInBlendRootAndPelvis;
	bBlendPelvisTranslation = bInBlendPelvisTranslation;
	bRebasedEntryPose = bInRebasedEntryPose;
	bPreserveFootLocksDuringPoseBlend = bInPreserveFootLocks;
	PoseBlendSourcePelvisZ = GroundedSourcePelvisZ;
	PoseBlendDurationSeconds = FMath::Max(DurationSeconds, 0.0f);
	++PoseBlendSerial;
}

bool UNavigationInPlaceAnimInstance::ConfigureUpperBodyOverlay(
	UAnimSequence* Animation,
	const float StartTimeSeconds,
	const float EndTimeSeconds,
	const float PlayRate,
	const float BlendInSeconds,
	const float LoopBlendSeconds,
	const FName UpperBodyRoot)
{
	if (!IsValid(Animation) || Animation->GetPlayLength() <= KINDA_SMALL_NUMBER)
	{
		return false;
	}
	const float ClampedStart = FMath::Clamp(
		StartTimeSeconds, 0.0f, Animation->GetPlayLength());
	const float RequestedEnd = EndTimeSeconds > ClampedStart
		? EndTimeSeconds : Animation->GetPlayLength();
	const float ClampedEnd = FMath::Clamp(
		RequestedEnd, ClampedStart, Animation->GetPlayLength());
	if (ClampedEnd - ClampedStart <= KINDA_SMALL_NUMBER)
	{
		return false;
	}
	UpperBodyAnimation = Animation;
	UpperBodyStartTimeSeconds = ClampedStart;
	UpperBodyEndTimeSeconds = ClampedEnd;
	UpperBodyPlayRate = FMath::Max(PlayRate, KINDA_SMALL_NUMBER);
	UpperBodyBlendSeconds = FMath::Max(BlendInSeconds, 0.0f);
	UpperBodyLoopBlendSeconds = FMath::Clamp(
		LoopBlendSeconds, 0.0f, (ClampedEnd - ClampedStart) * 0.5f);
	UpperBodyRootBone = UpperBodyRoot.IsNone() ? FName(TEXT("spine1")) : UpperBodyRoot;
	bUpperBodyOverlayEnabled = true;
	++UpperBodyOverlaySerial;
	return true;
}

void UNavigationInPlaceAnimInstance::ClearUpperBodyOverlay(const float BlendOutSeconds)
{
	UpperBodyBlendSeconds = FMath::Max(BlendOutSeconds, 0.0f);
	bUpperBodyOverlayEnabled = false;
	++UpperBodyOverlaySerial;
}

bool UNavigationInPlaceAnimInstance::ConfigureHandContactIK(
	AActor* Target, const FVector& LeftContactLocal,
	const FVector& RightContactLocal, const float Alpha)
{
	if (!IsValid(Target))
	{
		return false;
	}
	HandContactTarget = Target;
	LeftHandContactLocal = LeftContactLocal;
	RightHandContactLocal = RightContactLocal;
	for (auto& Rotation : GripWristLocalRotations) Rotation.Reset();
	GripBoxHalfExtentCm = FVector::ZeroVector;
	bHandSurfaceConstraintEnabled = false;
	HandSurfaceClearanceCm = 0.0f;
	HandContactIKAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	bHandContactIKEnabled = true;
	RefreshHandContactIKTargets();
	return true;
}

bool UNavigationInPlaceAnimInstance::ConfigureRigidHandGrip(AActor* Target,
	const FVector& LeftWristLocal, const FVector& RightWristLocal,
	const FRotator& LeftWristRotationLocal, const FRotator& RightWristRotationLocal,
	const FVector& BoxHalfExtentCm)
{
	if (!IsValid(Target) || LeftWristLocal.ContainsNaN() || RightWristLocal.ContainsNaN()
		|| LeftWristRotationLocal.ContainsNaN() || RightWristRotationLocal.ContainsNaN()
		|| BoxHalfExtentCm.ContainsNaN() || BoxHalfExtentCm.GetMin() < 0.0
		|| Target->GetActorScale3D().GetAbsMin() <= SMALL_NUMBER)
	{
		return false;
	}
	// The box offsets are measured in centimetres. Existing IK targets are in
	// scaled actor-local coordinates, so remove the proxy mesh's scale once.
	const FVector InverseScale = Target->GetActorScale3D().Reciprocal();
	if (!ConfigureHandContactIK(Target, LeftWristLocal * InverseScale,
		RightWristLocal * InverseScale, 1.0f))
	{
		return false;
	}
	GripWristLocalRotations[0] = LeftWristRotationLocal.Quaternion();
	GripWristLocalRotations[1] = RightWristRotationLocal.Quaternion();
	GripBoxHalfExtentCm = BoxHalfExtentCm;
	return true;
}

bool UNavigationInPlaceAnimInstance::ConfigureHandSurfaceContactIK(
	AActor* Target, const FVector& LeftContactLocal,
	const FVector& RightContactLocal, const FVector& LeftSurfacePointLocal,
	const FVector& LeftSurfaceNormalLocal, const FVector& RightSurfacePointLocal,
	const FVector& RightSurfaceNormalLocal, const float SurfaceClearanceCm,
	const float Alpha)
{
	if (!IsValid(Target) || LeftSurfaceNormalLocal.IsNearlyZero()
		|| RightSurfaceNormalLocal.IsNearlyZero())
	{
		return false;
	}
	HandContactTarget = Target;
	LeftHandContactLocal = LeftContactLocal;
	RightHandContactLocal = RightContactLocal;
	for (auto& Rotation : GripWristLocalRotations) Rotation.Reset();
	LeftHandSurfacePointLocal = LeftSurfacePointLocal;
	RightHandSurfacePointLocal = RightSurfacePointLocal;
	LeftHandSurfaceNormalLocal = LeftSurfaceNormalLocal.GetSafeNormal();
	RightHandSurfaceNormalLocal = RightSurfaceNormalLocal.GetSafeNormal();
	// A negative clearance models the distance from a tracked bone centre to the
	// visible skin.  Without this allowance the skeleton can be mathematically
	// outside the object while the rendered hand visibly floats beside it.
	HandSurfaceClearanceCm = FMath::Clamp(SurfaceClearanceCm, -5.0f, 20.0f);
	HandContactIKAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	bHandSurfaceConstraintEnabled = true;
	bHandContactIKEnabled = true;
	RefreshHandContactIKTargets();
	return true;
}

void UNavigationInPlaceAnimInstance::SetHandContactIKAlpha(const float Alpha)
{
	HandContactIKAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	RefreshHandContactIKTargets();
}

void UNavigationInPlaceAnimInstance::ClearHandContactIK()
{
	bHandContactIKEnabled = false;
	bHandSurfaceConstraintEnabled = false;
	HandContactIKAlpha = 0.0f;
	HandContactTarget.Reset();
	for (auto& Rotation : GripWristLocalRotations) Rotation.Reset();
	GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>().SetHandContactTargets(
		false, FVector::ZeroVector, FVector::ZeroVector, 0.0f);
}

bool UNavigationInPlaceAnimInstance::ConfigureFingerGripTargets(
	AActor* Target, const TArray<FVector>& LeftTargetsLocal,
	const TArray<FVector>& RightTargetsLocal,
	const FVector& LeftSurfaceNormalLocal,
	const FVector& RightSurfaceNormalLocal,
	const FVector& BoxCenterLocal, const FVector& BoxHalfExtentCm,
	const float Alpha,
	const bool bAlignWrist)
{
	if (!IsValid(Target) || LeftTargetsLocal.Num() != 5
		|| RightTargetsLocal.Num() != 5
		|| LeftSurfaceNormalLocal.IsNearlyZero()
		|| RightSurfaceNormalLocal.IsNearlyZero()
		|| BoxHalfExtentCm.GetMin() <= KINDA_SMALL_NUMBER)
	{
		return false;
	}
	// The target points are captured in prop space at grasp acquisition. Calls
	// made while the box moves must not feed solved finger positions back into
	// their own targets; PreUpdate already carries these cached points with the
	// prop transform.
	if (bFingerGripTargetsEnabled && FingerGripTarget.Get() == Target
		&& LeftFingerGripTargetsLocal.Num() == 5
		&& RightFingerGripTargetsLocal.Num() == 5
		&& bFingerGripAlignWrist == bAlignWrist)
	{
		return true;
	}
	FingerGripTarget = Target;
	LeftFingerGripTargetsLocal = LeftTargetsLocal;
	RightFingerGripTargetsLocal = RightTargetsLocal;
	LeftFingerGripSurfaceNormalLocal = LeftSurfaceNormalLocal.GetSafeNormal();
	RightFingerGripSurfaceNormalLocal = RightSurfaceNormalLocal.GetSafeNormal();
	FingerGripBoxCenterLocal = BoxCenterLocal;
	FingerGripBoxHalfExtentCm = BoxHalfExtentCm;
	FingerGripAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	bFingerGripTargetsEnabled = FingerGripAlpha > KINDA_SMALL_NUMBER;
	bFingerGripAlignWrist = bAlignWrist;
	if (USkeletalMeshComponent* Mesh = GetSkelMeshComponent())
	{
		const FTransform TargetWorld = Target->GetActorTransform();
		const FTransform ComponentWorld = Mesh->GetComponentTransform();
		TArray<FVector> LeftTargetsComponent;
		TArray<FVector> RightTargetsComponent;
		LeftTargetsComponent.Reserve(5);
		RightTargetsComponent.Reserve(5);
		for (int32 Finger = 0; Finger < 5; ++Finger)
		{
			LeftTargetsComponent.Add(ComponentWorld.InverseTransformPosition(
				TargetWorld.TransformPosition(LeftTargetsLocal[Finger])));
			RightTargetsComponent.Add(ComponentWorld.InverseTransformPosition(
				TargetWorld.TransformPosition(RightTargetsLocal[Finger])));
		}
		GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>()
			.SetFingerGripTargets(bFingerGripTargetsEnabled,
				LeftTargetsComponent, RightTargetsComponent,
				ComponentWorld.InverseTransformVectorNoScale(
					TargetWorld.TransformVectorNoScale(
						LeftFingerGripSurfaceNormalLocal)).GetSafeNormal(),
				ComponentWorld.InverseTransformVectorNoScale(
					TargetWorld.TransformVectorNoScale(
						RightFingerGripSurfaceNormalLocal)).GetSafeNormal(),
				ComponentWorld.InverseTransformPosition(
					TargetWorld.TransformPosition(FingerGripBoxCenterLocal)),
				ComponentWorld.InverseTransformVectorNoScale(
					TargetWorld.TransformVectorNoScale(FVector::ForwardVector)).GetSafeNormal(),
				ComponentWorld.InverseTransformVectorNoScale(
					TargetWorld.TransformVectorNoScale(FVector::RightVector)).GetSafeNormal(),
				ComponentWorld.InverseTransformVectorNoScale(
					TargetWorld.TransformVectorNoScale(FVector::UpVector)).GetSafeNormal(),
				FingerGripBoxHalfExtentCm,
				FingerGripAlpha, bFingerGripAlignWrist);
	}
	return true;
}

void UNavigationInPlaceAnimInstance::ClearFingerGripTargets()
{
	bFingerGripTargetsEnabled = false;
	bFingerGripAlignWrist = true;
	FingerGripAlpha = 0.0f;
	FingerGripTarget.Reset();
	LeftFingerGripTargetsLocal.Reset();
	RightFingerGripTargetsLocal.Reset();
	FingerGripBoxCenterLocal = FVector::ZeroVector;
	FingerGripBoxHalfExtentCm = FVector::ZeroVector;
	GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>()
		.SetFingerGripTargets(false, {}, {}, FVector::ZeroVector,
			FVector::ZeroVector, FVector::ZeroVector,
			FVector::ForwardVector, FVector::RightVector, FVector::UpVector,
			FVector::ZeroVector, 0.0f, true);
}

void UNavigationInPlaceAnimInstance::RefreshHandContactIKTargets()
{
	USkeletalMeshComponent* Mesh = GetSkelMeshComponent();
	AActor* Target = HandContactTarget.Get();
	if (!bHandContactIKEnabled || !IsValid(Target) || !IsValid(Mesh))
	{
		GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>().SetHandContactTargets(
			false, FVector::ZeroVector, FVector::ZeroVector, 0.0f);
		return;
	}
	const FTransform TargetWorld = Target->GetActorTransform();
	const FTransform ComponentWorld = Mesh->GetComponentTransform();
	GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>().SetHandContactTargets(
		true,
		ComponentWorld.InverseTransformPosition(
			TargetWorld.TransformPosition(LeftHandContactLocal)),
		ComponentWorld.InverseTransformPosition(
			TargetWorld.TransformPosition(RightHandContactLocal)),
		HandContactIKAlpha, bHandSurfaceConstraintEnabled,
		ComponentWorld.InverseTransformPosition(
			TargetWorld.TransformPosition(LeftHandSurfacePointLocal)),
		ComponentWorld.InverseTransformVectorNoScale(
			TargetWorld.TransformVectorNoScale(LeftHandSurfaceNormalLocal)).GetSafeNormal(),
		ComponentWorld.InverseTransformPosition(
			TargetWorld.TransformPosition(RightHandSurfacePointLocal)),
		ComponentWorld.InverseTransformVectorNoScale(
			TargetWorld.TransformVectorNoScale(RightHandSurfaceNormalLocal)).GetSafeNormal(),
		HandSurfaceClearanceCm);
}

void FNavigationInPlaceAnimInstanceProxy::SetHandContactTargets(
	const bool bEnabled, const FVector& LeftTargetComponent,
	const FVector& RightTargetComponent, const float Alpha,
	const bool bSurfaceConstraintEnabled,
	const FVector& LeftSurfacePointComponent,
	const FVector& LeftSurfaceNormalComponent,
	const FVector& RightSurfacePointComponent,
	const FVector& RightSurfaceNormalComponent,
	const float SurfaceClearanceCm)
{
	bHandContactIKEnabled = bEnabled && Alpha > KINDA_SMALL_NUMBER;
	LeftHandContactComponent = LeftTargetComponent;
	RightHandContactComponent = RightTargetComponent;
	bHandSurfaceConstraintEnabled = bSurfaceConstraintEnabled;
	LeftHandSurfacePointComponent = LeftSurfacePointComponent;
	RightHandSurfacePointComponent = RightSurfacePointComponent;
	LeftHandSurfaceNormalComponent = LeftSurfaceNormalComponent.GetSafeNormal();
	RightHandSurfaceNormalComponent = RightSurfaceNormalComponent.GetSafeNormal();
	HandSurfaceClearanceCm = FMath::Clamp(SurfaceClearanceCm, -5.0f, 20.0f);
	HandContactIKAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
}

void FNavigationInPlaceAnimInstanceProxy::SetFingerGripTargets(
	const bool bEnabled, const TArray<FVector>& LeftTargetsComponent,
	const TArray<FVector>& RightTargetsComponent,
	const FVector& LeftSurfaceNormalComponent,
	const FVector& RightSurfaceNormalComponent,
	const FVector& BoxCenterComponent,
	const FVector& BoxAxisXComponent,
	const FVector& BoxAxisYComponent,
	const FVector& BoxAxisZComponent,
	const FVector& BoxHalfExtentCm, const float Alpha,
	const bool bAlignWrist)
{
	bFingerGripTargetsEnabled = bEnabled && LeftTargetsComponent.Num() == 5
		&& RightTargetsComponent.Num() == 5 && Alpha > KINDA_SMALL_NUMBER;
	FingerGripAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	bFingerGripAlignWrist = bAlignWrist;
	FingerGripSurfaceNormalComponent[0] = LeftSurfaceNormalComponent.GetSafeNormal();
	FingerGripSurfaceNormalComponent[1] = RightSurfaceNormalComponent.GetSafeNormal();
	FingerGripBoxCenterComponent = BoxCenterComponent;
	FingerGripBoxAxesComponent[0] = BoxAxisXComponent.GetSafeNormal();
	FingerGripBoxAxesComponent[1] = BoxAxisYComponent.GetSafeNormal();
	FingerGripBoxAxesComponent[2] = BoxAxisZComponent.GetSafeNormal();
	FingerGripBoxHalfExtentCm = BoxHalfExtentCm;
	bFingerGripBoxValid = BoxHalfExtentCm.GetMin() > KINDA_SMALL_NUMBER
		&& !FingerGripBoxAxesComponent[0].IsNearlyZero()
		&& !FingerGripBoxAxesComponent[1].IsNearlyZero()
		&& !FingerGripBoxAxesComponent[2].IsNearlyZero();
	if (!bFingerGripTargetsEnabled)
	{
		return;
	}
	for (int32 Finger = 0; Finger < 5; ++Finger)
	{
		FingerGripTargetsComponent[0][Finger] = LeftTargetsComponent[Finger];
		FingerGripTargetsComponent[1][Finger] = RightTargetsComponent[Finger];
	}
}

bool UNavigationInPlaceAnimInstance::IsPushReleaseComplete() const
{
	return GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>().IsPushReleaseComplete();
}

float UNavigationInPlaceAnimInstance::GetUpperBodyTimeSeconds() const
{
	return GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>()
		.GetUpperBodyTimeSeconds();
}

bool UNavigationInPlaceAnimInstance::IsLeftFootPlanted() const
{
	return GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>()
		.IsLeftFootPlanted();
}

bool UNavigationInPlaceAnimInstance::IsRightFootPlanted() const
{
	return GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>()
		.IsRightFootPlanted();
}

float UNavigationInPlaceAnimInstance::GetLeftFootLockErrorCm() const
{
	return GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>()
		.GetLeftFootLockErrorCm();
}

float UNavigationInPlaceAnimInstance::GetRightFootLockErrorCm() const
{
	return GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>()
		.GetRightFootLockErrorCm();
}

float UNavigationInPlaceAnimInstance::GetMaxFootLockErrorCm() const
{
	return GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>()
		.GetMaxFootLockErrorCm();
}

TArray<float> UNavigationInPlaceAnimInstance::GetFlatFloorSoleClearancesCm() const
{
	return GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>().GetFlatFloorSoleClearancesCm();
}

TArray<float> UNavigationInPlaceAnimInstance::GetFlatFloorSoleTraceCm() const
{
	return GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>().GetFlatFloorSoleTraceCm();
}

TArray<FVector> UNavigationInPlaceAnimInstance::GetLowerBodyNavigationTrace() const
{
	return GetProxyOnGameThread<FNavigationInPlaceAnimInstanceProxy>().GetLowerBodyNavigationTrace();
}

FAnimInstanceProxy* UNavigationInPlaceAnimInstance::CreateAnimInstanceProxy()
{
	return new FNavigationInPlaceAnimInstanceProxy(this);
}

FName UNavigationInPlaceAnimInstance::ResolvePelvisBone(const USkeletalMesh& Mesh, FName Binding)
{
	if (!Binding.IsNone()) return Mesh.GetRefSkeleton().FindBoneIndex(Binding) != INDEX_NONE ? Binding : NAME_None;
	return HumanoidRig::ResolveBone(Mesh, TEXT("pelvis"));
}

void FNavigationInPlaceAnimInstanceProxy::PreUpdate(
	UAnimInstance* InAnimInstance, const float DeltaSeconds)
{
	FAnimSingleNodeInstanceProxy::PreUpdate(InAnimInstance, DeltaSeconds);
	UNavigationInPlaceAnimInstance* Instance =
		Cast<UNavigationInPlaceAnimInstance>(InAnimInstance);
	if (!Instance) return;
	ClipYawRotation = Instance->ClipYawOffset;
	FootLockDeltaSeconds = FMath::Max(DeltaSeconds, 0.0f);
	const USkeletalMeshComponent* Mesh = Instance->GetSkelMeshComponent();
	USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	bGroundClipOrigin = Instance->bGroundClipOrigin;
	if (!bGroundClipOrigin) GroundedClipOriginOffsetCm.Reset();
	PelvisBone = Asset ? UNavigationInPlaceAnimInstance::ResolvePelvisBone(*Asset, Instance->PelvisBinding) : NAME_None;
	MotionRootBones = Asset ? HumanoidRig::ResolveMotionRootCandidates(*Asset) : TArray<FName>();
	if (!PelvisBone.IsNone()) MotionRootBones.AddUnique(PelvisBone);
	FlatFloorZ.Reset();
	bFootLockComponentReady = Mesh != nullptr;
	if (Mesh)
	{
		FootLockComponentWorld = Mesh->GetComponentTransform();
		if (const AActor* Owner = Mesh->GetOwner()) FootLockForwardWorld = Owner->GetActorForwardVector();
		const ACharacter* Character = Cast<ACharacter>(Mesh->GetOwner());
		if (Instance->bFlatFloorCorrectionEnabled && Character)
		{
			const UCharacterMovementComponent* Movement = Character->GetCharacterMovement();
			if (Movement && Movement->IsMovingOnGround() && Movement->CurrentFloor.IsWalkableFloor())
			{
				const FHitResult& Floor = Movement->CurrentFloor.HitResult;
				if (Floor.ImpactNormal.Z >= 0.98) FlatFloorZ = Floor.ImpactPoint.Z;
			}
		}
	}
	const UAnimationAsset* CurrentFootLockAnimation = Instance->GetCurrentAsset();
	if (CurrentFootLockAnimation != FootLockAnimation)
	{
		const bool bPoseBlendPending =
			Instance->PoseBlendSerial != ActivePoseBlendSerial;
		const bool bHasActiveFootLock =
			FootLocks[0].bPlanted || FootLocks[1].bPlanted
			|| FootLocks[0].Alpha > KINDA_SMALL_NUMBER
			|| FootLocks[1].Alpha > KINDA_SMALL_NUMBER;
		FootLockAnimation = CurrentFootLockAnimation;
		GroundedClipOriginOffsetCm.Reset();
		PreviousBaseSampleTimeSeconds = -1.0f;
		BaseLoopBlendElapsedSeconds = BaseLoopBlendSeconds;
		BaseLoopSourcePose.Reset();
		LastBaseLoopPose.Reset();
		// A locomotion asset switch and its pose blend describe one continuous
		// movement. Preserve the world-space support anchors across that switch;
		// clearing them here creates the most visible sliding in walk/turn blends.
		// Unrelated asset changes still receive the normal clean reset/warmup.
		const bool bPreserveForPoseBlend = bPoseBlendPending
			&& Instance->bPreserveFootLocksDuringPoseBlend;
		bResetFootLocks = !bPreserveForPoseBlend;
		FootLockWarmupFrames = bPreserveForPoseBlend ? 0 : 2;
		for (int32 FootIndex = 0; FootIndex < 2; ++FootIndex)
		{
			FootLockLegs[FootIndex] = {};
			bFootContact[FootIndex] = false;
			bHasFootPlantCurve[FootIndex] = false;
			FootContactEnterZ[FootIndex] = 0.0f;
			FootContactExitZ[FootIndex] = 0.0f;
		}
		if (const UAnimSequence* Sequence =
			Cast<UAnimSequence>(CurrentFootLockAnimation))
		{
			for (int32 FootIndex = 0; Asset && FootIndex < 2; ++FootIndex)
			{
				const auto Leg = HumanoidRig::ResolveLeg(*Asset, FootIndex == 0);
				if (Leg.IsValid()) FootLockLegs[FootIndex] = {Leg.Hip, Leg.Knee, Leg.Ankle};
			}
			const FName Curves[2] = {TEXT("footplant_l"), TEXT("footplant_r")};
			constexpr int32 CalibrationSamples = 128;
			float MinimumZ[2] = {TNumericLimits<float>::Max(), TNumericLimits<float>::Max()};
			float MaximumZ[2] = {-TNumericLimits<float>::Max(), -TNumericLimits<float>::Max()};
			for (int32 SampleIndex = 0; SampleIndex < CalibrationSamples; ++SampleIndex)
			{
				const double Time = Sequence->GetPlayLength()
					* SampleIndex / static_cast<double>(CalibrationSamples - 1);
				for (int32 FootIndex = 0; FootIndex < 2; ++FootIndex)
				{
					if (FootLockLegs[FootIndex].Foot.IsNone()) continue;
					const float Z = SampleSequenceBoneComponent(
						Sequence, FootLockLegs[FootIndex].Foot, Time).GetLocation().Z;
					MinimumZ[FootIndex] = FMath::Min(MinimumZ[FootIndex], Z);
					MaximumZ[FootIndex] = FMath::Max(MaximumZ[FootIndex], Z);
					bHasFootPlantCurve[FootIndex] |= Sequence->EvaluateCurveData(
						Curves[FootIndex], FAnimExtractContext(Time), false) >= 0.5f;
				}
			}
			for (int32 FootIndex = 0; FootIndex < 2; ++FootIndex)
			{
				if (FootLockLegs[FootIndex].Foot.IsNone()) continue;
				const float LiftRange = FMath::Max(
					MaximumZ[FootIndex] - MinimumZ[FootIndex], 0.1f);
				// Legacy clips have no authored footplant curve.  Keep a small
				// low part of the ankle trajectory. The former hysteresis held the
				// foot after toe-off and eventually asked the two-bone chain to reach
				// an impossible anchor. Acquire and release at the same low threshold:
				// full support stays locked while the first upward swing frame is free.
				FootContactEnterZ[FootIndex] =
					MinimumZ[FootIndex] + LiftRange * 0.25f;
				FootContactExitZ[FootIndex] =
					MinimumZ[FootIndex] + LiftRange * 0.25f;

				// A planted foot is a measured world-space constraint, not a
				// predicted landing target.  Anchoring ahead of the evaluated ankle
				// makes the support leg chase the capsule and eventually exceed its
				// reachable workspace, which appears as sliding late in stance.
			}
		}
	}
	else if (FootLockWarmupFrames > 0)
	{
		--FootLockWarmupFrames;
	}
	if (Asset != FootSurfaceMesh.Get() || SurfaceBones[0] != FootLockLegs[0].Foot
		|| SurfaceBones[1] != FootLockLegs[1].Foot)
	{
		FootSurfaceMesh = Asset;
		for (int32 Side = 0; Side < 2; ++Side)
		{
			SurfaceBones[Side] = FootLockLegs[Side].Foot;
			SoleSamples[Side].Reset();
			if (Asset && !SurfaceBones[Side].IsNone())
			{
				SoleSamples[Side] = NavigationFootLock::BuildSoleSamples(*Asset, SurfaceBones[Side]);
                if (SoleSamples[Side].IsEmpty())
                {
                    const auto Leg = HumanoidRig::ResolveLeg(*Asset, Side == 0);
                    if (const auto Point = HumanoidRig::ResolveSolePoint(*Asset, Side == 0, Leg))
                        SoleSamples[Side].AddDefaulted_GetRef().Weights.Add({Leg.Ankle, *Point, 1.0f});
                }
			}
		}
	}
	if (const UAnimSequence* Sequence = Cast<UAnimSequence>(FootLockAnimation))
	{
		const FName Curves[2] = {TEXT("footplant_l"), TEXT("footplant_r")};
		const double Time = Instance->GetCurrentTime();
		for (int32 FootIndex = 0; FootIndex < 2; ++FootIndex)
		{
			if (FootLockLegs[FootIndex].Foot.IsNone()) continue;
			if (bHasFootPlantCurve[FootIndex])
			{
				bFootContact[FootIndex] = Sequence->EvaluateCurveData(
					Curves[FootIndex], FAnimExtractContext(Time), false) >= 0.5f;
			}
			else
			{
				const float Z = SampleSequenceBoneComponent(
					Sequence, FootLockLegs[FootIndex].Foot, Time).GetLocation().Z;
				bFootContact[FootIndex] = Z <= (FootLocks[FootIndex].bPlanted
					? FootContactExitZ[FootIndex] : FootContactEnterZ[FootIndex]);
			}
		}
	}
	bHandContactIKEnabled = false;
	bHandSurfaceConstraintEnabled = false;
	HandContactIKAlpha = 0.0f;
	for (auto& Rotation : GripWristComponentRotations) Rotation.Reset();
	GripBoxHalfExtentCm = FVector::ZeroVector;
	if (Instance->bHandContactIKEnabled && Instance->HandContactTarget.IsValid()
		&& Instance->GetSkelMeshComponent())
	{
		const FTransform TargetWorld = Instance->HandContactTarget->GetActorTransform();
		const FTransform ComponentWorld =
			Instance->GetSkelMeshComponent()->GetComponentTransform();
		LeftHandContactComponent = ComponentWorld.InverseTransformPosition(
			TargetWorld.TransformPosition(Instance->LeftHandContactLocal));
		RightHandContactComponent = ComponentWorld.InverseTransformPosition(
			TargetWorld.TransformPosition(Instance->RightHandContactLocal));
		const FQuat GripToComponent = ComponentWorld.GetRotation().Inverse() * TargetWorld.GetRotation();
		GripBoxHalfExtentCm = Instance->GripBoxHalfExtentCm;
		ComponentToGripBox = ComponentWorld.GetRelativeTransform(
			FTransform(TargetWorld.GetRotation(), TargetWorld.GetLocation()));
		for (int32 Hand = 0; Hand < 2; ++Hand)
		{
			if (const auto& Rotation = Instance->GripWristLocalRotations[Hand]; Rotation.IsSet())
				GripWristComponentRotations[Hand] = (GripToComponent * Rotation.GetValue()).GetNormalized();
		}
		bHandSurfaceConstraintEnabled = Instance->bHandSurfaceConstraintEnabled;
		if (bHandSurfaceConstraintEnabled)
		{
			LeftHandSurfacePointComponent = ComponentWorld.InverseTransformPosition(
				TargetWorld.TransformPosition(Instance->LeftHandSurfacePointLocal));
			RightHandSurfacePointComponent = ComponentWorld.InverseTransformPosition(
				TargetWorld.TransformPosition(Instance->RightHandSurfacePointLocal));
			LeftHandSurfaceNormalComponent = ComponentWorld.InverseTransformVectorNoScale(
				TargetWorld.TransformVectorNoScale(
					Instance->LeftHandSurfaceNormalLocal)).GetSafeNormal();
			RightHandSurfaceNormalComponent = ComponentWorld.InverseTransformVectorNoScale(
				TargetWorld.TransformVectorNoScale(
					Instance->RightHandSurfaceNormalLocal)).GetSafeNormal();
			HandSurfaceClearanceCm = Instance->HandSurfaceClearanceCm;
		}
		HandContactIKAlpha = Instance->HandContactIKAlpha;
		bHandContactIKEnabled = HandContactIKAlpha > KINDA_SMALL_NUMBER;
	}
	AActor* RigidGripTarget = bHandContactIKEnabled && GripBoxHalfExtentCm.GetMin() > SMALL_NUMBER
		? Instance->HandContactTarget.Get() : nullptr;
	const double GripTime = Mesh && Mesh->GetOwner() ? Mesh->GetOwner()->GetGameTimeSinceCreation() : 0.0;
	if (!RigidGripTarget || ElbowHistoryGripTarget.Get() != RigidGripTarget
		|| GripTime < ElbowHistoryTime || GripTime - ElbowHistoryTime > 0.2)
	{
		for (auto& Pole : PreviousElbowPoleInBox) Pole.Reset();
		for (auto& Pole : EvaluatedElbowPoleInBox) Pole.Reset();
		ElbowHistoryDeltaSeconds = 0.0;
		ElbowHistoryGripTarget = RigidGripTarget;
		ElbowHistoryTime = GripTime;
	}
	else if (GripTime > ElbowHistoryTime)
	{
		// Several target probes can evaluate the same pose in one world frame.
		// Give them all the same prior pose and advance the history once.
		ElbowHistoryDeltaSeconds = GripTime - ElbowHistoryTime;
		ElbowHistoryTime = GripTime;
		for (int32 Hand = 0; Hand < 2; ++Hand)
		{
			PreviousElbowPoleInBox[Hand] = EvaluatedElbowPoleInBox[Hand];
			EvaluatedElbowPoleInBox[Hand].Reset();
		}
	}
	bFingerGripTargetsEnabled = false;
	bFingerGripBoxValid = false;
	FingerGripAlpha = 0.0f;
	if (Instance->bFingerGripTargetsEnabled
		&& Instance->FingerGripTarget.IsValid()
		&& Instance->LeftFingerGripTargetsLocal.Num() == 5
		&& Instance->RightFingerGripTargetsLocal.Num() == 5
		&& Instance->GetSkelMeshComponent())
	{
		const FTransform TargetWorld =
			Instance->FingerGripTarget->GetActorTransform();
		const FTransform ComponentWorld =
			Instance->GetSkelMeshComponent()->GetComponentTransform();
		for (int32 Finger = 0; Finger < 5; ++Finger)
		{
			FingerGripTargetsComponent[0][Finger] =
				ComponentWorld.InverseTransformPosition(TargetWorld.TransformPosition(
					Instance->LeftFingerGripTargetsLocal[Finger]));
			FingerGripTargetsComponent[1][Finger] =
				ComponentWorld.InverseTransformPosition(TargetWorld.TransformPosition(
					Instance->RightFingerGripTargetsLocal[Finger]));
		}
		FingerGripSurfaceNormalComponent[0] =
			ComponentWorld.InverseTransformVectorNoScale(
				TargetWorld.TransformVectorNoScale(
					Instance->LeftFingerGripSurfaceNormalLocal)).GetSafeNormal();
		FingerGripSurfaceNormalComponent[1] =
			ComponentWorld.InverseTransformVectorNoScale(
				TargetWorld.TransformVectorNoScale(
					Instance->RightFingerGripSurfaceNormalLocal)).GetSafeNormal();
		FingerGripBoxCenterComponent = ComponentWorld.InverseTransformPosition(
			TargetWorld.TransformPosition(Instance->FingerGripBoxCenterLocal));
		FingerGripBoxAxesComponent[0] = ComponentWorld.InverseTransformVectorNoScale(
			TargetWorld.TransformVectorNoScale(FVector::ForwardVector)).GetSafeNormal();
		FingerGripBoxAxesComponent[1] = ComponentWorld.InverseTransformVectorNoScale(
			TargetWorld.TransformVectorNoScale(FVector::RightVector)).GetSafeNormal();
		FingerGripBoxAxesComponent[2] = ComponentWorld.InverseTransformVectorNoScale(
			TargetWorld.TransformVectorNoScale(FVector::UpVector)).GetSafeNormal();
		FingerGripBoxHalfExtentCm = Instance->FingerGripBoxHalfExtentCm;
		bFingerGripBoxValid = FingerGripBoxHalfExtentCm.GetMin() > KINDA_SMALL_NUMBER;
		FingerGripAlpha = Instance->FingerGripAlpha;
		bFingerGripTargetsEnabled = FingerGripAlpha > KINDA_SMALL_NUMBER;
	}
	PoseBlendSerial = Instance->PoseBlendSerial;
	if (PoseBlendSerial != ActivePoseBlendSerial)
	{
		ActivePoseBlendSerial = PoseBlendSerial;
		bBlendRootAndPelvis = Instance->bBlendRootAndPelvis;
		bBlendPelvisTranslation = Instance->bBlendPelvisTranslation;
		bRebasedEntryPose = Instance->bRebasedEntryPose;
		const bool bHasActiveFootLock =
			FootLocks[0].bPlanted || FootLocks[1].bPlanted
			|| FootLocks[0].Alpha > KINDA_SMALL_NUMBER
			|| FootLocks[1].Alpha > KINDA_SMALL_NUMBER;
		bPreserveFootLocksDuringPoseBlend =
			Instance->bPreserveFootLocksDuringPoseBlend;
		bAcquireSupportAtPoseBlendStart =
			bPreserveFootLocksDuringPoseBlend && !bHasActiveFootLock;
		PoseBlendDurationSeconds = Instance->PoseBlendDurationSeconds;
		PoseBlendSourcePelvisZ = Instance->PoseBlendSourcePelvisZ;
		PoseBlendElapsedSeconds = 0.0f;
		ExternalBlendSourceSnapshot = Instance->ExternalBlendSourceSnapshot;
		bExternalBlendSourcePending = ExternalBlendSourceSnapshot.bIsValid;
		PoseBlendSource.Reset();
		PoseBlendTargetHistory.Reset();
		PoseBlendPelvisComponentTarget.Reset();
	}
	else
	{
		PoseBlendElapsedSeconds += DeltaSeconds;
	}
	BaseLoopBlendElapsedSeconds += FMath::Max(DeltaSeconds, 0.0f);

	UpperBodyOverlaySerial = Instance->UpperBodyOverlaySerial;
	if (UpperBodyOverlaySerial != ActiveUpperBodyOverlaySerial)
	{
		ActiveUpperBodyOverlaySerial = UpperBodyOverlaySerial;
		UpperBodyBlendStartAlpha = UpperBodyAlpha;
		UpperBodyTargetAlpha = Instance->bUpperBodyOverlayEnabled ? 1.0f : 0.0f;
		UpperBodyBlendDurationSeconds = Instance->UpperBodyBlendSeconds;
		UpperBodyBlendElapsedSeconds = 0.0f;
		if (Instance->bUpperBodyOverlayEnabled)
		{
			UpperBodyAnimation = Instance->UpperBodyAnimation;
			UpperBodyRootBone = Instance->UpperBodyRootBone;
			UpperBodyStartTimeSeconds = Instance->UpperBodyStartTimeSeconds;
			UpperBodyEndTimeSeconds = Instance->UpperBodyEndTimeSeconds;
			UpperBodyTimeSeconds = UpperBodyStartTimeSeconds;
			UpperBodyPlayRate = Instance->UpperBodyPlayRate;
			UpperBodyLoopBlendSeconds = Instance->UpperBodyLoopBlendSeconds;
		}
	}
	else
	{
		UpperBodyBlendElapsedSeconds += DeltaSeconds;
	}
	if (UpperBodyBlendDurationSeconds <= KINDA_SMALL_NUMBER)
	{
		UpperBodyAlpha = UpperBodyTargetAlpha;
	}
	else
	{
		const float LinearAlpha = FMath::Clamp(
			UpperBodyBlendElapsedSeconds / UpperBodyBlendDurationSeconds, 0.0f, 1.0f);
		const float SmoothedAlpha = FMath::InterpEaseInOut(0.0f, 1.0f, LinearAlpha, 2.0f);
		UpperBodyAlpha = FMath::Lerp(
			UpperBodyBlendStartAlpha, UpperBodyTargetAlpha, SmoothedAlpha);
	}
	if (UpperBodyAnimation && UpperBodyTargetAlpha > 0.0f)
	{
		const float Span = UpperBodyEndTimeSeconds - UpperBodyStartTimeSeconds;
		if (Span > KINDA_SMALL_NUMBER)
		{
			UpperBodyTimeSeconds += DeltaSeconds * UpperBodyPlayRate;
			if (UpperBodyTimeSeconds >= UpperBodyEndTimeSeconds)
			{
				const float LoopBlend = FMath::Clamp(
					UpperBodyLoopBlendSeconds, 0.0f, Span * 0.5f);
				const float LoopSpan = FMath::Max(Span - LoopBlend, KINDA_SMALL_NUMBER);
				const float Overrun = UpperBodyTimeSeconds - UpperBodyEndTimeSeconds;
				// The tail has already cross-faded to [start, start + W]. Resume
				// at start + W, so the next evaluated pose is continuous instead
				// of replaying the overlapped head window a second time.
				UpperBodyTimeSeconds = UpperBodyStartTimeSeconds + LoopBlend
					+ FMath::Fmod(FMath::Max(Overrun, 0.0f), LoopSpan);
			}
		}
	}
}

bool FNavigationInPlaceAnimInstanceProxy::Evaluate(FPoseContext& Output)
{
	const float CurrentBaseTimeSeconds = GetCurrentTime();
	const bool bBaseLoopWrapped = IsLooping()
		&& PreviousBaseSampleTimeSeconds >= 0.0f
		&& CurrentBaseTimeSeconds + KINDA_SMALL_NUMBER
			< PreviousBaseSampleTimeSeconds
		&& LastBaseLoopPose.Num() > 0;
	if (bBaseLoopWrapped)
	{
		BaseLoopSourcePose = LastBaseLoopPose;
		BaseLoopBlendElapsedSeconds = 0.0f;
	}
	const bool bEvaluated = FAnimSingleNodeInstanceProxy::Evaluate(Output);
	if (!bEvaluated)
	{
		return false;
	}
	const bool bTraceSoles = CVarNavigationSoleTrace.GetValueOnAnyThread() != 0;
	FlatFloorSoleTraceCm.Reset();
	LowerBodyNavigationTrace.Reset();
	if (bTraceSoles) AppendFlatFloorTrace(Output);
	// Source clips may carry trajectory on root, pelvis, or both.
	// Remove horizontal travel from the evaluated pose while retaining height,
	// rotation, limb motion, and the untouched source trajectory asset.
	for (const FName Bone : MotionRootBones) HumanoidRig::LockHorizontalTranslation(Output, Bone, FootLockComponentWorld);
	if (!ClipYawRotation.IsIdentity())
	{
		FTransform& Root = Output.Pose[FCompactPoseBoneIndex(0)];
		Root.SetRotation(ClipYawRotation * Root.GetRotation());
		Root.SetTranslation(ClipYawRotation.RotateVector(Root.GetTranslation()));
	}
	if (bGroundClipOrigin && FlatFloorZ)
	{
		if (!GroundedClipOriginOffsetCm)
		{
			FCSPose<FCompactPose> TargetPose;
			TargetPose.InitPose(Output.Pose);
			TOptional<double> Lowest;
			for (const auto& Samples : SoleSamples)
			{
				const auto Sole = LowestSoleZ(Output, TargetPose, FootLockComponentWorld, Samples);
				if (Sole && (!Lowest || Sole.GetValue() < Lowest.GetValue())) Lowest = Sole;
			}
			if (Lowest) GroundedClipOriginOffsetCm = FlatFloorZ.GetValue() - Lowest.GetValue();
		}
		// Correct the target's origin before blending with the already-grounded
		// outgoing pose. A fixed offset retains the clip's relative hip motion.
		if (GroundedClipOriginOffsetCm)
			Output.Pose[FCompactPoseBoneIndex(0)].AddToTranslation(FootLockComponentWorld.InverseTransformVector(
				FVector(0, 0, GroundedClipOriginOffsetCm.GetValue())));
	}
	if (bTraceSoles) AppendLowerBodyTrace(Output);
	ApplyPoseBlend(Output);
	ApplyUpperBodyOverlay(Output);
	if (BaseLoopBlendElapsedSeconds < BaseLoopBlendSeconds
		&& BaseLoopSourcePose.Num() == Output.Pose.GetNumBones())
	{
		const float LinearAlpha = FMath::Clamp(
			BaseLoopBlendElapsedSeconds / BaseLoopBlendSeconds, 0.0f, 1.0f);
		const float SeamAlpha = FMath::SmoothStep(0.0f, 1.0f, LinearAlpha);
		for (const FCompactPoseBoneIndex BoneIndex : Output.Pose.ForEachBoneIndex())
		{
			FTransform Blended;
			Blended.Blend(BaseLoopSourcePose[BoneIndex.GetInt()],
				Output.Pose[BoneIndex], SeamAlpha);
			Output.Pose[BoneIndex] = Blended;
		}
	}
	LastBaseLoopPose.SetNum(Output.Pose.GetNumBones());
	for (const FCompactPoseBoneIndex BoneIndex : Output.Pose.ForEachBoneIndex())
	{
		LastBaseLoopPose[BoneIndex.GetInt()] = Output.Pose[BoneIndex];
	}
	PreviousBaseSampleTimeSeconds = CurrentBaseTimeSeconds;
	if (bTraceSoles) AppendFlatFloorTrace(Output);
	AlignFlatLocomotionHeight(Output);
	if (bTraceSoles && LowerBodyNavigationTrace.Num() == 3) AppendLowerBodyTrace(Output);
	ApplyFootLocks(Output);
	if (bTraceSoles) AppendFlatFloorTrace(Output);
	ApplyFlatFloorClearance(Output);
	RecordFootLockError(Output);
	if (bTraceSoles && FlatFloorSoleTraceCm.Num() == 6)
		FlatFloorSoleTraceCm.Append(FlatFloorSoleClearancesCm);
	ApplyHandContactIK(Output);
	return true;
}

void FNavigationInPlaceAnimInstanceProxy::AlignFlatLocomotionHeight(FPoseContext& Output)
{
	const bool bGroundBlendedStance = bGroundClipOrigin && !bRebasedEntryPose
		&& PoseBlendDurationSeconds > KINDA_SMALL_NUMBER
		&& PoseBlendElapsedSeconds < PoseBlendDurationSeconds;
	if (!FlatFloorZ || (bGroundClipOrigin && !bGroundBlendedStance))
	{
		FlatLocomotionHeightCorrectionCm.Reset();
		return;
	}
	FCSPose<FCompactPose> Pose;
	Pose.InitPose(Output.Pose);
	float Heights[2];
	if (!SampleFlatFloorClearances(Output, Pose, Heights))
	{
		FlatLocomotionHeightCorrectionCm.Reset();
		return;
	}
	// A turn needs the same support reach as a walk, even though its clip
	// plays once. Carry the height correction through the asset transition so
	// the hips do not rise just as a planted leg needs to pivot.
	const double Lowest = FMath::Min(Heights[0], Heights[1]);
	constexpr double MaximumHeightCorrectionCm = 20.0;
	if (bGroundBlendedStance)
	{
		// The incoming gait origin is grounded, but blending the outgoing
		// joint rotations can still lift both feet. Let the support IK reach
		// the floor while the pelvis follows the stance correction gradually.
		const double Wanted = FMath::Clamp(-Lowest, -MaximumHeightCorrectionCm, 0.0);
		FlatLocomotionHeightCorrectionCm = FMath::FInterpConstantTo(
			FlatLocomotionHeightCorrectionCm.Get(0.0), Wanted, FootLockDeltaSeconds, 65.0);
	}
	else
	{
		const double Wanted = FMath::Clamp(-Lowest, -MaximumHeightCorrectionCm, 0.0);
		const double Previous = FlatLocomotionHeightCorrectionCm.Get(Wanted);
		FlatLocomotionHeightCorrectionCm = FMath::FInterpTo(Previous, Wanted, FootLockDeltaSeconds, 18.0);
	}
	Output.Pose[FCompactPoseBoneIndex(0)].AddToTranslation(FootLockComponentWorld.InverseTransformVector(
		FVector(0.0, 0.0, FlatLocomotionHeightCorrectionCm.GetValue())));
}

void FNavigationInPlaceAnimInstanceProxy::ApplyFootLocks(FPoseContext& Output)
{
	if (PoseBlendDurationSeconds > KINDA_SMALL_NUMBER
		&& PoseBlendElapsedSeconds < PoseBlendDurationSeconds
		&& !bPreserveFootLocksDuringPoseBlend)
	{
		// Entry/exit blends may mix unrelated authored poses and have no valid
		// support anchor to carry forward. Only explicit locomotion-to-locomotion
		// transitions keep solving during their blend.
		FootLocks[0] = FNavigationFootLock();
		FootLocks[1] = FNavigationFootLock();
		bResetFootLocks = true;
		FlatSupportReachCorrectionWorld = FVector::ZeroVector;
		return;
	}
	if (!bFootLockComponentReady || FootLockWarmupFrames > 0)
	{
		FlatSupportReachCorrectionWorld = FVector::ZeroVector;
		return;
	}
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	if (FootLockLegs[0].Foot.IsNone() || FootLockLegs[1].Foot.IsNone())
	{
		FootLocks[0] = FNavigationFootLock();
		FootLocks[1] = FNavigationFootLock();
		FlatSupportReachCorrectionWorld = FVector::ZeroVector;
		return;
	}
	FVector AuthoredAnkleComponent[2];
	FQuat AuthoredAnkleComponentRotation[2];
	FCSPose<FCompactPose> ComponentPose;
	ComponentPose.InitPose(Output.Pose);
	for (int32 FootIndex = 0; FootIndex < 2; ++FootIndex)
	{
		FBoneReference AnkleRef(FootLockLegs[FootIndex].Foot);
		AnkleRef.Initialize(Bones);
		const FCompactPoseBoneIndex AnkleIndex = AnkleRef.GetCompactPoseIndex(Bones);
		if (AnkleIndex == INDEX_NONE)
		{
			FootLocks[0] = FNavigationFootLock();
			FootLocks[1] = FNavigationFootLock();
			FlatSupportReachCorrectionWorld = FVector::ZeroVector;
			return;
		}
		const FTransform AnkleTransform =
			ComponentPose.GetComponentSpaceTransform(AnkleIndex);
		AuthoredAnkleComponent[FootIndex] = AnkleTransform.GetLocation();
		AuthoredAnkleComponentRotation[FootIndex] = AnkleTransform.GetRotation();
	}

	if (bResetFootLocks)
	{
		FootLocks[0] = FNavigationFootLock();
		FootLocks[1] = FNavigationFootLock();
		bResetFootLocks = false;
	}
	const auto GroundedAnkleHeight = [&](int32 Side) -> TOptional<double>
	{
		if (FlatFloorZ)
		{
			const auto Sole = LowestSoleZ(Output, ComponentPose, FootLockComponentWorld, SoleSamples[Side]);
			if (Sole)
			{
				const double AnkleZ = FootLockComponentWorld.TransformPosition(AuthoredAnkleComponent[Side]).Z;
				return AnkleZ + FlatFloorZ.GetValue() - Sole.GetValue();
			}
		}
		return {};
	};
	const auto FloorAdjustedAnchor = [&](int32 Side)
	{
		FVector Anchor = FootLockComponentWorld.TransformPosition(AuthoredAnkleComponent[Side]);
		if (const auto Height = GroundedAnkleHeight(Side))
		{
			Anchor.Z = Height.GetValue();
		}
		return Anchor;
	};
	if (bAcquireSupportAtPoseBlendStart)
	{
		int32 SupportFootIndex = 0;
		if (bRebasedEntryPose)
		{
			// At alpha zero the evaluated frame is still the landing pose.
			const double Left = LowestSoleZ(Output, ComponentPose, FootLockComponentWorld, SoleSamples[0])
				.Get(FootLockComponentWorld.TransformPosition(AuthoredAnkleComponent[0]).Z);
			const double Right = LowestSoleZ(Output, ComponentPose, FootLockComponentWorld, SoleSamples[1])
				.Get(FootLockComponentWorld.TransformPosition(AuthoredAnkleComponent[1]).Z);
			SupportFootIndex = Right < Left ? 1 : 0;
		}
		else if (bFootContact[0] != bFootContact[1])
		{
			SupportFootIndex = bFootContact[1] ? 1 : 0;
		}
		else if (AuthoredAnkleComponent[1].Z < AuthoredAnkleComponent[0].Z)
		{
			SupportFootIndex = 1;
		}
		FNavigationFootLock& Support = FootLocks[SupportFootIndex];
		Support.bPlanted = true;
		// The pole belongs to one support interval.  A carried entry pose can put
		// the knee on the wrong side of an almost straight leg; carrying that pole
		// into later steps makes every subsequent planted knee bend backwards.
		Support.bHasKneePole = false;
		Support.KneePoleWorld = FVector::ZeroVector;
		Support.AnchorWorld = bRebasedEntryPose
			? FootLockComponentWorld.TransformPosition(AuthoredAnkleComponent[SupportFootIndex])
			: FloorAdjustedAnchor(SupportFootIndex);
		Support.AnchorWorldRotation = (
			FootLockComponentWorld.GetRotation()
				* AuthoredAnkleComponentRotation[SupportFootIndex]).GetNormalized();
		Support.Alpha = 1.0f;
		bAcquireSupportAtPoseBlendStart = false;
	}

	// Match the stair executor's explicit contact state.  Legacy HoiNav clips
	// without footplant curves use a per-foot height envelope calibrated when
	// the sequence becomes active, so touchdown/toe-off repeat every gait cycle.
	const bool bPoseBlendActive = PoseBlendDurationSeconds > KINDA_SMALL_NUMBER
		&& PoseBlendElapsedSeconds < PoseBlendDurationSeconds;
	bool bEffectiveContact[2] = {bFootContact[0], bFootContact[1]};
	if (bPoseBlendActive)
	{
		const bool bHoldLandingSupport = bRebasedEntryPose
			&& PoseBlendElapsedSeconds < 0.5f * PoseBlendDurationSeconds;
		for (int32 FootIndex = 0; FootIndex < 2; ++FootIndex)
		{
			if (bHoldLandingSupport)
			{
				bEffectiveContact[FootIndex] = FootLocks[FootIndex].bPlanted;
				continue;
			}
			const int32 OtherFootIndex = 1 - FootIndex;
			// If the target pose has no support foot yet, keep the source support.
			// As soon as the target declares the other foot, cross-fade the two lock
			// weights together. Waiting for the replacement to reach full weight
			// over-constrains both legs during a turn and pulls the old ankle beyond
			// its reachable workspace.
			if (FootLocks[FootIndex].bPlanted
				&& !bFootContact[FootIndex]
				&& !bFootContact[OtherFootIndex])
			{
				bEffectiveContact[FootIndex] = true;
			}
		}
	}
	for (int32 FootIndex = 0; FootIndex < 2; ++FootIndex)
	{
		FNavigationFootLock& Lock = FootLocks[FootIndex];
		if (!bFootContact[FootIndex]) Lock.bWaitForNewContactPhase = false;
		const int32 OtherFootIndex = 1 - FootIndex;
		// The contact curve can outlast a reachable stance. Use the previous
		// displayed soles to confirm that this anchor failed and the other
		// leg actually reached the floor before releasing early.
		const bool bUnreachableSupport = Lock.bPlanted && Lock.ErrorCm > 1.5f
			&& FlatFloorSoleClearancesCm.Num() == 2
			&& FlatFloorSoleClearancesCm[FootIndex] > 1.5f
			&& FlatFloorSoleClearancesCm[OtherFootIndex] <= 1.0f;
		Lock.bWaitForNewContactPhase |= bUnreachableSupport && bFootContact[FootIndex];
		const bool bContact = bEffectiveContact[FootIndex] && !bUnreachableSupport
			&& !Lock.bWaitForNewContactPhase;
		if (bContact && !Lock.bPlanted)
		{
			Lock.bPlanted = true;
			// Re-acquire the authored knee plane at every touchdown.  The previous
			// pole is valid only for the stance that produced its world-space anchor.
			Lock.bHasKneePole = false;
			Lock.KneePoleWorld = FVector::ZeroVector;
			Lock.AnchorWorld = FloorAdjustedAnchor(FootIndex);
			if (Lock.ReleaseElapsedSeconds < Lock.ReleaseDurationSeconds && Lock.LastSolvedWorld)
			{
				// A short swing can land before the release offset has decayed.
				// Use the visible landing location so replanting cannot teleport.
				Lock.AnchorWorld.X = Lock.LastSolvedWorld->X;
				Lock.AnchorWorld.Y = Lock.LastSolvedWorld->Y;
			}
			Lock.ReleaseDurationSeconds = 0.0f;
			Lock.AnchorWorldRotation = (
				FootLockComponentWorld.GetRotation()
					* AuthoredAnkleComponentRotation[FootIndex]).GetNormalized();
			if (!bGroundClipOrigin) Lock.Alpha = 1.0f;
		}
		else if (bContact)
		{
			// Preserve the planted XY anchor. The ankle height follows the
			// changing ankle-to-sole offset as the authored heel/toe rolls.
			if (const auto Height = GroundedAnkleHeight(FootIndex))
			{
				Lock.AnchorWorld.Z = bGroundClipOrigin
					? FMath::FInterpConstantTo(Lock.AnchorWorld.Z, Height.GetValue(), FootLockDeltaSeconds, 60.0)
					: Height.GetValue();
			}
		}
		else if (Lock.bPlanted)
		{
			Lock.bPlanted = false;
			Lock.Alpha = 0.0f;
			Lock.ErrorCm = 0.0f;
			if (Lock.LastSolvedWorld)
			{
				const FVector AuthoredWorld = FootLockComponentWorld.TransformPosition(
					AuthoredAnkleComponent[FootIndex]);
				Lock.ReleaseOffsetWorld = Lock.LastSolvedWorld.GetValue() - AuthoredWorld;
				Lock.ReleaseElapsedSeconds = 0.0f;
				Lock.ReleaseDurationSeconds = FMath::Clamp(
					0.10 + Lock.ReleaseOffsetWorld.Size() / 240.0, 0.10, 0.22);
			}
		}
		if (Lock.bPlanted)
			Lock.Alpha = FMath::FInterpConstantTo(Lock.Alpha, 1.0f, FootLockDeltaSeconds, FootLockBlendInSpeed);
	}

	KeepFlatSupportWithinReach(Output, ComponentPose);
	for (int32 FootIndex = 0; FootIndex < 2; ++FootIndex)
	{
		FNavigationFootLock& Lock = FootLocks[FootIndex];
		const FLeg& Leg = FootLockLegs[FootIndex];
		if (Lock.bPlanted)
		{
			SolveFootLock(Output, Lock, Leg, Lock.AnchorWorld, Lock.Alpha);
		}
		else if (Lock.ReleaseElapsedSeconds < Lock.ReleaseDurationSeconds)
		{
			// Remove only the placement correction from the moving swing pose.
			// Blending joint angles away from a strained lock can move the ankle
			// much farther than either input pose in a single frame.
			const float Weight = 1.0f - FMath::SmoothStep(0.0f, 1.0f,
				Lock.ReleaseElapsedSeconds / Lock.ReleaseDurationSeconds);
			const FVector AuthoredWorld = FootLockComponentWorld.TransformPosition(
				AuthoredAnkleComponent[FootIndex]);
			const FVector TargetWorld = AuthoredWorld + FMath::Lerp(
				FlatSupportReachCorrectionWorld, Lock.ReleaseOffsetWorld, Weight);
			SolveFootLock(Output, Lock, Leg, TargetWorld, 1.0f);
			Lock.ReleaseElapsedSeconds += FootLockDeltaSeconds;
		}
	}
}

void FNavigationInPlaceAnimInstanceProxy::KeepFlatSupportWithinReach(
	FPoseContext& Output, FCSPose<FCompactPose>& Pose)
{
	if (!FlatFloorZ)
	{
		FlatSupportReachCorrectionWorld = FVector::ZeroVector;
		return;
	}
	struct FSupportReach
	{
		FVector HipFromAnchor;
		double LegLength;
		double Weight;
	};
	TArray<FSupportReach, TInlineAllocator<2>> Supports;
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	for (int32 Side = 0; Side < 2; ++Side)
	{
		const FNavigationFootLock& Lock = FootLocks[Side];
		if (!Lock.bPlanted || Lock.Alpha <= KINDA_SMALL_NUMBER) continue;
		const FLeg& Leg = FootLockLegs[Side];
		FBoneReference Hip(Leg.Hip), Knee(Leg.Knee), Ankle(Leg.Foot);
		Hip.Initialize(Bones);
		Knee.Initialize(Bones);
		Ankle.Initialize(Bones);
		const auto HipIndex = Hip.GetCompactPoseIndex(Bones);
		const auto KneeIndex = Knee.GetCompactPoseIndex(Bones);
		const auto AnkleIndex = Ankle.GetCompactPoseIndex(Bones);
		if (HipIndex == INDEX_NONE || KneeIndex == INDEX_NONE || AnkleIndex == INDEX_NONE) continue;
		const FVector HipWorld = FootLockComponentWorld.TransformPosition(Pose.GetComponentSpaceTransform(HipIndex).GetLocation());
		const FVector KneeWorld = FootLockComponentWorld.TransformPosition(Pose.GetComponentSpaceTransform(KneeIndex).GetLocation());
		const FVector AnkleWorld = FootLockComponentWorld.TransformPosition(Pose.GetComponentSpaceTransform(AnkleIndex).GetLocation());
		const double LegLength = FVector::Distance(HipWorld, KneeWorld) + FVector::Distance(KneeWorld, AnkleWorld);
		Supports.Add({HipWorld - Lock.AnchorWorld, LegLength, Lock.Alpha});
	}

	FVector Wanted = FVector::ZeroVector;
	double Budget = TNumericLimits<double>::Max();
	for (const FSupportReach& Support : Supports)
		Budget = FMath::Min(Budget, Support.LegLength * 0.15);
	// Move the hips the shortest distance into the stance leg's reachable
	// region. Repeat for double support so neither foot owns the whole offset.
	for (int32 Pass = 0; Pass < 3; ++Pass)
	{
		for (const FSupportReach& Support : Supports)
		{
			const FVector Hip = Support.HipFromAnchor + Wanted;
			const double Excess = Hip.Size() - Support.LegLength;
			if (Excess <= 0.0) continue;
			Wanted -= Hip.GetSafeNormal() * Excess * Support.Weight;
			Wanted.Z = FMath::Min(Wanted.Z, 0.0);
			Wanted = Wanted.GetClampedToMaxSize(Budget);
		}
	}
	FlatSupportReachCorrectionWorld = FMath::VInterpConstantTo(
		FlatSupportReachCorrectionWorld, Wanted, FootLockDeltaSeconds, 65.0);
	Output.Pose[FCompactPoseBoneIndex(0)].AddToTranslation(
		FootLockComponentWorld.InverseTransformVector(FlatSupportReachCorrectionWorld));
}

void FNavigationInPlaceAnimInstanceProxy::ApplyFlatFloorClearance(FPoseContext& Output)
{
	if (!FlatFloorZ || (SoleSamples[0].IsEmpty() && SoleSamples[1].IsEmpty())) return;
	const double Floor = FlatFloorZ.GetValue();
	for (int32 Side = 0; Side < 2; ++Side)
	{
		FCSPose<FCompactPose> Pose;
		Pose.InitPose(Output.Pose);
		const auto Sole = LowestSoleZ(Output, Pose, FootLockComponentWorld, SoleSamples[Side]);
		if (!Sole || Sole.GetValue() >= Floor) continue;
		const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
		FBoneReference Foot(FootLockLegs[Side].Foot);
		Foot.Initialize(Bones);
		const FCompactPoseBoneIndex FootIndex = Foot.GetCompactPoseIndex(Bones);
		if (FootIndex == INDEX_NONE) continue;
		FNavigationFootLock Clearance = FootLocks[Side];
		Clearance.AnchorWorld = FootLockComponentWorld.TransformPosition(
			Pose.GetComponentSpaceTransform(FootIndex).GetLocation());
		Clearance.AnchorWorld.Z += Floor - Sole.GetValue();
		SolveFootLock(Output, Clearance, FootLockLegs[Side], Clearance.AnchorWorld, 1.0f);
	}
	// In an unreachable pose, lift only the residual that could not be removed
	// by the legs. This also keeps heels and articulated toes above the floor.
	FCSPose<FCompactPose> Pose;
	Pose.InitPose(Output.Pose);
	double Lift = 0.0;
	for (const auto& Samples : SoleSamples)
	{
		const auto Sole = LowestSoleZ(Output, Pose, FootLockComponentWorld, Samples);
		if (Sole) Lift = FMath::Max(Lift, Floor - Sole.GetValue());
	}
	if (Lift > 0.0)
	{
		Output.Pose[FCompactPoseBoneIndex(0)].AddToTranslation(
			FootLockComponentWorld.InverseTransformVector(FVector(0, 0, Lift)));
	}
}

void FNavigationInPlaceAnimInstanceProxy::RecordFootLockError(const FPoseContext& Output)
{
	FCSPose<FCompactPose> Pose;
	Pose.InitPose(Output.Pose);
	FlatFloorSoleClearancesCm.Reset();
	float Heights[2];
	if (SampleFlatFloorClearances(Output, Pose, Heights))
	{
		FlatFloorSoleClearancesCm.Append(Heights, 2);
	}
	for (int32 Side = 0; Side < 2; ++Side)
	{
		FNavigationFootLock& Lock = FootLocks[Side];
		const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
		FBoneReference Foot(FootLockLegs[Side].Foot);
		Foot.Initialize(Bones);
		const FCompactPoseBoneIndex Index = Foot.GetCompactPoseIndex(Bones);
		if (Index == INDEX_NONE) continue;
		const FVector SolvedWorld = FootLockComponentWorld.TransformPosition(
			Pose.GetComponentSpaceTransform(Index).GetLocation());
		Lock.LastSolvedWorld = SolvedWorld;
		if (!Lock.bPlanted || Lock.Alpha <= KINDA_SMALL_NUMBER) continue;
		Lock.ErrorCm = FVector::Distance(SolvedWorld, Lock.AnchorWorld);
		if (Lock.Alpha >= 0.99f)
			MaxFootLockErrorCm = FMath::Max(MaxFootLockErrorCm, Lock.ErrorCm);
	}
}

bool FNavigationInPlaceAnimInstanceProxy::SampleFlatFloorClearances(
	const FPoseContext& Output, FCSPose<FCompactPose>& Pose, float (&Heights)[2]) const
{
	if (!FlatFloorZ) return false;
	for (int32 Side = 0; Side < 2; ++Side)
	{
		const auto Sole = LowestSoleZ(Output, Pose, FootLockComponentWorld, SoleSamples[Side]);
		if (!Sole) return false;
		Heights[Side] = Sole.GetValue() - FlatFloorZ.GetValue();
	}
	return true;
}

void FNavigationInPlaceAnimInstanceProxy::AppendFlatFloorTrace(const FPoseContext& Output)
{
	FCSPose<FCompactPose> Pose;
	Pose.InitPose(Output.Pose);
	float Heights[2];
	if (SampleFlatFloorClearances(Output, Pose, Heights))
	{
		FlatFloorSoleTraceCm.Append(Heights, 2);
	}
}

void FNavigationInPlaceAnimInstanceProxy::AppendLowerBodyTrace(const FPoseContext& Output)
{
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	FCSPose<FCompactPose> Pose;
	Pose.InitPose(Output.Pose);
	TArray<FVector, TInlineAllocator<3>> Positions;
	for (const FName BoneName : {PelvisBone, FootLockLegs[0].Foot, FootLockLegs[1].Foot})
	{
		FBoneReference Bone(BoneName);
		Bone.Initialize(Bones);
		const FCompactPoseBoneIndex Index = Bone.GetCompactPoseIndex(Bones);
		if (Index == INDEX_NONE) return;
		Positions.Add(FootLockComponentWorld.TransformPosition(Pose.GetComponentSpaceTransform(Index).GetLocation()));
	}
	LowerBodyNavigationTrace.Append(Positions);
}

bool FNavigationInPlaceAnimInstanceProxy::SolveFootLock(
	FPoseContext& Output, FNavigationFootLock& Lock, const FLeg& Leg,
	const FVector& TargetWorld, const float Alpha)
{
	if (Alpha <= KINDA_SMALL_NUMBER)
	{
		return false;
	}
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	FBoneReference HipRef(Leg.Hip), KneeRef(Leg.Knee), AnkleRef(Leg.Foot);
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

	FCSPose<FCompactPose> ComponentPose;
	ComponentPose.InitPose(Output.Pose);
	FTransform HipCS = ComponentPose.GetComponentSpaceTransform(HipIndex);
	FTransform KneeCS = ComponentPose.GetComponentSpaceTransform(KneeIndex);
	FTransform AnkleCS = ComponentPose.GetComponentSpaceTransform(AnkleIndex);
	const FTransform AuthoredHipCS = HipCS;
	const FTransform AuthoredKneeCS = KneeCS;
	const FTransform AuthoredAnkleCS = AnkleCS;
	FVector TargetComponent =
		FootLockComponentWorld.InverseTransformPosition(TargetWorld);
	const FVector HipLocation = HipCS.GetLocation();
	const FVector AuthoredChain = AnkleCS.GetLocation() - HipLocation;
	const FVector ChainDirection = AuthoredChain.GetSafeNormal();
	const FVector AuthoredKneeOffset = KneeCS.GetLocation() - HipLocation;
	const FVector AuthoredPole = AuthoredKneeOffset
		- ChainDirection * FVector::DotProduct(AuthoredKneeOffset, ChainDirection);
	if (AuthoredPole.SizeSquared() > 1.0f)
	{
		const FVector CandidateWorld = FootLockComponentWorld.TransformVectorNoScale(
			AuthoredPole.GetSafeNormal()).GetSafeNormal();
		// A nearly straight authored leg can numerically change sides from one
		// frame to the next. Once acquired, never accept the opposite hemisphere.
		if (!Lock.bHasKneePole
			|| FVector::DotProduct(CandidateWorld, Lock.KneePoleWorld) > 0.0f)
		{
			Lock.KneePoleWorld = CandidateWorld;
			Lock.bHasKneePole = true;
		}
	}
	if (!Lock.bHasKneePole)
	{
		// An almost straight authored leg has no reliable bend plane.
		Lock.KneePoleWorld = FootLockForwardWorld.GetSafeNormal2D();
		Lock.bHasKneePole = true;
	}
	const float UpperLength = FVector::Distance(
		HipCS.GetLocation(), KneeCS.GetLocation());
	const float LowerLength = FVector::Distance(
		KneeCS.GetLocation(), AnkleCS.GetLocation());
	const float MaximumReach = FMath::Max(
		UpperLength + LowerLength - 0.5f, KINDA_SMALL_NUMBER);
	constexpr float MaximumStretchScale = 1.10f;
	const float StretchedMaximumReach = (UpperLength + LowerLength)
		* MaximumStretchScale - 0.5f;
	const FVector TargetFromHip = TargetComponent - HipLocation;
	if (TargetFromHip.SizeSquared() > FMath::Square(StretchedMaximumReach))
	{
		TargetComponent = HipLocation
			+ TargetFromHip.GetSafeNormal() * StretchedMaximumReach;
	}
	const FVector JointTargetComponent = HipLocation
		+ FootLockComponentWorld.InverseTransformVectorNoScale(Lock.KneePoleWorld)
			* FMath::Max(UpperLength + LowerLength, 1.0f);
	AnimationCore::SolveTwoBoneIK(
		HipCS, KneeCS, AnkleCS, JointTargetComponent, TargetComponent,
		true, MaximumReach / FMath::Max(UpperLength + LowerLength, 0.5f),
		MaximumStretchScale);

	const FVector AuthoredUpper = (
		AuthoredKneeCS.GetLocation() - AuthoredHipCS.GetLocation()).GetSafeNormal();
	const FVector SolvedUpper = (
		KneeCS.GetLocation() - HipCS.GetLocation()).GetSafeNormal();
	if (!AuthoredUpper.IsNearlyZero() && !SolvedUpper.IsNearlyZero())
	{
		HipCS.SetRotation((FQuat::FindBetweenNormals(AuthoredUpper, SolvedUpper)
			* AuthoredHipCS.GetRotation()).GetNormalized());
	}
	const FVector AuthoredLower = (
		AuthoredAnkleCS.GetLocation() - AuthoredKneeCS.GetLocation()).GetSafeNormal();
	const FVector SolvedLower = (
		AnkleCS.GetLocation() - KneeCS.GetLocation()).GetSafeNormal();
	if (!AuthoredLower.IsNearlyZero() && !SolvedLower.IsNearlyZero())
	{
		KneeCS.SetRotation((FQuat::FindBetweenNormals(AuthoredLower, SolvedLower)
			* AuthoredKneeCS.GetRotation()).GetNormalized());
	}
	// Plant the ankle point while preserving the motion's current foot frame.
	// Actor turns and authored turn clips may therefore pivot the sole around
	// the ankle instead of twisting the whole leg against a frozen heading.
	AnkleCS.SetRotation(AuthoredAnkleCS.GetRotation());

	const FCompactPoseBoneIndex HipParent = Bones.GetParentBoneIndex(HipIndex);
	const FTransform ParentCS = HipParent != INDEX_NONE
		? ComponentPose.GetComponentSpaceTransform(HipParent) : FTransform::Identity;
	const FTransform SolvedHipLocal = HipCS.GetRelativeTransform(ParentCS);
	const FTransform SolvedKneeLocal = NavigationFootLock::SolvedLocalTransform(KneeCS,
		ComponentPose.GetComponentSpaceTransform(Bones.GetParentBoneIndex(KneeIndex)),
		AuthoredHipCS, HipCS);
	const FTransform SolvedAnkleLocal = NavigationFootLock::SolvedLocalTransform(AnkleCS,
		ComponentPose.GetComponentSpaceTransform(Bones.GetParentBoneIndex(AnkleIndex)),
		AuthoredKneeCS, KneeCS);
	const auto BlendBone = [&Output, &Bones, Alpha](
		const FCompactPoseBoneIndex Index, const FTransform& Solved,
		const bool bAllowStretchTranslation)
	{
		FTransform& Local = Output.Pose[Index];
		Local.SetRotation(FQuat::Slerp(
			Local.GetRotation(), Solved.GetRotation(), Alpha).GetNormalized());
		const FTransform& Reference = Bones.GetRefPoseTransform(Index);
		Local.SetTranslation(bAllowStretchTranslation
			? FMath::Lerp(Reference.GetTranslation(), Solved.GetTranslation(), Alpha)
			: Reference.GetTranslation());
		Local.SetScale3D(Reference.GetScale3D());
	};
	BlendBone(HipIndex, SolvedHipLocal, false);
	BlendBone(KneeIndex, SolvedKneeLocal, true);
	BlendBone(AnkleIndex, SolvedAnkleLocal, true);

	return true;
}

void FNavigationInPlaceAnimInstanceProxy::ApplyHandContactIK(
	FPoseContext& Output) const
{
	const bool bSolveHands = bHandContactIKEnabled
		&& HandContactIKAlpha > KINDA_SMALL_NUMBER;
	if (!bSolveHands && !bFingerGripTargetsEnabled)
	{
		return;
	}
	if (bSolveHands)
	{
		SolveHandContact(Output, TEXT("left_shoulder"), TEXT("left_elbow"),
			TEXT("left_wrist"), LeftHandContactComponent, HandContactIKAlpha,
			LeftHandSurfacePointComponent, LeftHandSurfaceNormalComponent,
			HandSurfaceClearanceCm, false);
		SolveHandContact(Output, TEXT("right_shoulder"), TEXT("right_elbow"),
			TEXT("right_wrist"), RightHandContactComponent, HandContactIKAlpha,
			RightHandSurfacePointComponent, RightHandSurfaceNormalComponent,
			HandSurfaceClearanceCm, true);
	}
	if (bFingerGripTargetsEnabled)
	{
		// Some interactions own the wrist orientation procedurally. HoiNav's
		// contact-optimized SMPL-X clip already owns a validated palm/object
		// relation, so its finger polish must never rotate the wrist or any arm
		// ancestor. In that mode only the ten digit chains below are writable.
		if (bFingerGripAlignWrist)
		{
			AlignWristForFingerGrip(Output, TEXT("left"),
				FingerGripSurfaceNormalComponent[0], FingerGripAlpha);
			AlignWristForFingerGrip(Output, TEXT("right"),
				FingerGripSurfaceNormalComponent[1], FingerGripAlpha);
		}
		// A pure positional CCD solve has a singular case when the source hand is
		// straight and the projected surface target lies on the same finger ray:
		// shortening the reach produces no angular error, so the solver never
		// starts bending. Seed a moderate surface-aware curl first, then let the
		// per-finger targets refine that pose onto the object surface.
		const float FingerSolveAlpha = FingerGripAlpha
			* (bSolveHands ? HandContactIKAlpha : 1.0f);
		if (!bFingerGripAlignWrist)
		{
			// HoiNav owns the accepted hand/object contact trajectory. Keep wrist
			// position and rotation, every arm ancestor, and the prop byte-for-byte
			// unchanged; this branch may write only the fifteen digit rotations.
			FitAuthoredFingersToBox(Output, TEXT("left"), 0, FingerSolveAlpha);
			FitAuthoredFingersToBox(Output, TEXT("right"), 1, FingerSolveAlpha);
			return;
		}
		// The authored-wrist mode starts from the contact-optimized finger pose.
		// A generic pre-curl can drive those already-contacting digits through the
		// box before CCD sees its surface targets. Let the per-digit target solve
		// supply its own small singularity seed instead. Legacy procedural grips
		// retain the broad pre-curl needed by straight reference hands.
		if (bFingerGripAlignWrist)
		{
			CurlContactFingers(Output, TEXT("left"),
				FingerGripSurfaceNormalComponent[0], FingerSolveAlpha);
			CurlContactFingers(Output, TEXT("right"),
				FingerGripSurfaceNormalComponent[1], FingerSolveAlpha);
		}
		static const TCHAR* Fingers[5] = {
			TEXT("thumb"), TEXT("index"), TEXT("middle"),
			TEXT("ring"), TEXT("pinky")};
		for (int32 Finger = 0; Finger < 5; ++Finger)
		{
			SolveFingerGripTarget(Output, TEXT("left"), Fingers[Finger],
				FingerGripTargetsComponent[0][Finger],
				FingerGripSurfaceNormalComponent[0],
				FingerSolveAlpha);
			SolveFingerGripTarget(Output, TEXT("right"), Fingers[Finger],
				FingerGripTargetsComponent[1][Finger],
				FingerGripSurfaceNormalComponent[1],
				FingerSolveAlpha);
		}
	}
}

void FNavigationInPlaceAnimInstanceProxy::FitAuthoredFingersToBox(
	FPoseContext& Output, const TCHAR* Side, const int32 HandIndex,
	const float Alpha) const
{
	const float SolveAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	if (!bFingerGripBoxValid || SolveAlpha <= KINDA_SMALL_NUMBER
		|| HandIndex < 0 || HandIndex > 1)
	{
		return;
	}
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	const auto SignedBoxDistance = [this](const FVector& Point)
	{
		const FVector Relative = Point - FingerGripBoxCenterComponent;
		const FVector Local(
			FVector::DotProduct(Relative, FingerGripBoxAxesComponent[0]),
			FVector::DotProduct(Relative, FingerGripBoxAxesComponent[1]),
			FVector::DotProduct(Relative, FingerGripBoxAxesComponent[2]));
		const FVector Outside(
			FMath::Max(FMath::Abs(Local.X) - FingerGripBoxHalfExtentCm.X, 0.0f),
			FMath::Max(FMath::Abs(Local.Y) - FingerGripBoxHalfExtentCm.Y, 0.0f),
			FMath::Max(FMath::Abs(Local.Z) - FingerGripBoxHalfExtentCm.Z, 0.0f));
		if (!Outside.IsNearlyZero())
		{
			return Outside.Size();
		}
		return -FMath::Min3(
			FingerGripBoxHalfExtentCm.X - FMath::Abs(Local.X),
			FingerGripBoxHalfExtentCm.Y - FMath::Abs(Local.Y),
			FingerGripBoxHalfExtentCm.Z - FMath::Abs(Local.Z));
	};
	const auto ClosestBoxPoint = [this](const FVector& Point)
	{
		const FVector Relative = Point - FingerGripBoxCenterComponent;
		FVector Local(
			FVector::DotProduct(Relative, FingerGripBoxAxesComponent[0]),
			FVector::DotProduct(Relative, FingerGripBoxAxesComponent[1]),
			FVector::DotProduct(Relative, FingerGripBoxAxesComponent[2]));
		FVector Surface(
			FMath::Clamp(Local.X, -FingerGripBoxHalfExtentCm.X,
				FingerGripBoxHalfExtentCm.X),
			FMath::Clamp(Local.Y, -FingerGripBoxHalfExtentCm.Y,
				FingerGripBoxHalfExtentCm.Y),
			FMath::Clamp(Local.Z, -FingerGripBoxHalfExtentCm.Z,
				FingerGripBoxHalfExtentCm.Z));
		const bool bInside = FMath::Abs(Local.X) <= FingerGripBoxHalfExtentCm.X
			&& FMath::Abs(Local.Y) <= FingerGripBoxHalfExtentCm.Y
			&& FMath::Abs(Local.Z) <= FingerGripBoxHalfExtentCm.Z;
		if (bInside)
		{
			const FVector Remaining = FingerGripBoxHalfExtentCm - Local.GetAbs();
			int32 Axis = 0;
			if (Remaining.Y < Remaining.X) Axis = 1;
			if (Remaining.Z < Remaining[Axis]) Axis = 2;
			Surface[Axis] = (Local[Axis] < 0.0f ? -1.0f : 1.0f)
				* FingerGripBoxHalfExtentCm[Axis];
		}
		return FingerGripBoxCenterComponent
			+ FingerGripBoxAxesComponent[0] * Surface.X
			+ FingerGripBoxAxesComponent[1] * Surface.Y
			+ FingerGripBoxAxesComponent[2] * Surface.Z;
	};

	static const TCHAR* Fingers[5] = {
		TEXT("thumb"), TEXT("index"), TEXT("middle"),
		TEXT("ring"), TEXT("pinky")};
	static constexpr float TerminalRatios[5] = {
		1.28036f, 1.13130f, 1.18566f, 1.08567f, 1.11869f};
	constexpr float TargetClearanceCm = 0.65f;
	constexpr float MinimumCenterClearanceCm = 0.10f;

	for (int32 FingerIndex = 0; FingerIndex < 5; ++FingerIndex)
	{
		FCompactPoseBoneIndex Chain[3];
		bool bComplete = true;
		for (int32 Joint = 0; Joint < 3; ++Joint)
		{
			FContactBoneReference Ref(FName(*FString::Printf(TEXT("%s_%s%d"),
				Side, Fingers[FingerIndex], Joint + 1)));
			Ref.Initialize(Bones);
			Chain[Joint] = Ref.GetCompactPoseIndex(Bones);
			bComplete = bComplete && Chain[Joint] != INDEX_NONE;
		}
		if (!bComplete)
		{
			continue;
		}

		FCSPose<FCompactPose> InitialPose;
		InitialPose.InitPose(Output.Pose);
		const FVector InitialP2 = InitialPose
			.GetComponentSpaceTransform(Chain[1]).GetLocation();
		const FVector InitialP3 = InitialPose
			.GetComponentSpaceTransform(Chain[2]).GetLocation();
		const FTransform InitialTerminalCS = InitialPose
			.GetComponentSpaceTransform(Chain[2]);
		const FVector TerminalAxisLocal = InitialTerminalCS
			.InverseTransformVectorNoScale(
				(InitialP3 - InitialP2).GetSafeNormal()).GetSafeNormal();
		const float TerminalRatio = TerminalRatios[FingerIndex];
		const auto Samples = [&Output, &Chain, TerminalAxisLocal, TerminalRatio]()
		{
			FCSPose<FCompactPose> Pose;
			Pose.InitPose(Output.Pose);
			const FVector P1 = Pose.GetComponentSpaceTransform(Chain[0]).GetLocation();
			const FVector P2 = Pose.GetComponentSpaceTransform(Chain[1]).GetLocation();
			const FTransform P3Transform =
				Pose.GetComponentSpaceTransform(Chain[2]);
			const FVector P3 = P3Transform.GetLocation();
			const FVector Distal = P3Transform
				.TransformVectorNoScale(TerminalAxisLocal).GetSafeNormal();
			const FVector Tip = P3 + Distal
				* (FVector::Distance(P2, P3) * TerminalRatio);
			return TArray<FVector, TInlineAllocator<7>>{
				P2, (P2 + P3) * 0.5f, P3,
				(P3 + Tip) * 0.5f, Tip,
				(P1 + P2) * 0.5f, P1};
		};
		const TArray<FVector, TInlineAllocator<7>> InitialSamples = Samples();
		const FVector FingerDirection =
			(InitialSamples[4] - InitialSamples[6]).GetSafeNormal();
		const FVector TowardSurface =
			(ClosestBoxPoint(InitialSamples[4]) - InitialSamples[6]).GetSafeNormal();
		const FVector FlexAxis = FVector::CrossProduct(
			FingerDirection, TowardSurface).GetSafeNormal();
		if (FlexAxis.IsNearlyZero() || TerminalAxisLocal.IsNearlyZero())
		{
			continue;
		}

		FQuat OriginalLocal[3];
		for (int32 Joint = 0; Joint < 3; ++Joint)
		{
			OriginalLocal[Joint] = Output.Pose[Chain[Joint]].GetRotation();
		}
		const auto RestoreOriginal = [&Output, &Chain, &OriginalLocal]()
		{
			for (int32 Joint = 0; Joint < 3; ++Joint)
			{
				Output.Pose[Chain[Joint]].SetRotation(OriginalLocal[Joint]);
			}
		};
		const auto RotateJointComponent = [&Output, &Bones, &Chain](
			const int32 Joint, const FVector& Axis, const float Degrees)
		{
			if (FMath::Abs(Degrees) <= KINDA_SMALL_NUMBER) return;
			FCSPose<FCompactPose> Pose;
			Pose.InitPose(Output.Pose);
			const FTransform JointCS = Pose.GetComponentSpaceTransform(Chain[Joint]);
			FTransform RotatedCS = JointCS;
			RotatedCS.SetRotation((FQuat(Axis, FMath::DegreesToRadians(Degrees))
				* JointCS.GetRotation()).GetNormalized());
			const FCompactPoseBoneIndex Parent = Bones.GetParentBoneIndex(Chain[Joint]);
			const FTransform ParentCS = Parent != INDEX_NONE
				? Pose.GetComponentSpaceTransform(Parent) : FTransform::Identity;
			Output.Pose[Chain[Joint]].SetRotation(
				RotatedCS.GetRelativeTransform(ParentCS).GetRotation());
		};
		const auto ApplyAngles = [&RestoreOriginal, &RotateJointComponent,
				&FlexAxis, SolveAlpha](const float Angles[3])
		{
			RestoreOriginal();
			for (int32 Joint = 0; Joint < 3; ++Joint)
			{
				RotateJointComponent(Joint, FlexAxis,
					Angles[Joint] * SolveAlpha);
			}
		};
		const auto PoseScore = [&Samples, &SignedBoxDistance](const float Angles[3])
		{
			const TArray<FVector, TInlineAllocator<7>> Points = Samples();
			float Score = 6.0f * FMath::Square(
				SignedBoxDistance(Points[4]) - TargetClearanceCm);
			float Penetration = 0.0f;
			for (int32 Sample = 0; Sample < 5; ++Sample)
			{
				const float Distance = SignedBoxDistance(Points[Sample]);
				if (Distance < MinimumCenterClearanceCm)
				{
					Penetration += FMath::Square(
						MinimumCenterClearanceCm - Distance);
				}
			}
			// Penetration dominates. This term merely breaks ties in favour of the
			// smallest correction; it must not make a visibly intersecting authored
			// digit cheaper than a moderate anatomical bend.
			const float NaturalPenalty = 0.0004f * (
				FMath::Square(Angles[0]) + 1.4f * FMath::Square(Angles[1])
				+ 1.8f * FMath::Square(Angles[2]));
			return 600.0f * Penetration + Score + NaturalPenalty;
		};
		const auto RigidFingerScore = [&Samples, &SignedBoxDistance](
			const float Curl)
		{
			const TArray<FVector, TInlineAllocator<7>> Points = Samples();
			const float TipDistance = SignedBoxDistance(Points[4]);
			float Value = 4.0f * FMath::Square(
				TipDistance - TargetClearanceCm);
			float Penetration = 0.0f;
			for (int32 Sample = 0; Sample < 5; ++Sample)
			{
				const float Distance = SignedBoxDistance(Points[Sample]);
				if (Distance < -0.10f)
				{
					Penetration += FMath::Square(-Distance + 0.10f);
				}
				if (Distance < 0.25f)
				{
					Value += 200.0f * FMath::Square(0.25f - Distance);
				}
			}
			if (Penetration > KINDA_SMALL_NUMBER)
			{
				return 1000000.0f + 10000.0f * Penetration + Value;
			}
			return Value + 2.0f * Curl * Curl;
		};

		float BestAngles[3] = {0.0f, 0.0f, 0.0f};
		ApplyAngles(BestAngles);
		float BestScore = PoseScore(BestAngles);
		if (FingerIndex == 0)
		{
			// A thumb is not three independent hinges. Search two coupled modes:
			// Bow produces a natural C-shaped wrap, while Saddle preserves opposition
			// by counter-rotating the middle phalanx. This excludes the spike and
			// accordion poses admitted by independent per-joint fitting.
			const auto ApplyThumbPose = [&RestoreOriginal, &RotateJointComponent,
				&FingerDirection, &FlexAxis, SolveAlpha](
				const float Twist, const float Bow, const float Saddle)
			{
				RestoreOriginal();
				RotateJointComponent(0, FingerDirection, Twist * SolveAlpha);
				const FVector TwistedFlexAxis = FQuat(
					FingerDirection, FMath::DegreesToRadians(Twist * SolveAlpha))
					.RotateVector(FlexAxis).GetSafeNormal();
				const float Angles[3] = {
					Bow + Saddle,
					0.62f * Bow - 0.72f * Saddle,
					0.34f * Bow + 0.42f * Saddle};
				for (int32 Joint = 0; Joint < 3; ++Joint)
				{
					RotateJointComponent(Joint, TwistedFlexAxis,
						Angles[Joint] * SolveAlpha);
				}
			};
			float BestTwist = 0.0f;
			float BestBow = 0.0f;
			float BestSaddle = 0.0f;
			if (HandIndex == 0)
			{
				// The left authored thumb begins on the wrong side of the local
				// bending plane. A coarse global search avoids the local minimum where
				// it escapes several centimetres away from the box.
				for (float Twist = -40.0f; Twist <= 40.1f; Twist += 8.0f)
				{
					for (float Bow = -48.0f; Bow <= 48.1f; Bow += 8.0f)
					{
						for (float Saddle = -36.0f;
							Saddle <= 36.1f; Saddle += 8.0f)
						{
							const float CandidateAngles[3] = {
								Bow + Saddle,
								0.62f * Bow - 0.72f * Saddle,
								0.34f * Bow + 0.42f * Saddle};
							ApplyThumbPose(Twist, Bow, Saddle);
							const float CandidateScore = PoseScore(CandidateAngles)
								+ 0.0004f * FMath::Square(Twist);
							if (CandidateScore < BestScore)
							{
								BestScore = CandidateScore;
								BestTwist = Twist;
								BestBow = Bow;
								BestSaddle = Saddle;
							}
						}
					}
				}
			}
			else
			{
				for (int32 Pass = 0; Pass < 3; ++Pass)
				{
					for (int32 Mode = 0; Mode < 3; ++Mode)
					{
						const float Limit = Mode == 0 ? 32.0f
							: Mode == 1 ? 44.0f : 32.0f;
						float ModeBestValue = Mode == 0 ? BestTwist
							: Mode == 1 ? BestBow : BestSaddle;
						float ModeBestScore = BestScore;
						for (float Candidate = -Limit;
							Candidate <= Limit + 0.1f; Candidate += 4.0f)
						{
							const float Twist = Mode == 0 ? Candidate : BestTwist;
							const float Bow = Mode == 1 ? Candidate : BestBow;
							const float Saddle = Mode == 2 ? Candidate : BestSaddle;
							const float CandidateAngles[3] = {
								Bow + Saddle,
								0.62f * Bow - 0.72f * Saddle,
								0.34f * Bow + 0.42f * Saddle};
							ApplyThumbPose(Twist, Bow, Saddle);
							const float CandidateScore = PoseScore(CandidateAngles)
								+ 0.0004f * FMath::Square(Twist);
							if (CandidateScore < ModeBestScore)
							{
								ModeBestScore = CandidateScore;
								ModeBestValue = Candidate;
							}
						}
						if (Mode == 0) BestTwist = ModeBestValue;
						else if (Mode == 1) BestBow = ModeBestValue;
						else BestSaddle = ModeBestValue;
						BestScore = ModeBestScore;
					}
				}
			}
			ApplyThumbPose(BestTwist, BestBow, BestSaddle);
			continue;
		}
		else
		{
			// Preserve the complete authored PIP/DIP shape. Only swing the digit at
			// its knuckle so straight source fingers remain straight along the face.
			BestScore = RigidFingerScore(0.0f);
			const float JointDegrees = FingerIndex == 1 ? 52.0f : 40.0f;
			for (int32 Step = -12; Step <= 12; ++Step)
			{
				const float Curl = 0.08f * static_cast<float>(Step);
				const float CandidateAngles[3] = {
					JointDegrees * Curl, 0.0f, 0.0f};
				ApplyAngles(CandidateAngles);
				const float CandidateScore = RigidFingerScore(Curl);
				if (CandidateScore < BestScore)
				{
					BestScore = CandidateScore;
					BestAngles[0] = CandidateAngles[0];
				}
			}
		}
		ApplyAngles(BestAngles);
	}
}

bool FNavigationInPlaceAnimInstanceProxy::AlignWristForFingerGrip(
	FPoseContext& Output, const TCHAR* Side,
	const FVector& SurfaceNormalComponent, const float Alpha,
	const float MaxCorrectionDegrees) const
{
	const float BlendAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	const FVector OutwardNormal = SurfaceNormalComponent.GetSafeNormal();
	if (BlendAlpha <= KINDA_SMALL_NUMBER || OutwardNormal.IsNearlyZero())
	{
		return false;
	}
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	FContactBoneReference WristRef(FName(*FString::Printf(TEXT("%s_wrist"), Side)));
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
		FContactBoneReference BaseRef(FName(*FString::Printf(
			TEXT("%s_%s1"), Side, Finger)));
		FContactBoneReference TipRef(FName(*FString::Printf(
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
	// Wrist orientation uses the anatomical metacarpal axis, not the already
	// curled base-to-tip ray.  The latter changes as the digit solver runs and
	// can flip the reconstructed palm frame by almost 180 degrees.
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
	// First point the anatomical palm into the object, then remove the remaining
	// wrist roll around that normal so the fingers lie in the face tangent plane.
	// On the SMPL-X UE skeleton this geometric cross product is the dorsal
	// (back-of-hand) normal.  Point it outward so the palmar surface faces the box.
	// A plane has two equivalent normals. Select the sign closest to the
	// authored hand frame, so making the palm parallel to the box cannot demand
	// a gratuitous 120--180 degree flip. Which skin side faces the object remains
	// authored by the source motion; this pass only fixes plane parallelism.
	const FVector DesiredPalm = FVector::DotProduct(CurrentPalm, OutwardNormal)
		>= 0.0f ? OutwardNormal : -OutwardNormal;
	const FQuat PalmDelta = FQuat::FindBetweenNormals(CurrentPalm, DesiredPalm);
	FVector RotatedRay = PalmDelta.RotateVector(CurrentRay);
	RotatedRay = FVector::VectorPlaneProject(RotatedRay, DesiredPalm).GetSafeNormal();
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
	const float MaximumAngle = FMath::DegreesToRadians(
		FMath::Max(0.0f, MaxCorrectionDegrees));
	const float AppliedAngle = FMath::Clamp(
		DeltaAngle * BlendAlpha, -MaximumAngle, MaximumAngle);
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

	// Plane alignment changes the skin geometry around a fixed wrist centre.
	// Preserve the accepted contact's coordinates *within* the box face, and
	// remove only the residual normal gap by translating the complete rigid hand.
	// Both hands move along opposing face normals, so their midpoint (and the
	// wrist-driven prop translation) remains unchanged. The arm follows through a
	// length-preserving two-bone solve; no finger or wrist translation is stretched.
	if (bFingerGripBoxValid)
	{
		FCSPose<FCompactPose> AlignedPose;
		AlignedPose.InitPose(Output.Pose);
		FVector AlignedBaseCentroid = FVector::ZeroVector;
		int32 AlignedBaseCount = 0;
		for (const TCHAR* Finger : {TEXT("index"), TEXT("middle"),
			TEXT("ring"), TEXT("pinky")})
		{
			FContactBoneReference BaseRef(FName(*FString::Printf(
				TEXT("%s_%s1"), Side, Finger)));
			BaseRef.Initialize(Bones);
			const FCompactPoseBoneIndex BaseIndex = BaseRef.GetCompactPoseIndex(Bones);
			if (BaseIndex != INDEX_NONE)
			{
				AlignedBaseCentroid += AlignedPose
					.GetComponentSpaceTransform(BaseIndex).GetLocation();
				++AlignedBaseCount;
			}
		}
		if (AlignedBaseCount > 0)
		{
			AlignedBaseCentroid /= static_cast<float>(AlignedBaseCount);
			const float FaceExtent =
				FMath::Abs(FVector::DotProduct(OutwardNormal,
					FingerGripBoxAxesComponent[0])) * FingerGripBoxHalfExtentCm.X
				+ FMath::Abs(FVector::DotProduct(OutwardNormal,
					FingerGripBoxAxesComponent[1])) * FingerGripBoxHalfExtentCm.Y
				+ FMath::Abs(FVector::DotProduct(OutwardNormal,
					FingerGripBoxAxesComponent[2])) * FingerGripBoxHalfExtentCm.Z;
			const FVector FacePoint = FingerGripBoxCenterComponent
				+ OutwardNormal * FaceExtent;
			const float CurrentGap = FVector::DotProduct(
				AlignedBaseCentroid - FacePoint, OutwardNormal);
			constexpr float DesiredKnuckleCenterGapCm = 0.75f;
			const float NormalShift = FMath::Clamp(
				DesiredKnuckleCenterGapCm - CurrentGap, -7.0f, 7.0f);
			if (FMath::Abs(NormalShift) > 0.05f)
			{
				FContactBoneReference ShoulderRef(FName(*FString::Printf(
					TEXT("%s_shoulder"), Side)));
				FContactBoneReference ElbowRef(FName(*FString::Printf(
					TEXT("%s_elbow"), Side)));
				ShoulderRef.Initialize(Bones);
				ElbowRef.Initialize(Bones);
				const FCompactPoseBoneIndex ShoulderIndex =
					ShoulderRef.GetCompactPoseIndex(Bones);
				const FCompactPoseBoneIndex ElbowIndex =
					ElbowRef.GetCompactPoseIndex(Bones);
				if (ShoulderIndex != INDEX_NONE && ElbowIndex != INDEX_NONE)
				{
					FTransform ShoulderCS = AlignedPose
						.GetComponentSpaceTransform(ShoulderIndex);
					FTransform ElbowCS = AlignedPose
						.GetComponentSpaceTransform(ElbowIndex);
					FTransform SolvedWristCS = AlignedPose
						.GetComponentSpaceTransform(WristIndex);
					const FTransform AuthoredShoulderCS = ShoulderCS;
					const FTransform AuthoredElbowCS = ElbowCS;
					const FTransform AuthoredWristCS = SolvedWristCS;
					const FVector Target = SolvedWristCS.GetLocation()
						+ OutwardNormal * NormalShift;
					AnimationCore::SolveTwoBoneIK(ShoulderCS, ElbowCS, SolvedWristCS,
						ElbowCS.GetLocation(), Target, false, 1.0f, 1.0f);
					const FVector AuthoredUpper = (AuthoredElbowCS.GetLocation()
						- AuthoredShoulderCS.GetLocation()).GetSafeNormal();
					const FVector SolvedUpper = (ElbowCS.GetLocation()
						- ShoulderCS.GetLocation()).GetSafeNormal();
					if (!AuthoredUpper.IsNearlyZero() && !SolvedUpper.IsNearlyZero())
					{
						ShoulderCS.SetRotation((FQuat::FindBetweenNormals(
							AuthoredUpper, SolvedUpper)
							* AuthoredShoulderCS.GetRotation()).GetNormalized());
					}
					const FVector AuthoredLower = (AuthoredWristCS.GetLocation()
						- AuthoredElbowCS.GetLocation()).GetSafeNormal();
					const FVector SolvedLower = (SolvedWristCS.GetLocation()
						- ElbowCS.GetLocation()).GetSafeNormal();
					if (!AuthoredLower.IsNearlyZero() && !SolvedLower.IsNearlyZero())
					{
						ElbowCS.SetRotation((FQuat::FindBetweenNormals(
							AuthoredLower, SolvedLower)
							* AuthoredElbowCS.GetRotation()).GetNormalized());
					}
					SolvedWristCS.SetRotation(AuthoredWristCS.GetRotation());
					const FCompactPoseBoneIndex ShoulderParent =
						Bones.GetParentBoneIndex(ShoulderIndex);
					const FTransform ShoulderParentCS = ShoulderParent != INDEX_NONE
						? AlignedPose.GetComponentSpaceTransform(ShoulderParent)
						: FTransform::Identity;
					const FTransform ShoulderLocal = ShoulderCS
						.GetRelativeTransform(ShoulderParentCS);
					const FTransform ElbowLocal = NavigationFootLock::SolvedLocalTransform(ElbowCS,
						AlignedPose.GetComponentSpaceTransform(Bones.GetParentBoneIndex(ElbowIndex)),
						AuthoredShoulderCS, ShoulderCS);
					const FTransform WristLocal = NavigationFootLock::SolvedLocalTransform(SolvedWristCS,
						AlignedPose.GetComponentSpaceTransform(Bones.GetParentBoneIndex(WristIndex)),
						AuthoredElbowCS, ElbowCS);
					const auto WriteRigid = [&Output, &Bones](
						const FCompactPoseBoneIndex Index, const FTransform& Solved)
					{
						Output.Pose[Index].SetRotation(Solved.GetRotation());
						Output.Pose[Index].SetTranslation(
							Bones.GetRefPoseTransform(Index).GetTranslation());
						Output.Pose[Index].SetScale3D(
							Bones.GetRefPoseTransform(Index).GetScale3D());
					};
					WriteRigid(ShoulderIndex, ShoulderLocal);
					WriteRigid(ElbowIndex, ElbowLocal);
					WriteRigid(WristIndex, WristLocal);
				}
			}
		}
	}
	return true;
}

bool FNavigationInPlaceAnimInstanceProxy::SolveHandContact(
	FPoseContext& Output, const FName Shoulder, const FName Elbow,
	const FName Wrist, const FVector& TargetComponent, const float Alpha,
	const FVector& SurfacePointComponent, const FVector& SurfaceNormalComponent,
	const float SurfaceClearanceCm, const bool bRightHand) const
{
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	FContactBoneReference ShoulderRef(Shoulder), ElbowRef(Elbow), WristRef(Wrist);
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
	const auto& GripRotation = GripWristComponentRotations[bRightHand ? 1 : 0];
	const FVector ContactError = TargetComponent - AuthoredWristCS.GetLocation();
	const FVector SurfaceNormal = SurfaceNormalComponent.GetSafeNormal();
	const bool bUseSurface = bHandSurfaceConstraintEnabled
		&& !SurfaceNormal.IsNearlyZero();
	float SurfaceNormalCorrectionCm = 0.0f;
	FVector FingerTipCentroidComponent = FVector::ZeroVector;
	int32 FingerTipCount = 0;
	FVector IndexBaseComponent = FVector::ZeroVector;
	FVector PinkyBaseComponent = FVector::ZeroVector;
	bool bHaveIndexBase = false;
	bool bHavePinkyBase = false;
	float MinFingerGapCm = TNumericLimits<float>::Max();
	if (bUseSurface)
	{
		const float WristGapCm = FVector::DotProduct(
			AuthoredWristCS.GetLocation() - SurfacePointComponent, SurfaceNormal);
		static const FName LeftHandBones[] = {
			TEXT("left_thumb1"), TEXT("left_thumb2"), TEXT("left_thumb3"),
			TEXT("left_index1"), TEXT("left_index2"), TEXT("left_index3"),
			TEXT("left_middle1"), TEXT("left_middle2"), TEXT("left_middle3"),
			TEXT("left_ring1"), TEXT("left_ring2"), TEXT("left_ring3"),
			TEXT("left_pinky1"), TEXT("left_pinky2"), TEXT("left_pinky3")};
		static const FName RightHandBones[] = {
			TEXT("right_thumb1"), TEXT("right_thumb2"), TEXT("right_thumb3"),
			TEXT("right_index1"), TEXT("right_index2"), TEXT("right_index3"),
			TEXT("right_middle1"), TEXT("right_middle2"), TEXT("right_middle3"),
			TEXT("right_ring1"), TEXT("right_ring2"), TEXT("right_ring3"),
			TEXT("right_pinky1"), TEXT("right_pinky2"), TEXT("right_pinky3")};
		const FName* HandBones = bRightHand ? RightHandBones : LeftHandBones;
		const int32 HandBoneCount = 15;
		for (int32 Bone = 0; Bone < HandBoneCount; ++Bone)
		{
			FContactBoneReference HandRef(HandBones[Bone]);
			HandRef.Initialize(Bones);
			const FCompactPoseBoneIndex HandIndex =
				HandRef.GetCompactPoseIndex(Bones);
			if (HandIndex != INDEX_NONE)
			{
				const FVector HandLocation =
					CSPose.GetComponentSpaceTransform(HandIndex).GetLocation();
				if (Bone == 3)
				{
					IndexBaseComponent = HandLocation;
					bHaveIndexBase = true;
				}
				else if (Bone == 12)
				{
					PinkyBaseComponent = HandLocation;
					bHavePinkyBase = true;
				}
				MinFingerGapCm = FMath::Min(MinFingerGapCm, FVector::DotProduct(
					HandLocation - SurfacePointComponent, SurfaceNormal));
				if (Bone % 3 == 2 && Bone >= 5)
				{
					FingerTipCentroidComponent += HandLocation;
					++FingerTipCount;
				}
			}
		}
		// Drive arm translation from the wrist/palm anchor, not distal finger
		// bones. Fingers are allowed to wrap across the contact plane; treating
		// their bone centres as penetration pushed the whole arm outward by a
		// hand length and created the visible air gap this constraint removes.
		// The signed wrist correction resolves both penetration and separation.
		// ContactTarget is the desired wrist centre while SurfacePoint is the
		// true palm/contact plane. Their signed separation includes the
		// anatomical wrist-to-palm offset and the requested palm clearance.
		// Keeping this offset prevents wrist IK from forcing the wrist bone onto
		// the palm plane and pushing the hand through the prop.
		const float DesiredWristGapCm = FVector::DotProduct(
			TargetComponent - SurfacePointComponent, SurfaceNormal);
		SurfaceNormalCorrectionCm = FMath::Clamp(
			DesiredWristGapCm - WristGapCm,
			-HandIKMaxSurfaceCorrectionCm, HandIKMaxSurfaceCorrectionCm);
	}
	const float ContactErrorCm = ContactError.Size();
	if (!GripRotation.IsSet() && ContactErrorCm <= KINDA_SMALL_NUMBER)
	{
		if (!bUseSurface
			|| FMath::Abs(SurfaceNormalCorrectionCm) <= KINDA_SMALL_NUMBER)
		{
			return true;
		}
	}
	// A contact far away from the authored wrist is a bad object calibration or
	// a discontinuous object trajectory, not retarget noise. Never let it become
	// a new arm pose. Between the full-weight and reject radii, use a smooth
	// robust loss so the correction fades before it can twist the character.
	if (!GripRotation.IsSet() && !bUseSurface && ContactErrorCm >= HandIKRejectErrorCm)
	{
		return false;
	}
	const FVector TangentialError = bUseSurface
		? ContactError - SurfaceNormal
			* FVector::DotProduct(ContactError, SurfaceNormal)
		: ContactError;
	const float RobustErrorCm = TangentialError.Size();
	const float OutlierT = FMath::Clamp(
		(RobustErrorCm - HandIKFullWeightErrorCm)
		/ (HandIKRejectErrorCm - HandIKFullWeightErrorCm), 0.0f, 1.0f);
	const float RobustWeight = 1.0f - FMath::SmoothStep(0.0f, 1.0f, OutlierT);
	const float BlendAlpha = (bUseSurface || GripRotation.IsSet())
		? FMath::Clamp(Alpha, 0.0f, 1.0f)
		: FMath::Clamp(Alpha * RobustWeight, 0.0f, 1.0f);
	if (BlendAlpha <= KINDA_SMALL_NUMBER)
	{
		return false;
	}
	FVector Correction = GripRotation.IsSet()
		? ContactError : ContactError.GetClampedToMaxSize(HandIKMaxCorrectionCm);
	if (bUseSurface)
	{
		const FVector TangentialCorrection = TangentialError.GetClampedToMaxSize(
			HandIKMaxSurfaceTangentialCorrectionCm);
		// SurfaceNormalCorrectionCm is signed: positive resolves penetration and
		// negative closes an air gap. Tangential contact remains independently
		// bounded around the authored pose.
		Correction = TangentialCorrection
			+ SurfaceNormal * SurfaceNormalCorrectionCm;
	}
	const FVector SoftTarget = AuthoredWristCS.GetLocation() + Correction;

	// Preserve the authored elbow bending plane and rigid segment lengths. The
	// solve target is capped around the authored wrist, so this pass only removes
	// small retarget/contact jitter and cannot drag the arm behind the torso.
	AnimationCore::SolveTwoBoneIK(
		ShoulderCS, ElbowCS, WristCS, ElbowCS.GetLocation(), SoftTarget,
		false, 1.0f, 1.0f);
	if (GripRotation.IsSet() && GripBoxHalfExtentCm.GetMin() > SMALL_NUMBER)
	{
		const FVector ShoulderPoint = ShoulderCS.GetLocation();
		const FVector WristPoint = WristCS.GetLocation();
		const FVector Axis = (WristPoint - ShoulderPoint).GetSafeNormal();
		const FVector ElbowOffset = ElbowCS.GetLocation() - ShoulderPoint;
		const double AxialDistance = ElbowOffset | Axis;
		const FVector Radial = ElbowOffset - Axis * AxialDistance;
		const double BendRadius = Radial.Size();
		const FVector BoxShoulder = ComponentToGripBox.TransformPosition(ShoulderPoint);
		const FVector BoxWrist = ComponentToGripBox.TransformPosition(WristPoint);
		const double ForearmRadius = FMath::Clamp(
			0.14 * FVector::Distance(BoxWrist,
				ComponentToGripBox.TransformPosition(ElbowCS.GetLocation())), 1.0, 4.5);
		const auto ClearanceCost = [&](const FVector& ElbowPoint)
		{
			const FVector BoxElbow = ComponentToGripBox.TransformPosition(ElbowPoint);
			double Cost = 0.0;
			for (int32 Sample = 0; Sample < 8; ++Sample)
			{
				// Taper the envelope near the wrist, where the palm owns box contact.
				const double T = static_cast<double>(Sample) / 8.0;
				const FVector ForearmPoint = FMath::Lerp(BoxElbow, BoxWrist, T);
				const FVector UpperArmPoint = FMath::Lerp(BoxElbow, BoxShoulder, T);
				for (const FVector& Point : {ForearmPoint, UpperArmPoint})
				{
					const FVector Excess = Point.GetAbs() - GripBoxHalfExtentCm;
					const double SignedDistance = Excess.ComponentMax(FVector::ZeroVector).Size()
						+ FMath::Min(Excess.GetMax(), 0.0);
					const double Radius = ForearmRadius * (1.0 - T * T * T);
					Cost += FMath::Square(FMath::Max(Radius - SignedDistance, 0.0));
				}
			}
			return Cost;
		};
		if (BendRadius > SMALL_NUMBER && !Axis.IsNearlyZero())
		{
			const int32 Hand = bRightHand ? 1 : 0;
			const FVector AuthoredPole = Radial / BendRadius;
			FVector SeedPole = AuthoredPole;
			double MaxAngle = UE_PI / 2.0;
			if (const auto& Previous = PreviousElbowPoleInBox[Hand]; Previous.IsSet())
			{
				const FVector Transported = ComponentToGripBox.InverseTransformVectorNoScale(Previous.GetValue());
				const FVector Projected = (Transported - Axis * (Transported | Axis)).GetSafeNormal();
				if (!Projected.IsNearlyZero())
				{
					SeedPole = Projected;
					const double ArmLength = ElbowOffset.Size() + FVector::Distance(WristPoint, ElbowCS.GetLocation());
					// Limit travel on the elbow circle as a fraction of actual arm length.
					MaxAngle = FMath::Min(MaxAngle, 2.4 * ArmLength * ElbowHistoryDeltaSeconds / BendRadius);
				}
			}
			// Rotate around the shoulder–wrist line to keep lengths and the grip fixed.
			double BestCost = TNumericLimits<double>::Max();
			double BestAngle = 0.0;
			const auto Consider = [&](double Angle)
			{
				const FVector Pole = FQuat(Axis, Angle).RotateVector(SeedPole);
				const FVector Candidate = ShoulderPoint + Axis * AxialDistance + Pole * BendRadius;
				const double AuthoredDeviation = FMath::Acos(FMath::Clamp(Pole | AuthoredPole, -1.0, 1.0));
				const double Cost = ClearanceCost(Candidate) + 2.0 * FMath::Square(AuthoredDeviation)
					+ (PreviousElbowPoleInBox[Hand].IsSet() ? 4.0 * FMath::Square(Angle) : 0.0);
				if (Cost < BestCost)
				{
					BestCost = Cost;
					BestAngle = Angle;
					ElbowCS.SetLocation(Candidate);
				}
			};
			Consider(0.0);
			const double CoarseStep = MaxAngle / 12.0;
			for (int32 Sample = 1; Sample <= 12; ++Sample)
			{
				Consider(CoarseStep * Sample);
				Consider(-CoarseStep * Sample);
			}
			for (double Fraction : {0.5, 0.25, 0.125})
			{
				const double Center = BestAngle;
				const double Step = CoarseStep * Fraction;
				Consider(FMath::Clamp(Center + Step, -MaxAngle, MaxAngle));
				Consider(FMath::Clamp(Center - Step, -MaxAngle, MaxAngle));
			}
			EvaluatedElbowPoleInBox[Hand] = ComponentToGripBox.TransformVectorNoScale(
				FQuat(Axis, BestAngle).RotateVector(SeedPole));
		}
	}
	const FVector AuthoredUpper = (AuthoredElbowCS.GetLocation()
		- AuthoredShoulderCS.GetLocation()).GetSafeNormal();
	const FVector SolvedUpper = (ElbowCS.GetLocation()
		- ShoulderCS.GetLocation()).GetSafeNormal();
	if (!AuthoredUpper.IsNearlyZero() && !SolvedUpper.IsNearlyZero())
	{
		ShoulderCS.SetRotation((FQuat::FindBetweenNormals(AuthoredUpper, SolvedUpper)
			* AuthoredShoulderCS.GetRotation()).GetNormalized());
	}
	const FVector AuthoredLower = (AuthoredWristCS.GetLocation()
		- AuthoredElbowCS.GetLocation()).GetSafeNormal();
	const FVector SolvedLower = (WristCS.GetLocation()
		- ElbowCS.GetLocation()).GetSafeNormal();
	if (!AuthoredLower.IsNearlyZero() && !SolvedLower.IsNearlyZero())
	{
		ElbowCS.SetRotation((FQuat::FindBetweenNormals(AuthoredLower, SolvedLower)
			* AuthoredElbowCS.GetRotation()).GetNormalized());
	}
	FQuat WristRotation = GripRotation.Get(AuthoredWristCS.GetRotation());
	if (bUseSurface && FingerTipCount > 0)
	{
		FingerTipCentroidComponent /= static_cast<float>(FingerTipCount);
		const FVector AuthoredFingerDirection =
			(FingerTipCentroidComponent - AuthoredWristCS.GetLocation()).GetSafeNormal();
		// Positioning the wrist bone on a face is insufficient for a visible
		// grasp: retargeted SMPL-X wrists can leave the palm facing the camera
		// while every finger floats beside the object.  Estimate the evaluated
		// palm plane from the index/pinky bases and long-finger ray, then rotate
		// the wrist so the nearest side of that palm faces into the contacted
		// surface.  Choosing the closer sign avoids a gratuitous 180-degree flip
		// when left/right skeleton axes use opposite handedness.
		if (bHaveIndexBase && bHavePinkyBase
			&& !AuthoredFingerDirection.IsNearlyZero())
		{
			const FVector AcrossPalm =
				(IndexBaseComponent - PinkyBaseComponent).GetSafeNormal();
			FVector PalmNormal = FVector::CrossProduct(
				AcrossPalm, AuthoredFingerDirection).GetSafeNormal();
			const FVector DesiredPalm = -SurfaceNormal;
			if (!PalmNormal.IsNearlyZero())
			{
				if (FVector::DotProduct(PalmNormal, DesiredPalm) < 0.0f)
				{
					PalmNormal *= -1.0f;
				}
				const FQuat PalmAlignment = FQuat::FindBetweenNormals(
					PalmNormal, DesiredPalm);
				WristRotation = (PalmAlignment
					* AuthoredWristCS.GetRotation()).GetNormalized();
			}
		}
		const float FingerInwardAlignment = FVector::DotProduct(
			AuthoredFingerDirection, SurfaceNormal);
		// A strongly inward-pointing retargeted palm drives every distal finger
		// through the box even after the wrist itself reaches the face. Turn the
		// hand into the tangent plane with a small outward bias. Mild authored
		// wrapping is preserved.
		if ((!bHaveIndexBase || !bHavePinkyBase)
			&& !AuthoredFingerDirection.IsNearlyZero()
			&& MinFingerGapCm < SurfaceClearanceCm
			&& FingerInwardAlignment < 0.45f)
		{
			FVector TangentDirection = AuthoredFingerDirection
				- SurfaceNormal * FingerInwardAlignment;
			if (TangentDirection.Normalize())
			{
				const FVector DesiredFingerDirection =
					(TangentDirection + SurfaceNormal * 0.5f).GetSafeNormal();
				WristRotation = (FQuat::FindBetweenNormals(
					AuthoredFingerDirection, DesiredFingerDirection)
					* AuthoredWristCS.GetRotation()).GetNormalized();
			}
		}
	}
	WristCS.SetRotation(WristRotation);

	const FCompactPoseBoneIndex ShoulderParent = Bones.GetParentBoneIndex(ShoulderIndex);
	const FTransform ParentCS = ShoulderParent != INDEX_NONE
		? CSPose.GetComponentSpaceTransform(ShoulderParent) : FTransform::Identity;
	const FTransform SolvedShoulderLocal = ShoulderCS.GetRelativeTransform(ParentCS);
	const FTransform SolvedElbowLocal = NavigationFootLock::SolvedLocalTransform(ElbowCS,
		CSPose.GetComponentSpaceTransform(Bones.GetParentBoneIndex(ElbowIndex)),
		AuthoredShoulderCS, ShoulderCS);
	const FTransform SolvedWristLocal = NavigationFootLock::SolvedLocalTransform(WristCS,
		CSPose.GetComponentSpaceTransform(Bones.GetParentBoneIndex(WristIndex)),
		AuthoredElbowCS, ElbowCS);
	const auto BlendRigid = [&Output, &Bones, BlendAlpha](
		const FCompactPoseBoneIndex Index, const FTransform& Solved)
	{
		FTransform& Local = Output.Pose[Index];
		Local.SetRotation(FQuat::Slerp(
			Local.GetRotation(), Solved.GetRotation(), BlendAlpha).GetNormalized());
		const FTransform& Reference = Bones.GetRefPoseTransform(Index);
		Local.SetTranslation(Reference.GetTranslation());
		Local.SetScale3D(Reference.GetScale3D());
	};
	BlendRigid(ShoulderIndex, SolvedShoulderLocal);
	BlendRigid(ElbowIndex, SolvedElbowLocal);
	BlendRigid(WristIndex, SolvedWristLocal);
	if (bUseSurface && !bFingerGripTargetsEnabled)
	{
		CurlContactFingers(Output, bRightHand ? TEXT("right") : TEXT("left"),
			SurfaceNormal, BlendAlpha);
	}
	return true;
}

void FNavigationInPlaceAnimInstanceProxy::CurlContactFingers(
	FPoseContext& Output, const TCHAR* Side,
	const FVector& SurfaceNormalComponent, const float Alpha) const
{
	const float CurlAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	if (CurlAlpha <= KINDA_SMALL_NUMBER || SurfaceNormalComponent.IsNearlyZero())
	{
		return;
	}
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	FContactBoneReference WristRef(FName(*FString::Printf(TEXT("%s_wrist"), Side)));
	WristRef.Initialize(Bones);
	const FCompactPoseBoneIndex WristIndex = WristRef.GetCompactPoseIndex(Bones);
	if (WristIndex == INDEX_NONE)
	{
		return;
	}
	FCSPose<FCompactPose> InitialPose;
	InitialPose.InitPose(Output.Pose);
	const FVector WristLocation = InitialPose
		.GetComponentSpaceTransform(WristIndex).GetLocation();
	FVector TipCentroid = FVector::ZeroVector;
	int32 TipCount = 0;
	for (const TCHAR* Finger : {TEXT("index"), TEXT("middle"),
		TEXT("ring"), TEXT("pinky")})
	{
		FContactBoneReference TipRef(FName(*FString::Printf(TEXT("%s_%s3"), Side, Finger)));
		TipRef.Initialize(Bones);
		const FCompactPoseBoneIndex TipIndex = TipRef.GetCompactPoseIndex(Bones);
		if (TipIndex != INDEX_NONE)
		{
			TipCentroid += InitialPose.GetComponentSpaceTransform(TipIndex).GetLocation();
			++TipCount;
		}
	}
	if (TipCount == 0)
	{
		return;
	}
	const FVector FingerDirection =
		(TipCentroid / static_cast<float>(TipCount) - WristLocation).GetSafeNormal();
	// The object's outward normal points away from the palm.  Rotate the finger
	// ray toward the opposite direction so each phalanx closes into the grasp.
	const FVector PalmDirection = -SurfaceNormalComponent.GetSafeNormal();
	const FVector AxisComponent = FVector::CrossProduct(
		FingerDirection, PalmDirection).GetSafeNormal();
	if (AxisComponent.IsNearlyZero())
	{
		return;
	}
	for (const TCHAR* Finger : {TEXT("index"), TEXT("middle"),
		TEXT("ring"), TEXT("pinky")})
	{
		for (int32 Joint = 1; Joint <= 3; ++Joint)
		{
			FContactBoneReference BoneRef(FName(*FString::Printf(
				TEXT("%s_%s%d"), Side, Finger, Joint)));
			BoneRef.Initialize(Bones);
			const FCompactPoseBoneIndex Index = BoneRef.GetCompactPoseIndex(Bones);
			if (Index == INDEX_NONE)
			{
				continue;
			}
			FCSPose<FCompactPose> ComponentPose;
			ComponentPose.InitPose(Output.Pose);
			const FQuat BoneRotation = ComponentPose
				.GetComponentSpaceTransform(Index).GetRotation();
			const FVector AxisBone = BoneRotation.Inverse()
				.RotateVector(AxisComponent).GetSafeNormal();
			// The converted overlay can preserve broad arm/wrist motion while its
			// finger channels remain strongly splayed.  Pull the four fingers back
			// toward the mesh reference hand before applying a moderate wrap.  This
			// keeps them together over a box edge without recreating the previous
			// 45/65/30-degree circular fist.
			const float JointDegrees = Joint == 1 ? 28.0f
				: Joint == 2 ? 40.0f : 18.0f;
			FTransform& Local = Output.Pose[Index];
			const FQuat ReferenceRotation = Bones.GetRefPoseTransform(Index).GetRotation();
			const FQuat GatheredRotation = FQuat::Slerp(
				Local.GetRotation(), ReferenceRotation, 0.7f * CurlAlpha).GetNormalized();
			Local.SetRotation((GatheredRotation * FQuat(
				AxisBone, FMath::DegreesToRadians(JointDegrees * CurlAlpha)))
				.GetNormalized());
		}
	}
}

bool FNavigationInPlaceAnimInstanceProxy::SolveFingerGripTarget(
	FPoseContext& Output, const TCHAR* Side, const TCHAR* Finger,
	const FVector& TargetComponent, const FVector& SurfaceNormalComponent,
	const float Alpha) const
{
	const float BlendAlpha = FMath::Clamp(Alpha, 0.0f, 1.0f);
	if (BlendAlpha <= KINDA_SMALL_NUMBER)
	{
		return false;
	}
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	const auto BoneIndex = [&Bones, Side, Finger](const int32 Joint)
	{
		FContactBoneReference Ref(FName(*FString::Printf(
			TEXT("%s_%s%d"), Side, Finger, Joint)));
		Ref.Initialize(Bones);
		return Ref.GetCompactPoseIndex(Bones);
	};
	const FCompactPoseBoneIndex Index1 = BoneIndex(1);
	const FCompactPoseBoneIndex Index2 = BoneIndex(2);
	const FCompactPoseBoneIndex Index3 = BoneIndex(3);
	if (Index1 == INDEX_NONE || Index2 == INDEX_NONE || Index3 == INDEX_NONE)
	{
		return false;
	}

	FCSPose<FCompactPose> InitialPose;
	InitialPose.InitPose(Output.Pose);
	const FTransform Initial1 = InitialPose.GetComponentSpaceTransform(Index1);
	const FTransform Initial2 = InitialPose.GetComponentSpaceTransform(Index2);
	const FTransform Initial3 = InitialPose.GetComponentSpaceTransform(Index3);
	const FVector DistalDirection =
		(Initial3.GetLocation() - Initial2.GetLocation()).GetSafeNormal();
	const float TerminalLength = FVector::Distance(
		Initial2.GetLocation(), Initial3.GetLocation()) * 0.65f;
	if (DistalDirection.IsNearlyZero() || TerminalLength <= KINDA_SMALL_NUMBER)
	{
		return false;
	}
	const FVector TerminalAxisLocal = Initial3.GetRotation().Inverse()
		.RotateVector(DistalDirection).GetSafeNormal();
	const FVector InitialEnd = Initial3.GetLocation()
		+ DistalDirection * TerminalLength;
	FVector SurfaceNormal = SurfaceNormalComponent.GetSafeNormal();
	if (SurfaceNormal.IsNearlyZero())
	{
		// Finger grip outlives the arm-contact IK during the navigation handoff.
		// Recover the box-face outward normal from the endpoint and its projected
		// surface target instead of depending on the cleared arm constraint.
		SurfaceNormal = (InitialEnd - TargetComponent).GetSafeNormal();
	}
	if (SurfaceNormal.IsNearlyZero())
	{
		SurfaceNormal = (Initial1.GetLocation() - TargetComponent).GetSafeNormal();
	}
	if (!bFingerGripAlignWrist && !SurfaceNormal.IsNearlyZero())
	{
		// The immutable authored palm may straddle a box edge. Recover this
		// digit's own outward direction from its closest-point target rather than
		// reusing the wrist face for all five fingers.
		FVector DigitNormal = (InitialEnd - TargetComponent).GetSafeNormal();
		if (!DigitNormal.IsNearlyZero())
		{
			if (FVector::DotProduct(
				Initial1.GetLocation() - TargetComponent, DigitNormal) < 0.0f)
			{
				DigitNormal *= -1.0f;
			}
			SurfaceNormal = DigitNormal;
		}
		// The contact-optimized wrist is immutable. Fit the digit itself as three
		// consecutive surface segments instead of solving only a virtual fingertip.
		// A tip-only CCD solution may put joints 2/3 inside the box and fold the
		// terminal segment back out, which satisfies the endpoint numerically but
		// renders as a missing finger. For every phalanx, remove the current normal
		// gap by the end of that segment and retain its authored tangent direction.
		const TArray<FCompactPoseBoneIndex, TInlineAllocator<3>> SurfaceJoints = {
			Index1, Index2, Index3};
		for (int32 Segment = 0; Segment < SurfaceJoints.Num(); ++Segment)
		{
			FCSPose<FCompactPose> Pose;
			Pose.InitPose(Output.Pose);
			const FCompactPoseBoneIndex Joint = SurfaceJoints[Segment];
			const FTransform JointCS = Pose.GetComponentSpaceTransform(Joint);
			FVector CurrentDirection;
			float SegmentLength = TerminalLength;
			if (Segment < 2)
			{
				const FTransform ChildCS = Pose.GetComponentSpaceTransform(
					SurfaceJoints[Segment + 1]);
				CurrentDirection = ChildCS.GetLocation() - JointCS.GetLocation();
				SegmentLength = CurrentDirection.Size();
				CurrentDirection = CurrentDirection.GetSafeNormal();
			}
			else
			{
				CurrentDirection = JointCS.GetRotation()
					.RotateVector(TerminalAxisLocal).GetSafeNormal();
			}
			if (CurrentDirection.IsNearlyZero()
				|| SegmentLength <= KINDA_SMALL_NUMBER)
			{
				continue;
			}
			FVector Tangent = CurrentDirection - SurfaceNormal
				* FVector::DotProduct(CurrentDirection, SurfaceNormal);
			if (!Tangent.Normalize())
			{
				Tangent = TargetComponent - JointCS.GetLocation();
				Tangent -= SurfaceNormal
					* FVector::DotProduct(Tangent, SurfaceNormal);
				if (!Tangent.Normalize())
				{
					continue;
				}
			}
			const float NormalGap = FVector::DotProduct(
				JointCS.GetLocation() - TargetComponent, SurfaceNormal);
			const float NormalStep = FMath::Clamp(
				-NormalGap / SegmentLength, -0.8f, 0.8f);
			const FVector DesiredDirection = (
				Tangent * FMath::Sqrt(FMath::Max(
					0.0f, 1.0f - NormalStep * NormalStep))
				+ SurfaceNormal * NormalStep).GetSafeNormal();
			FQuat Delta = FQuat::FindBetweenNormals(
				CurrentDirection, DesiredDirection);
			Delta = FQuat::Slerp(FQuat::Identity, Delta, BlendAlpha).GetNormalized();
			FTransform SolvedCS = JointCS;
			SolvedCS.SetRotation((Delta * JointCS.GetRotation()).GetNormalized());
			const FCompactPoseBoneIndex Parent = Bones.GetParentBoneIndex(Joint);
			const FTransform ParentCS = Parent != INDEX_NONE
				? Pose.GetComponentSpaceTransform(Parent) : FTransform::Identity;
			Output.Pose[Joint].SetRotation(
				SolvedCS.GetRelativeTransform(ParentCS).GetRotation());
		}
		return true;
	}
	FVector GripTarget = TargetComponent;
	if (!SurfaceNormal.IsNearlyZero())
	{
		// The nearest point to a straight fingertip preserves the finger's full
		// reach and therefore admits the original flat pose as the exact solution.
		// Move the desired pad contact toward the base inside the same tangent plane.
		// This keeps the endpoint on the selected object face while requiring the
		// chain to shorten by bending around the surface.
		const FVector BaseOnSurface = Initial1.GetLocation()
			- SurfaceNormal * FVector::DotProduct(
				Initial1.GetLocation() - TargetComponent, SurfaceNormal);
		const float WrapFraction = FCString::Stricmp(Finger, TEXT("thumb")) == 0
			? 0.16f : 0.32f;
		GripTarget = FMath::Lerp(TargetComponent, BaseOnSurface, WrapFraction);
	}
	const FVector InitialRay =
		(InitialEnd - Initial1.GetLocation()).GetSafeNormal();
	const FVector TargetRay =
		(GripTarget - Initial1.GetLocation()).GetSafeNormal();
	FVector CurlAxis = FVector::CrossProduct(InitialRay, TargetRay).GetSafeNormal();
	if (CurlAxis.IsNearlyZero())
	{
		CurlAxis = FVector::CrossProduct(InitialRay,
			-SurfaceNormal).GetSafeNormal();
	}
	if (CurlAxis.IsNearlyZero())
	{
		CurlAxis = FVector::CrossProduct(
			InitialRay, FVector::UpVector).GetSafeNormal();
	}
	if (CurlAxis.IsNearlyZero())
	{
		return false;
	}

	const TArray<FCompactPoseBoneIndex, TInlineAllocator<3>> Joints = {
		Index3, Index2, Index1};
	const bool bStraightShortReach =
		FVector::CrossProduct(InitialRay, TargetRay).SizeSquared() < 1.0e-4f
		&& FVector::Distance(Initial1.GetLocation(), GripTarget)
			< FVector::Distance(Initial1.GetLocation(), InitialEnd) - 0.1f;
	if (bStraightShortReach)
	{
		// Direction-only CCD cannot leave a perfectly straight configuration when
		// the goal is on the same ray but closer. Seed the middle phalanx so the
		// following iterations can converge to the shorter, wrapped solution.
		FCSPose<FCompactPose> SeedPose;
		SeedPose.InitPose(Output.Pose);
		const FTransform JointCS = SeedPose.GetComponentSpaceTransform(Index2);
		FTransform SeededCS = JointCS;
		SeededCS.SetRotation((FQuat(CurlAxis,
			FMath::DegreesToRadians(10.0f) * BlendAlpha)
			* JointCS.GetRotation()).GetNormalized());
		const FCompactPoseBoneIndex Parent = Bones.GetParentBoneIndex(Index2);
		const FTransform ParentCS = Parent != INDEX_NONE
			? SeedPose.GetComponentSpaceTransform(Parent) : FTransform::Identity;
		Output.Pose[Index2].SetRotation(
			SeededCS.GetRelativeTransform(ParentCS).GetRotation());
	}
	for (int32 Iteration = 0; Iteration < 5; ++Iteration)
	{
		for (const FCompactPoseBoneIndex Joint : Joints)
		{
			FCSPose<FCompactPose> Pose;
			Pose.InitPose(Output.Pose);
			const FTransform JointCS = Pose.GetComponentSpaceTransform(Joint);
			const FTransform Current3 = Pose.GetComponentSpaceTransform(Index3);
			const FVector End = Current3.GetLocation()
				+ Current3.GetRotation().RotateVector(TerminalAxisLocal)
					* TerminalLength;
			FVector From = End - JointCS.GetLocation();
			FVector To = GripTarget - JointCS.GetLocation();
			From -= CurlAxis * FVector::DotProduct(From, CurlAxis);
			To -= CurlAxis * FVector::DotProduct(To, CurlAxis);
			if (!From.Normalize() || !To.Normalize())
			{
				continue;
			}
			const float SignedAngle = FMath::Atan2(
				FVector::DotProduct(CurlAxis, FVector::CrossProduct(From, To)),
				FVector::DotProduct(From, To));
			const float Step = FMath::Clamp(SignedAngle,
				-FMath::DegreesToRadians(18.0f),
				FMath::DegreesToRadians(18.0f)) * BlendAlpha;
			if (FMath::Abs(Step) <= KINDA_SMALL_NUMBER)
			{
				continue;
			}
			FTransform SolvedCS = JointCS;
			SolvedCS.SetRotation((FQuat(CurlAxis, Step)
				* JointCS.GetRotation()).GetNormalized());
			const FCompactPoseBoneIndex Parent = Bones.GetParentBoneIndex(Joint);
			const FTransform ParentCS = Parent != INDEX_NONE
				? Pose.GetComponentSpaceTransform(Parent) : FTransform::Identity;
			Output.Pose[Joint].SetRotation(
				SolvedCS.GetRelativeTransform(ParentCS).GetRotation());
		}
	}
	return true;
}

void FNavigationInPlaceAnimInstanceProxy::ApplyUpperBodyOverlay(FPoseContext& Output)
{
	if (!UpperBodyAnimation || UpperBodyAlpha <= KINDA_SMALL_NUMBER
		|| !UpperBodyAnimation->GetSkeleton())
	{
		return;
	}
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	const FReferenceSkeleton& MeshReference = Bones.GetReferenceSkeleton();
	const FReferenceSkeleton& SequenceReference =
		UpperBodyAnimation->GetSkeleton()->GetReferenceSkeleton();
	const int32 UpperRootMeshIndex = MeshReference.FindBoneIndex(UpperBodyRootBone);
	if (UpperRootMeshIndex == INDEX_NONE)
	{
		return;
	}
	// Extract through the same compact-pose path used by UE's sequence player.
	// Sampling individual skeleton indices with GetBoneTransform bypasses the
	// required-bones mapping and produced a pose that did not match playback of
	// the same sequence (most visibly, the hands spread apart during carry).
	FCompactPose OverlayPose;
	OverlayPose.SetBoneContainer(&Bones);
	FBlendedCurve OverlayCurve;
	OverlayCurve.InitFrom(Output.Curve);
	UE::Anim::FStackAttributeContainer OverlayAttributes;
	FAnimationPoseData OverlayPoseData(
		OverlayPose, OverlayCurve, OverlayAttributes);
	UpperBodyAnimation->GetAnimationPose(
		OverlayPoseData, FAnimExtractContext(UpperBodyTimeSeconds, true));
	const float LoopBlendWindow = FMath::Min(
		UpperBodyLoopBlendSeconds,
		(UpperBodyEndTimeSeconds - UpperBodyStartTimeSeconds) * 0.5f);
	const float LoopBlendStart = UpperBodyEndTimeSeconds - LoopBlendWindow;
	if (LoopBlendWindow > KINDA_SMALL_NUMBER
		&& UpperBodyTimeSeconds >= LoopBlendStart)
	{
		FCompactPose HeadPose;
		HeadPose.SetBoneContainer(&Bones);
		FBlendedCurve HeadCurve;
		HeadCurve.InitFrom(Output.Curve);
		UE::Anim::FStackAttributeContainer HeadAttributes;
		FAnimationPoseData HeadPoseData(HeadPose, HeadCurve, HeadAttributes);
		const float OverlapTime = UpperBodyTimeSeconds - LoopBlendStart;
		const float HeadTime = UpperBodyStartTimeSeconds + OverlapTime;
		UpperBodyAnimation->GetAnimationPose(
			HeadPoseData, FAnimExtractContext(HeadTime, true));
		const float LinearAlpha = FMath::Clamp(
			OverlapTime / LoopBlendWindow, 0.0f, 1.0f);
		const float SeamAlpha = FMath::SmoothStep(0.0f, 1.0f, LinearAlpha);
		for (const FCompactPoseBoneIndex BoneIndex : OverlayPose.ForEachBoneIndex())
		{
			FTransform SeamTransform;
			SeamTransform.Blend(OverlayPose[BoneIndex], HeadPose[BoneIndex], SeamAlpha);
			OverlayPose[BoneIndex] = SeamTransform;
		}
	}
	// The navigation base owns the pelvis, but the interaction clip owns the
	// complete upper-body pose. Copying only local rotations below spine1 makes
	// the authored torso inherit the locomotion pelvis rotation; the same arm
	// rotations can then move the wrists by many centimetres. Re-anchor the
	// overlay root in component space to the live pelvis location while keeping
	// its authored component-space offset and orientation. Descendants can keep
	// their authored local transforms, so the resulting upper body matches the
	// AnimSequence without replacing either leg branch.
	FCSPose<FCompactPose> BaseComponentPose;
	BaseComponentPose.InitPose(Output.Pose);
	FCSPose<FCompactPose> OverlayComponentPose;
	OverlayComponentPose.InitPose(OverlayPose);
	const FCompactPoseBoneIndex UpperRootCompactIndex =
		Bones.MakeCompactPoseIndex(FMeshPoseBoneIndex(UpperRootMeshIndex));
	const FCompactPoseBoneIndex UpperRootParentIndex =
		UpperRootCompactIndex != INDEX_NONE
		? Bones.GetParentBoneIndex(UpperRootCompactIndex)
		: FCompactPoseBoneIndex(INDEX_NONE);
	FTransform ReanchoredUpperRootLocal = FTransform::Identity;
	bool bHaveReanchoredUpperRoot = false;
	if (UpperRootCompactIndex != INDEX_NONE && UpperRootParentIndex != INDEX_NONE)
	{
		const FTransform AuthoredRootCS =
			OverlayComponentPose.GetComponentSpaceTransform(UpperRootCompactIndex);
		const FTransform AuthoredParentCS =
			OverlayComponentPose.GetComponentSpaceTransform(UpperRootParentIndex);
		const FTransform LiveParentCS =
			BaseComponentPose.GetComponentSpaceTransform(UpperRootParentIndex);
		// Express the authored upper body in the live navigation parent's frame.
		// This is a pose-derived frame calibration, not a forward/backward or
		// action-specific heading correction. Applying only translation leaves the
		// torso in its old component orientation while locomotion turns the pelvis,
		// which twists the shoulders and arms on route turns.
		const FQuat ParentFrameDelta = (
			LiveParentCS.GetRotation()
			* AuthoredParentCS.GetRotation().Inverse()).GetNormalized();
		FTransform DesiredRootCS = AuthoredRootCS;
		DesiredRootCS.SetRotation((
			ParentFrameDelta * AuthoredRootCS.GetRotation()).GetNormalized());
		DesiredRootCS.SetLocation(
			LiveParentCS.GetLocation()
			+ ParentFrameDelta.RotateVector(
				AuthoredRootCS.GetLocation() - AuthoredParentCS.GetLocation()));
		ReanchoredUpperRootLocal =
			DesiredRootCS.GetRelativeTransform(LiveParentCS);
		bHaveReanchoredUpperRoot = true;
	}
	for (const FCompactPoseBoneIndex BoneIndex : Output.Pose.ForEachBoneIndex())
	{
		const int32 MeshIndex = Bones.MakeMeshPoseIndex(BoneIndex).GetInt();
		bool bUpperBody = false;
		for (int32 Ancestor = MeshIndex; Ancestor != INDEX_NONE;
			Ancestor = MeshReference.GetParentIndex(Ancestor))
		{
			if (Ancestor == UpperRootMeshIndex)
			{
				bUpperBody = true;
				break;
			}
		}
		if (!bUpperBody)
		{
			continue;
		}
		const FName BoneName = MeshReference.GetBoneName(MeshIndex);
		if (SequenceReference.FindBoneIndex(BoneName) == INDEX_NONE)
		{
			continue;
		}
		// Match UHumanoidInteractionAnimInstance playback of this same asset:
		// imported per-bone translations are conversion artefacts, while the
		// authored rotations are the motion we want to preserve.  Keep the
		// character's anatomical segment lengths and scale so layering cannot
		// stretch the shoulders/arms or separate the hands from the object.
		FTransform OverlayTransform =
			bHaveReanchoredUpperRoot && BoneIndex == UpperRootCompactIndex
			? ReanchoredUpperRootLocal : OverlayPose[BoneIndex];
		const FTransform& Reference = Bones.GetRefPoseTransform(BoneIndex);
		if (BoneIndex != UpperRootCompactIndex || !bHaveReanchoredUpperRoot)
		{
			OverlayTransform.SetTranslation(Reference.GetTranslation());
		}
		OverlayTransform.SetScale3D(Reference.GetScale3D());
		FTransform Blended;
		Blended.Blend(Output.Pose[BoneIndex], OverlayTransform, UpperBodyAlpha);
		Output.Pose[BoneIndex] = Blended;
	}
}

void FNavigationInPlaceAnimInstanceProxy::ApplyPoseBlend(FPoseContext& Output)
{
	if (bExternalBlendSourcePending)
	{
		const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
		PoseBlendSource.SetNum(Output.Pose.GetNumBones());
		PoseBlendTargetHistory.SetNum(Output.Pose.GetNumBones());
		for (const FCompactPoseBoneIndex BoneIndex : Output.Pose.ForEachBoneIndex())
		{
			const int32 MeshIndex = Bones.MakeMeshPoseIndex(BoneIndex).GetInt();
			PoseBlendSource[BoneIndex.GetInt()] =
				ExternalBlendSourceSnapshot.LocalTransforms.IsValidIndex(MeshIndex)
				? ExternalBlendSourceSnapshot.LocalTransforms[MeshIndex]
				: Output.Pose[BoneIndex];
			PoseBlendTargetHistory[BoneIndex.GetInt()] = PoseBlendSource[BoneIndex.GetInt()].GetRotation();
		}
		bExternalBlendSourcePending = false;
	}
	if (PoseBlendDurationSeconds <= KINDA_SMALL_NUMBER
		|| PoseBlendSource.Num() != Output.Pose.GetNumBones()) return;
	const float LinearAlpha = FMath::Clamp(
		(PoseBlendElapsedSeconds - (bBlendRootAndPelvis ? PushReleaseSeconds : 0.0f)) / PoseBlendDurationSeconds, 0.0f, 1.0f);
	if (LinearAlpha >= 1.0f) return;
	const float Alpha = FMath::InterpEaseInOut(0.0f, 1.0f, LinearAlpha, 2.0f);
	const auto BlendBonePose = [this, &Output](FCompactPoseBoneIndex BoneIndex, float BoneAlpha)
	{
		const FTransform& Source = PoseBlendSource[BoneIndex.GetInt()];
		const FTransform& Target = Output.Pose[BoneIndex];
		FQuat ContinuousTarget = Target.GetRotation();
		FQuat& PreviousTarget = PoseBlendTargetHistory[BoneIndex.GetInt()];
		// Choosing the shortest arc against the frozen source every tick can
		// reverse the interpolation when a moving joint crosses 180 degrees.
		// Keep the incoming rotation on the same quaternion branch over time.
		ContinuousTarget.EnforceShortestArcWith(PreviousTarget);
		PreviousTarget = ContinuousTarget;
		FTransform Blended;
		Blended.Blend(Source, Target, BoneAlpha);
		Blended.SetRotation(FQuat::SlerpFullPath(Source.GetRotation(), ContinuousTarget, BoneAlpha));
		return Blended;
	};
	const FBoneContainer& BlendBones = Output.Pose.GetBoneContainer();
	const auto& ReferenceSkeleton = BlendBones.GetReferenceSkeleton();
	FBoneReference PelvisReference(PelvisBone);
	PelvisReference.Initialize(BlendBones);
	const FCompactPoseBoneIndex PelvisIndex = PelvisReference.GetCompactPoseIndex(BlendBones);
	const auto PelvisWorldZ = [&]()
	{
		FCSPose<FCompactPose> Pose;
		Pose.InitPose(Output.Pose);
		return FootLockComponentWorld.TransformPosition(
			Pose.GetComponentSpaceTransform(PelvisIndex).GetLocation()).Z;
	};
	TOptional<double> DesiredPelvisZ;
	if (FlatFloorZ && PoseBlendSourcePelvisZ && PelvisIndex != INDEX_NONE)
	{
		// The clips can encode vertical origin on different bones. Blend the
		// visible pelvic height in world space as a single degree of freedom.
		DesiredPelvisZ = FMath::Lerp(PoseBlendSourcePelvisZ.GetValue(), PelvisWorldZ(), Alpha);
	}
	const auto ComponentRotation = [&](FCompactPoseBoneIndex Index, bool bSource)
	{
		FQuat Rotation = FQuat::Identity;
		for (; Index != INDEX_NONE; Index = BlendBones.GetParentBoneIndex(Index))
		{
			const FTransform& Local = bSource ? PoseBlendSource[Index.GetInt()] : Output.Pose[Index];
			Rotation = Local.GetRotation() * Rotation;
		}
		return Rotation.GetNormalized();
	};
	TOptional<FQuat> BlendedPelvisComponentRotation;
	if (bPreserveFootLocksDuringPoseBlend && !bRebasedEntryPose && PelvisIndex != INDEX_NONE)
	{
		// Importers can distribute heading differently between the motion root
		// and pelvis. Interpolating those independently can add a full turn
		// even if the two visible pelvis orientations are close together.
		const FQuat Source = ComponentRotation(PelvisIndex, true);
		FQuat Target = ComponentRotation(PelvisIndex, false);
		Target.EnforceShortestArcWith(PoseBlendPelvisComponentTarget.Get(Source));
		PoseBlendPelvisComponentTarget = Target;
		BlendedPelvisComponentRotation = FQuat::SlerpFullPath(Source, Target, Alpha);
	}
	const FName ArmRoots[] = {
		ResolveNavigationBone(BlendBones, TEXT("left_collar")),
		ResolveNavigationBone(BlendBones, TEXT("right_collar")),
		ResolveNavigationBone(BlendBones, TEXT("left_shoulder")),
		ResolveNavigationBone(BlendBones, TEXT("right_shoulder"))};
	for (const FCompactPoseBoneIndex BoneIndex : Output.Pose.ForEachBoneIndex())
	{
		// A transition snapshot can come from an interaction clip whose root and
		// pelvis use a different authored Z origin (push differs from walk by more
		// than 80 cm). Keep the grounded target translation, but cross-fade the
		// root/pelvis rotation because it is the coordinate basis of every child.
		// Replacing that rotation on frame one swings continuous hands around the
		// torso even when all arm-local rotations still come from the snapshot.
		const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
		const int32 MeshIndex = Bones.MakeMeshPoseIndex(BoneIndex).GetInt();
		const FName BoneName = Bones.GetReferenceSkeleton().GetBoneName(MeshIndex);
		// A rebased Push snapshot already accounts for the component origin.
		// Preserve its compensated pelvis (including rotation) at alpha zero.
		if (!bBlendRootAndPelvis && !bRebasedEntryPose
			&& ((BoneName != PelvisBone && MotionRootBones.Contains(BoneName)) || MeshIndex == 0
				|| (BoneName == PelvisBone && !bBlendPelvisTranslation)))
		{
			const FVector TargetTranslation = Output.Pose[BoneIndex].GetTranslation();
			FTransform BlendedRoot = BlendBonePose(BoneIndex, Alpha);
			BlendedRoot.SetTranslation(TargetTranslation);
			Output.Pose[BoneIndex] = BlendedRoot;
			continue;
		}
		float BoneAlpha = Alpha;
		if (bBlendRootAndPelvis)
		{
			// Retract the arms while the supporting body and navigation heading
			// stay fixed. Only then blend the rest of the body into moving walk.
			bool bArm = false;
			for (int32 Parent = MeshIndex; Parent != INDEX_NONE; Parent = ReferenceSkeleton.GetParentIndex(Parent))
			{
				const FName Name = ReferenceSkeleton.GetBoneName(Parent);
				if (Algo::Find(ArmRoots, Name))
				{
					bArm = true;
					break;
				}
			}
			if (bArm) BoneAlpha = FMath::InterpEaseInOut(0.0f, 1.0f,
				FMath::Clamp(PoseBlendElapsedSeconds / PushReleaseSeconds, 0.0f, 1.0f), 2.0f);
		}
		Output.Pose[BoneIndex] = BlendBonePose(BoneIndex, BoneAlpha);
	}
	if (BlendedPelvisComponentRotation)
	{
		const FQuat Parent = ComponentRotation(BlendBones.GetParentBoneIndex(PelvisIndex), false);
		Output.Pose[PelvisIndex].SetRotation(
			(Parent.Inverse() * BlendedPelvisComponentRotation.GetValue()).GetNormalized());
	}
	if (DesiredPelvisZ)
	{
		const FVector Offset(0.0, 0.0, DesiredPelvisZ.GetValue() - PelvisWorldZ());
		Output.Pose[FCompactPoseBoneIndex(0)].AddToTranslation(
			FootLockComponentWorld.InverseTransformVector(Offset));
	}
}
