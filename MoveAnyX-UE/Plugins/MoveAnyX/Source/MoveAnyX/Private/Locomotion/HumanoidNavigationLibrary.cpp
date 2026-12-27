// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "HumanoidNavigationLibrary.h"
#include "HumanoidLocomotionLibrary.h"
#include "AnimationPoseReadiness.h"
#include "AnimActionComponent.h"
#include "HumanoidRig.h"
#include "NavigationInPlaceAnimInstance.h"
#include "CarryInteractionAnimInstance.h"
#include "HumanoidInteractionComponent.h"
#include "HumanoidInteractionAnimInstance.h"
#include "HumanoidPathMovement.h"
#include "EgoLocomotionCatalog.h"

#include "AIController.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "Components/CapsuleComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Animation/AnimInstance.h"
#include "Animation/AnimSequence.h"
#include "Animation/AnimSingleNodeInstance.h"
#include "Navigation/PathFollowingComponent.h"
#include "NavigationPath.h"
#include "NavigationSystem.h"
#include "Components/ArrowComponent.h"
#include "DrawDebugHelpers.h"
#include "HAL/IConsoleManager.h"
#include "CaptureManager.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonSerializer.h"
#include "VertexSensorActor.h"

// Animation mode remains owned by manual locomotion or the terrain coordinator.
// Navigation requests must not force walk/stair mode.
namespace
{
TAutoConsoleVariable<int32> CVarNavigationShowAxes(TEXT("MoveAnyX.Navigation.ShowAxes"), 0,
	TEXT("Show the actor, mesh, and pelvis facing diagnostics."));

bool IsNavigationAnimationCompatible(const UAnimSequence* Animation, const USkeletalMeshComponent* Mesh)
{
	return IsValid(Animation) && IsValid(Animation->GetSkeleton())
		&& IsValid(Mesh) && IsValid(Mesh->GetSkeletalMeshAsset())
		&& Animation->GetSkeleton()->IsCompatibleMesh(Mesh->GetSkeletalMeshAsset(), true);
}

float InferClipYawOffset(const USkeletalMesh& Mesh, const UAnimSequence& Animation,
	const FRotator& MeshRelativeRotation, const float SampleEnd)
{
	const FVector MeshForward = HumanoidRig::ResolveClipForward(Mesh, Animation, 0.0f, SampleEnd);
	const FVector ActorForward = MeshRelativeRotation.RotateVector(MeshForward).GetSafeNormal2D();
	const float Offset = ActorForward.IsNearlyZero() ? 0.0f : -ActorForward.Rotation().Yaw;
	UE_LOG(LogTemp, Verbose, TEXT("Navigation clip basis: %s mesh_relative_yaw=%.2f offset=%.2f"),
		*Animation.GetName(), MeshRelativeRotation.Yaw, Offset);
	return Offset;
}

float MatchWalkPhaseToTurnExit(const USkeletalMeshComponent& Mesh, const UAnimSequence& Walk,
	const UNavigationInPlaceAnimInstance& Player, float WalkYaw, float SavedTime)
{
	const USkeletalMesh* Asset = Mesh.GetSkeletalMeshAsset();
	if (!Asset || Walk.GetPlayLength() <= KINDA_SMALL_NUMBER) return SavedTime;
	const FName Pelvis = HumanoidRig::ResolveBone(*Asset, TEXT("pelvis"));
	const FName Feet[2] = {
		HumanoidRig::ResolveLeg(*Asset, true).Ankle, HumanoidRig::ResolveLeg(*Asset, false).Ankle};
	if (Pelvis.IsNone() || Feet[0].IsNone() || Feet[1].IsNone()) return SavedTime;

	const bool bPlanted[2] = {Player.IsLeftFootPlanted(), Player.IsRightFootPlanted()};
	const FName Curves[2] = {TEXT("footplant_l"), TEXT("footplant_r")};
	const FVector PelvisWorld = Mesh.GetSocketLocation(Pelvis);
	const FVector VisibleFeet[2] = {
		Mesh.GetSocketLocation(Feet[0]) - PelvisWorld, Mesh.GetSocketLocation(Feet[1]) - PelvisWorld};
	const FQuat ClipYaw = FRotator(0.0f, WalkYaw, 0.0f).Quaternion();
	const FTransform MeshWorld = Mesh.GetComponentTransform();
	constexpr int32 Samples = 48;
	float BestTime = SavedTime;
	double BestError = TNumericLimits<double>::Max();
	for (int32 Sample = 0; Sample < Samples; ++Sample)
	{
		const double Time = Walk.GetPlayLength() * Sample / Samples;
		const bool bCandidatePlant[2] = {
			Walk.EvaluateCurveData(Curves[0], FAnimExtractContext(Time), false) >= 0.5f,
			Walk.EvaluateCurveData(Curves[1], FAnimExtractContext(Time), false) >= 0.5f};
		// Only authored support provides enough information to resume at a
		// different phase. Leave ordinary unlabelled navigation clips alone.
		if ((!bCandidatePlant[0] && !bCandidatePlant[1])
			|| (bPlanted[0] && !bPlanted[1] && !bCandidatePlant[0])
			|| (bPlanted[1] && !bPlanted[0] && !bCandidatePlant[1]))
		{
			continue;
		}
		FTransform PelvisPose, LeftPose, RightPose;
		if (!HumanoidRig::SampleBoneComponent(Walk, Pelvis, Time, PelvisPose)
			|| !HumanoidRig::SampleBoneComponent(Walk, Feet[0], Time, LeftPose)
			|| !HumanoidRig::SampleBoneComponent(Walk, Feet[1], Time, RightPose))
		{
			return SavedTime;
		}
		const auto RelativeWorld = [&](const FTransform& Pose)
		{
			return MeshWorld.TransformVector(ClipYaw.RotateVector(
				Pose.GetLocation() - PelvisPose.GetLocation()));
		};
		const double Error = FVector::DistSquared(VisibleFeet[0], RelativeWorld(LeftPose))
			+ FVector::DistSquared(VisibleFeet[1], RelativeWorld(RightPose));
		if (Error < BestError)
		{
			BestError = Error;
			BestTime = Time;
		}
	}
	return BestTime;
}

bool CanAdvanceFromTurn(const ACharacter& Character, const float FacingOffsetDegrees)
{
	const USkeletalMeshComponent* Mesh = Character.GetMesh();
	const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	if (!Asset) return true;
	const FName PelvisBone = HumanoidRig::ResolveBone(*Asset, TEXT("pelvis"));
	const FName LeftAnkle = HumanoidRig::ResolveLeg(*Asset, true).Ankle;
	const FName RightAnkle = HumanoidRig::ResolveLeg(*Asset, false).Ankle;
	if (PelvisBone.IsNone() || LeftAnkle.IsNone() || RightAnkle.IsNone()) return true;

	const FVector Pelvis = Mesh->GetSocketLocation(PelvisBone);
	const FVector Left = Mesh->GetSocketLocation(LeftAnkle) - Pelvis;
	const FVector Right = Mesh->GetSocketLocation(RightAnkle) - Pelvis;
	const FVector Travel = FRotator(0.0f, Character.GetActorRotation().Yaw - FacingOffsetDegrees, 0.0f).Vector();
	const double StanceHeight = FMath::Max(0.0, -FMath::Min(Left.Z, Right.Z));
	// Allow the normal load transfer around the pelvis, scaled from the
	// displayed stance. If both feet are well behind it, let the swing
	// enter the new direction before advancing the root along the path.
	return FMath::Max(FVector::DotProduct(Left, Travel), FVector::DotProduct(Right, Travel))
		>= -StanceHeight * 0.10;
}

}

int32 UHumanoidNavigationStateComponent::ResolveTurn(ACharacter& Character, UEgoLocomotionCatalog*& Catalog,
	float TargetYaw, UAnimSequence*& Animation)
{
	Animation = nullptr;
	if (!Catalog || Catalog->TurnActions.IsEmpty()) Catalog = UEgoLocomotionCatalog::LoadDefault();
	if (!Catalog) return INDEX_NONE;
	const auto* State = Character.FindComponentByClass<UHumanoidNavigationStateComponent>();
	const auto* Profile = State ? State->NavigationProfile.Get() : nullptr;
	const auto* Mesh = Character.GetMesh();
	auto* Actions = Character.FindComponentByClass<UAnimActionComponent>();
	int32 Best = INDEX_NONE;
	float BestError = TNumericLimits<float>::Max();
	for (int32 Index = 0; Index < Catalog->TurnActions.Num(); ++Index)
	{
		const auto& Turn = Catalog->TurnActions[Index];
		const float Error = FMath::Abs(TargetYaw - Turn.NominalYaw);
		if (Turn.Name.IsNone() || TargetYaw * Turn.NominalYaw <= 0.0f || Error >= BestError)
			continue;
		const TSoftObjectPtr<UAnimSequence>* Override = Profile ? Profile->TurnAnimations.Find(Turn.Name) : nullptr;
		const FString ActionName = Turn.Name.ToString();
		FString ErrorMessage;
		UAnimSequence* Candidate = nullptr;
		if (Override)
			Candidate = Override->LoadSynchronous();
		else if (Actions && Actions->HasAnimationOverride(ActionName))
			Candidate = Actions->LoadSequence(ActionName, ErrorMessage);
		else
		{
			Candidate = Turn.Animation.Get();
			if (!IsNavigationAnimationCompatible(Candidate, Mesh) && Actions)
				Candidate = Actions->LoadSequence(ActionName, ErrorMessage);
		}
		if (!IsNavigationAnimationCompatible(Candidate, Mesh)
			|| Candidate->GetPlayLength() <= KINDA_SMALL_NUMBER || Candidate->RateScale <= 0.f)
			continue;
		Best = Index;
		BestError = Error;
		Animation = Candidate;
	}
	return Best;
}

float UHumanoidNavigationStateComponent::TurnSequenceYaw(const ACharacter& Character,
	const UAnimSequence& Animation, const FRotator& MeshRelativeRotation)
{
	const auto* State = Character.FindComponentByClass<UHumanoidNavigationStateComponent>();
	if (State && State->NavigationProfile) return State->NavigationProfile->ClipYawOffset;
	return InferClipYawOffset(*Character.GetMesh()->GetSkeletalMeshAsset(), Animation, MeshRelativeRotation, 0.f);
}

namespace
{
UArrowComponent* CreateFacingDebugArrow(
	ACharacter* Character, USceneComponent* Parent, const FName Socket,
	const FName Name, const FColor Color, const float Length,
	const FVector RelativeLocation)
{
	if (!IsValid(Character) || !IsValid(Parent))
	{
		return nullptr;
	}
	UArrowComponent* Arrow = NewObject<UArrowComponent>(Character, Name, RF_Transient);
	if (!IsValid(Arrow))
	{
		return nullptr;
	}
	Arrow->SetupAttachment(Parent, Socket);
	// Socket transforms can carry import scale even when the mesh component
	// itself is unit-scale. Debug lengths are expressed in world centimetres.
	Arrow->SetAbsolute(false, false, true);
	Arrow->SetRelativeLocation(RelativeLocation);
	Arrow->SetRelativeRotation(FRotator::ZeroRotator);
	Arrow->SetArrowColor(Color);
	Arrow->SetArrowLength(Length);
	Arrow->SetArrowSize(1.5f);
	Arrow->SetIsScreenSizeScaled(false);
	Arrow->SetTreatAsASprite(false);
	Arrow->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	Arrow->SetCanEverAffectNavigation(false);
	Character->AddInstanceComponent(Arrow);
	Arrow->RegisterComponent();
	Arrow->SetHiddenInGame(false);
	Arrow->SetVisibility(true, true);
	return Arrow;
}

void RestoreNavigationAnimationTickSettings(
	USkeletalMeshComponent* Mesh, UHumanoidNavigationStateComponent* State)
{
	if (!IsValid(Mesh) || !IsValid(State)
		|| !State->bHasSavedAnimationTickSettings)
	{
		return;
	}
	Mesh->bEnableUpdateRateOptimizations =
		State->bOriginalUpdateRateOptimizations;
	Mesh->VisibilityBasedAnimTickOption =
		static_cast<EVisibilityBasedAnimTickOption>(
			State->OriginalVisibilityTickOption);
	State->bHasSavedAnimationTickSettings = false;
}

void RestoreNavigationAnimation(ACharacter* Character, UHumanoidNavigationStateComponent* State)
{
	if (!IsValid(Character) || !IsValid(State) || !State->bOwnsNavigationAnimation)
	{
		return;
	}
	for (UArrowComponent* Arrow : {
		State->ActorForwardDebugArrow.Get(),
		State->MeshForwardDebugArrow.Get(),
		State->PelvisForwardDebugArrow.Get()})
	{
		if (IsValid(Arrow)) Arrow->SetHiddenInGame(true);
	}
	State->ClearPhysicalNavigation();
	if (USkeletalMeshComponent* Mesh = Character->GetMesh())
	{
		RestoreNavigationAnimationTickSettings(Mesh, State);
		// An interaction may have replaced the navigation instance after the AI
		// controller stopped. Never restore over that newer owner.
		if (Mesh->GetAnimClass() != UNavigationInPlaceAnimInstance::StaticClass())
		{
			State->bOwnsNavigationAnimation = false;
			return;
		}
		const EAnimationMode::Type OriginalMode =
			static_cast<EAnimationMode::Type>(State->OriginalAnimationMode);
		Mesh->SetAnimationMode(OriginalMode);
		if (OriginalMode == EAnimationMode::AnimationBlueprint)
		{
			Mesh->SetAnimInstanceClass(State->OriginalAnimClass);
		}
		Mesh->InitAnim(true);
	}
	State->bOwnsNavigationAnimation = false;
}

void HoldNavigationAnimation(ACharacter* Character, UHumanoidNavigationStateComponent* State)
{
	if (!IsValid(Character) || !IsValid(State)) return;
	State->ClearPhysicalNavigation();
	if (USkeletalMeshComponent* Mesh = Character->GetMesh())
	{
		if (UNavigationInPlaceAnimInstance* InPlace =
			Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()))
		{
			InPlace->SetPlaying(false);
			Mesh->RefreshBoneTransforms();
		}
		RestoreNavigationAnimationTickSettings(Mesh, State);
	}
	// Keep the last evaluated locomotion pose until the next animation owner
	// replaces it. Restoring a stopped interaction instance here exposes its
	// reference pose for one frame between consecutive navigation requests.
	State->bOwnsNavigationAnimation = false;
}

FHumanoidNavigationStatus FailureStatus(AActor* Humanoid, const FString& Error)
{
	FHumanoidNavigationStatus Result;
	Result.State = EHumanoidNavigationState::Failed;
	Result.Error = Error;
	if (IsValid(Humanoid))
	{
		Result.CurrentLocation = Humanoid->GetActorLocation();
	}
	return Result;
}

}

UHumanoidNavigationStateComponent::UHumanoidNavigationStateComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	PrimaryComponentTick.bStartWithTickEnabled = false;
	PrimaryComponentTick.TickGroup = TG_PostPhysics;
}

void UHumanoidNavigationStateComponent::ClearPushRelease()
{
	if (bPushReleasing)
	{
		if (ACharacter* Character = Cast<ACharacter>(GetOwner()))
		{
			if (USkeletalMeshComponent* Mesh = Character->GetMesh())
				Mesh->VisibilityBasedAnimTickOption = static_cast<EVisibilityBasedAnimTickOption>(SavedReleaseVisibilityTick);
		}
	}
	bPushReleasing = false;
	if (!bPhysicalNavigation)
	{
		SetComponentTickEnabled(false);
	}
}

void UHumanoidNavigationStateComponent::BeginPhysicalNavigation(
	UAnimSequence* WalkAnimation, const FName WalkAction, const float FacingOffsetDegrees)
{
	ACharacter* Character = Cast<ACharacter>(GetOwner());
	UCharacterMovementComponent* Movement = IsValid(Character)
		? Character->GetCharacterMovement() : nullptr;
	if (!IsValid(Character) || !IsValid(Movement))
	{
		return;
	}
	if (!bHasSavedRotationSettings)
	{
		bSavedOrientRotationToMovement = Movement->bOrientRotationToMovement;
		bSavedUseControllerDesiredRotation = Movement->bUseControllerDesiredRotation;
		bSavedUseControllerRotationYaw = Character->bUseControllerRotationYaw;
		bHasSavedRotationSettings = true;
	}
	Movement->bOrientRotationToMovement = false;
	Movement->bUseControllerDesiredRotation = false;
	Character->bUseControllerRotationYaw = false;
	NavigationWalkAnimation = WalkAnimation;
	NavigationTurnAnimation = nullptr;
	NavigationTurnProgress.Reset();
	bNavigationTurning = false;
	bWaitingForWalkSupport = false;
	NavigationWalkAction = WalkAction.ToString();
	WalkFacingOffsetDegrees = FacingOffsetDegrees;
	bPhysicalNavigation = true;
	NavigationTurnCooldownSeconds = 0.0f;
	NavigationTurnCount = 0;
	Status.bTurning = false;
	Status.LocomotionAction = NavigationWalkAction;
	Status.TurnAnimationAsset.Reset();
	Status.TurnProgress = 0.0f;
	Status.TurnTargetAngle = 0.0f;
	Status.TurnCount = 0;
	SetComponentTickEnabled(true);
}

void UHumanoidNavigationStateComponent::RestoreTurnExitAcceleration()
{
	if (!SavedTurnExitAcceleration) return;
	if (const ACharacter* Character = Cast<ACharacter>(GetOwner()))
	{
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
			Movement->MaxAcceleration = SavedTurnExitAcceleration.GetValue();
	}
	SavedTurnExitAcceleration.Reset();
}

void UHumanoidNavigationStateComponent::ClearPhysicalNavigation()
{
	RestoreTurnExitAcceleration();
	for (UArrowComponent* Arrow : {
		ActorForwardDebugArrow.Get(), MeshForwardDebugArrow.Get(),
		PelvisForwardDebugArrow.Get()})
	{
		if (IsValid(Arrow)) Arrow->SetHiddenInGame(true);
	}
	if (bHasSavedRotationSettings)
	{
		if (ACharacter* Character = Cast<ACharacter>(GetOwner()))
		{
			if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement())
			{
				Movement->bOrientRotationToMovement = bSavedOrientRotationToMovement;
				Movement->bUseControllerDesiredRotation = bSavedUseControllerDesiredRotation;
			}
			Character->bUseControllerRotationYaw = bSavedUseControllerRotationYaw;
		}
	}
	bPhysicalNavigation = false;
	NavigationWalkAction.Reset();
	WalkFacingOffsetDegrees = 0.0f;
	bNavigationTurning = false;
	bWaitingForWalkSupport = false;
	Status.bTurning = false;
	NavigationTurnAnimation = nullptr;
	NavigationWalkAnimation = nullptr;
	NavigationTurnProgress.Reset();
	bHasSavedRotationSettings = false;
	if (!bPushReleasing)
	{
		SetComponentTickEnabled(false);
	}
}

bool UHumanoidNavigationStateComponent::TryBeginPlantedTurn(float DeltaYaw, float WalkTime)
{
	auto* Character = CastChecked<ACharacter>(GetOwner());
	auto* Controller = Cast<AAIController>(Character->GetController());
	auto* Path = Controller ? Controller->GetPathFollowingComponent() : nullptr;
	const auto* Movement = Character->GetCharacterMovement();
	if (!Path || Path->GetStatus() != EPathFollowingStatus::Moving ||
		NavigationTurnCooldownSeconds > 0.0f || FMath::Abs(DeltaYaw) < TurnInPlaceEnterAngleDegrees ||
		!Movement->IsMovingOnGround() || !Movement->CurrentFloor.IsWalkableFloor())
		return false;

	const FHitResult& Floor = Movement->CurrentFloor.HitResult;
	FCollisionQueryParams TurnParams(SCENE_QUERY_STAT(HoiNavTurnFootprint), false, Character);
	const float Radius = FMath::Max(60.0f, Character->GetCapsuleComponent()->GetScaledCapsuleRadius());
	for (int32 I = 0; I < 8; ++I)
	{
		const float Angle = 2.0f * PI * I / 8.0f;
		FVector Point = Character->GetActorLocation() + FVector(FMath::Cos(Angle), FMath::Sin(Angle), 0.0f) * Radius;
		Point.Z = Floor.ImpactPoint.Z;
		FHitResult Hit;
		if (!GetWorld()->LineTraceSingleByChannel(Hit, Point + FVector(0,0,60),
			Point - FVector(0,0,60), ECC_Visibility, TurnParams) ||
			Hit.ImpactNormal.Z < Movement->GetWalkableFloorZ() ||
			FVector::DotProduct(Hit.ImpactNormal, Floor.ImpactNormal) < 0.985 ||
			FMath::Abs(FVector::DotProduct(Hit.ImpactPoint - Floor.ImpactPoint, Floor.ImpactNormal)) > 3.0)
			return false;
	}

	const auto* Locomotion = Character->FindComponentByClass<UHumanoidLocomotionComponent>();
	auto* Catalog = Locomotion && !Locomotion->LocomotionCatalog.IsNull()
		? Locomotion->LocomotionCatalog.LoadSynchronous() : nullptr;
	UAnimSequence* Animation = nullptr;
	const int32 TurnIndex = ResolveTurn(*Character, Catalog, DeltaYaw, Animation);
	if (TurnIndex == INDEX_NONE) return false;
	const auto* Turn = &Catalog->TurnActions[TurnIndex];

	const uint32 RequestID = Path->GetCurrentRequestId().GetID();
	Path->PauseMove(FAIRequestID(RequestID), EPathFollowingVelocityMode::Reset);
	if (Path->GetStatus() != EPathFollowingStatus::Paused) return false;

	NavigationTurnRequestID = RequestID;
	SavedWalkAnimationTimeSeconds = WalkTime;
	NavigationTurnAnimation = Animation;
	TurnClipYawOffset = TurnSequenceYaw(*Character, *Animation, CanonicalMeshRelativeRotation);
	NavigationTurnProgress = Turn->Progress;
	if (NavigationTurnProgress.Num() >= 2)
	{
		const float First = NavigationTurnProgress[0];
		const float Range = NavigationTurnProgress.Last() - First;
		float Previous = 0.0f;
		for (float& Value : NavigationTurnProgress)
		{
			Value = Range > KINDA_SMALL_NUMBER ? FMath::Clamp((Value - First) / Range, 0.0f, 1.0f) : Previous;
			Previous = Value = FMath::Max(Value, Previous);
		}
	}
	NavigationTurnStartYaw = Character->GetActorRotation().Yaw;
	NavigationTurnTargetYaw = DeltaYaw;
	NavigationTurnElapsedSeconds = 0.0f;
	NavigationTurnDurationSeconds = Animation->GetPlayLength();
	bNavigationTurning = true;
	Status.bTurning = true;
	Status.LocomotionAction = Turn->Name.ToString();
	Status.TurnAnimationAsset = Animation->GetPathName();
	Status.TurnProgress = 0.0f;
	Status.TurnTargetAngle = DeltaYaw;
	Status.TurnCount = ++NavigationTurnCount;
	return true;
}

void UHumanoidNavigationStateComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
	ACharacter* Character = Cast<ACharacter>(GetOwner());
	AAIController* Controller = Character ? Cast<AAIController>(Character->GetController()) : nullptr;
	UPathFollowingComponent* Path = Controller ? Controller->GetPathFollowingComponent() : nullptr;
	USkeletalMeshComponent* Mesh = Character ? Character->GetMesh() : nullptr;
	if (bPhysicalNavigation && IsValid(Character) && IsValid(Mesh)
		&& IsValid(Mesh->GetSkeletalMeshAsset()) && Character->GetWorld()
		&& CVarNavigationShowAxes.GetValueOnGameThread() != 0)
	{
		// UArrowComponent is editor-facing and may not render in a packaged/SPEAR
		// game view. Draw world-space axes every tick so runtime captures expose
		// whether the actor, mesh-relative basis, and animated pelvis disagree.
		UWorld* World = Character->GetWorld();
		const FVector Base = Character->GetActorLocation();
		DrawDebugDirectionalArrow(
			World, Base + FVector(0.0f, 0.0f, 65.0f),
			Base + FVector(0.0f, 0.0f, 65.0f)
				+ Character->GetActorForwardVector() * 160.0f,
			24.0f, FColor::Cyan, false, 0.08f, SDPG_Foreground, 5.0f);
		DrawDebugDirectionalArrow(
			World, Base + FVector(0.0f, 0.0f, 95.0f),
			Base + FVector(0.0f, 0.0f, 95.0f)
				+ Mesh->GetForwardVector() * 135.0f,
			20.0f, FColor::Red, false, 0.08f, SDPG_Foreground, 5.0f);
		const FName Pelvis = HumanoidRig::ResolveBone(*Mesh->GetSkeletalMeshAsset(), TEXT("pelvis"));
		const FTransform PelvisWorld = Mesh->GetSocketTransform(Pelvis, RTS_World);
		const FReferenceSkeleton& ReferenceSkeleton =
			Mesh->GetSkeletalMeshAsset()->GetRefSkeleton();
		const int32 PelvisIndex = ReferenceSkeleton.FindBoneIndex(Pelvis);
		float PelvisAnimationYawDelta = 0.0f;
		if (PelvisIndex != INDEX_NONE)
		{
			FTransform ReferencePelvisComponent = FTransform::Identity;
			const TArray<FTransform>& ReferencePose = ReferenceSkeleton.GetRefBonePose();
			for (int32 BoneIndex = PelvisIndex; BoneIndex != INDEX_NONE;
				BoneIndex = ReferenceSkeleton.GetParentIndex(BoneIndex))
			{
				ReferencePelvisComponent *= ReferencePose[BoneIndex];
			}
			const FTransform CurrentPelvisComponent = Mesh->GetSocketTransform(
				Pelvis, RTS_Component);
			PelvisAnimationYawDelta = FMath::FindDeltaAngleDegrees(
				ReferencePelvisComponent.Rotator().Yaw,
				CurrentPelvisComponent.Rotator().Yaw);
		}
		const FVector PelvisForward = Mesh->GetForwardVector().RotateAngleAxis(
			PelvisAnimationYawDelta, FVector::UpVector);
		if (GFrameCounter % 30 == 0)
		{
			UE_LOG(LogTemp, Display,
				TEXT("Navigation axes: actor_yaw=%.1f mesh_yaw=%.1f pelvis_animation_yaw_delta=%.1f"),
				Character->GetActorRotation().Yaw, Mesh->GetComponentRotation().Yaw,
				PelvisAnimationYawDelta);
		}
		DrawDebugDirectionalArrow(
			World, PelvisWorld.GetLocation(),
			PelvisWorld.GetLocation() + PelvisForward * 115.0f,
			18.0f, FColor::Yellow, false, 0.08f, SDPG_Foreground, 5.0f);
	}
	UNavigationInPlaceAnimInstance* InPlace = Mesh ? Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	const auto TransitionAnimation = [this, Mesh, InPlace](
		UAnimSequence* Animation, const bool bLooping, const float StartTime)
	{
		if (!IsValid(Mesh) || !IsValid(InPlace) || !IsValid(Animation))
		{
			return;
		}
		// SetAnimationAsset replaces the complete evaluated skeleton on its next
		// tick. Preserve the pose that is actually visible now, then cross-fade
		// every local bone into the new sequence. The root/pelvis translations
		// remain owned by grounded navigation, while their rotations are blended.
		FPoseSnapshot VisiblePose;
		Mesh->SnapshotPose(VisiblePose);
		TOptional<double> GroundedPelvisZ;
		if (InPlace->PreservesGroundedInteractionHeight() && Mesh->GetSkeletalMeshAsset())
		{
			const FName Binding = NavigationProfile ? NavigationProfile->PelvisBone : NAME_None;
			const FName Pelvis = UNavigationInPlaceAnimInstance::ResolvePelvisBone(
				*Mesh->GetSkeletalMeshAsset(), Binding);
			if (!Pelvis.IsNone()) GroundedPelvisZ = Mesh->GetSocketLocation(Pelvis).Z;
		}
		const float EntryTime = bLooping && VisiblePose.bIsValid
			? MatchWalkPhaseToTurnExit(*Mesh, *Animation, *InPlace, WalkClipYawOffset, StartTime)
			: StartTime;
		InPlace->SetClipYawOffset(Animation == NavigationTurnAnimation ? TurnClipYawOffset : WalkClipYawOffset);
		InPlace->SetAnimationAsset(Animation, bLooping, 1.0f);
		InPlace->PlayAnim(bLooping, 1.0f, EntryTime);
		if (VisiblePose.bIsValid)
		{
			InPlace->RequestPoseBlendFromSnapshot(
				VisiblePose, AnimationTransitionSeconds, false, true, true, false, GroundedPelvisZ);
		}
	};
	if (InPlace)
	{
		Status.bLeftFootPlanted = InPlace->IsLeftFootPlanted();
		Status.bRightFootPlanted = InPlace->IsRightFootPlanted();
		Status.LeftFootLockErrorCm = InPlace->GetLeftFootLockErrorCm();
		Status.RightFootLockErrorCm = InPlace->GetRightFootLockErrorCm();
		Status.MaxFootLockErrorCm = InPlace->GetMaxFootLockErrorCm();
	}
	NavigationTurnCooldownSeconds = FMath::Max(
		0.0f, NavigationTurnCooldownSeconds - DeltaTime);
	if (SavedTurnExitAcceleration)
	{
		TurnExitElapsedSeconds += DeltaTime;
		if (TurnExitElapsedSeconds >= AnimationTransitionSeconds)
			RestoreTurnExitAcceleration();
	}
	const bool bOwnsPausedTurnRequest = Path
		&& Path->GetCurrentRequestId().GetID() == NavigationTurnRequestID
		&& Path->GetStatus() == EPathFollowingStatus::Paused;
	const auto ResumeTurnExit = [this, Character, Controller]()
	{
		if (UCharacterMovementComponent* Movement = Character->GetCharacterMovement();
			Movement && AnimationTransitionSeconds > KINDA_SMALL_NUMBER)
		{
			RestoreTurnExitAcceleration();
			SavedTurnExitAcceleration = Movement->MaxAcceleration;
			Movement->MaxAcceleration = FMath::Min(Movement->MaxAcceleration,
				Movement->MaxWalkSpeed / AnimationTransitionSeconds);
			TurnExitElapsedSeconds = 0.0f;
		}
		bWaitingForWalkSupport = false;
		NavigationTurnCooldownSeconds = 0.35f;
		Controller->ResumeMove(FAIRequestID(NavigationTurnRequestID));
	};
	if (bWaitingForWalkSupport)
	{
		if (!bOwnsPausedTurnRequest)
		{
			bWaitingForWalkSupport = false;
		}
		else
		{
			TurnExitElapsedSeconds += DeltaTime;
			if (!InPlace || TurnExitElapsedSeconds >= AnimationTransitionSeconds
				|| CanAdvanceFromTurn(*Character, WalkFacingOffsetDegrees))
			{
				ResumeTurnExit();
			}
		}
	}
	else if (bPhysicalNavigation && Character && InPlace)
	{
		if (bNavigationTurning)
		{
			if (!bOwnsPausedTurnRequest || !IsValid(NavigationTurnAnimation))
			{
				if (IsValid(NavigationWalkAnimation))
				{
					TransitionAnimation(
						NavigationWalkAnimation, true, SavedWalkAnimationTimeSeconds);
				}
				bNavigationTurning = false;
				Status.bTurning = false;
				Status.LocomotionAction = NavigationWalkAction;
				NavigationTurnAnimation = nullptr;
				NavigationTurnProgress.Reset();
				NavigationTurnCooldownSeconds = 0.35f;
			}
			else
			{
				NavigationTurnElapsedSeconds += DeltaTime;
				const float Normalized = NavigationTurnDurationSeconds > KINDA_SMALL_NUMBER
					? FMath::Clamp(NavigationTurnElapsedSeconds
						/ NavigationTurnDurationSeconds, 0.0f, 1.0f)
					: 1.0f;
				float Progress = Normalized;
				if (NavigationTurnProgress.Num() >= 2)
				{
					const float Sample = Normalized
						* static_cast<float>(NavigationTurnProgress.Num() - 1);
					const int32 Lower = FMath::Min(
						FMath::FloorToInt(Sample), NavigationTurnProgress.Num() - 2);
					Progress = FMath::Lerp(
						NavigationTurnProgress[Lower],
						NavigationTurnProgress[Lower + 1], Sample - Lower);
				}
				FRotator Facing = Character->GetActorRotation();
				const float DesiredYaw = NavigationTurnStartYaw
					+ NavigationTurnTargetYaw * Progress;
				Facing.Yaw = FMath::FixedTurn(
					Facing.Yaw, DesiredYaw,
					FMath::Max(GentleTurnRateDegreesPerSecond, 0.0f) * DeltaTime);
				Character->SetActorRotation(Facing, ETeleportType::None);
				Status.bTurning = true;
				Status.TurnProgress = Progress;
				Status.TurnTargetAngle = NavigationTurnTargetYaw;
				const float FinalYaw = NavigationTurnStartYaw + NavigationTurnTargetYaw;
				if (Normalized >= 1.0f && FMath::Abs(FMath::FindDeltaAngleDegrees(
					Facing.Yaw, FinalYaw)) <= 0.1f)
				{
					Facing.Yaw = FinalYaw;
					Character->SetActorRotation(Facing, ETeleportType::None);
					if (IsValid(NavigationWalkAnimation))
					{
						TransitionAnimation(
							NavigationWalkAnimation, true, SavedWalkAnimationTimeSeconds);
						bWaitingForWalkSupport = AnimationTransitionSeconds > KINDA_SMALL_NUMBER
							&& !CanAdvanceFromTurn(*Character, WalkFacingOffsetDegrees);
						TurnExitElapsedSeconds = 0.0f;
					}
					if (!bWaitingForWalkSupport) ResumeTurnExit();
					bNavigationTurning = false;
					Status.bTurning = false;
					Status.LocomotionAction = NavigationWalkAction;
					Status.TurnProgress = 1.0f;
					NavigationTurnAnimation = nullptr;
					NavigationTurnProgress.Reset();
				}
			}
		}
		else if (Path && Path->GetStatus() == EPathFollowingStatus::Moving)
		{
			FVector Travel = Character->GetVelocity().GetSafeNormal2D();
			const FNavPathSharedPtr ActivePath = Path->GetPath();
			if (ActivePath.IsValid())
			{
				const TArray<FNavPathPoint>& Points = ActivePath->GetPathPoints();
				const int32 NextIndex = Path->GetNextPathIndex();
				if (Points.IsValidIndex(NextIndex))
				{
					const FVector PathTravel = (
						Points[NextIndex].Location - Character->GetActorLocation())
						.GetSafeNormal2D();
					if (!PathTravel.IsNearlyZero())
					{
						Travel = PathTravel;
					}
				}
			}
			if (!Travel.IsNearlyZero())
			{
				const float TargetYaw = Travel.Rotation().Yaw + WalkFacingOffsetDegrees;
				const float DeltaYaw = FMath::FindDeltaAngleDegrees(
					Character->GetActorRotation().Yaw, TargetYaw);
				if (TryBeginPlantedTurn(DeltaYaw, InPlace->GetCurrentTime()))
					TransitionAnimation(NavigationTurnAnimation, false, 0.0f);
				if (!bNavigationTurning)
				{
					FRotator Facing = Character->GetActorRotation();
					Facing.Yaw = FMath::FixedTurn(
						Facing.Yaw, TargetYaw,
						FMath::Max(GentleTurnRateDegreesPerSecond, 0.0f)
						* DeltaTime);
					Character->SetActorRotation(Facing, ETeleportType::None);
				}
			}
		}
	}
	if (bPushReleasing)
	{
		if (!Path || !InPlace
			|| Path->GetCurrentRequestId().GetID() != PushReleaseRequestID
			|| Path->GetStatus() != EPathFollowingStatus::Paused)
		{
			ClearPushRelease();
		}
		else if (InPlace->IsPushReleaseComplete())
		{
			InPlace->SetPlaying(true);
			Controller->ResumeMove(FAIRequestID(PushReleaseRequestID));
			ClearPushRelease();
		}
	}
}

UHumanoidNavigationStateComponent* UHumanoidNavigationLibrary::GetOrCreateState(AActor* Humanoid)
{
	if (!IsValid(Humanoid))
	{
		return nullptr;
	}
	if (UHumanoidNavigationStateComponent* Existing =
		Humanoid->FindComponentByClass<UHumanoidNavigationStateComponent>())
	{
		return Existing;
	}

	UHumanoidNavigationStateComponent* Component =
		NewObject<UHumanoidNavigationStateComponent>(Humanoid);
	if (!IsValid(Component))
	{
		return nullptr;
	}
	Humanoid->AddInstanceComponent(Component);
	Component->RegisterComponent();
	return Component;
}

bool UHumanoidNavigationLibrary::SetNavigationProfile(AActor* Humanoid, UHumanoidNavigationProfile* Profile)
{
	if (!IsValid(Cast<ACharacter>(Humanoid))) return false;
	UHumanoidNavigationStateComponent* State = GetOrCreateState(Humanoid);
	if (!IsValid(State) || State->Status.State == EHumanoidNavigationState::Moving
		|| State->Status.State == EHumanoidNavigationState::Paused) return false;
	State->NavigationProfile = Profile;
	return true;
}

FHumanoidNavigationStatus UHumanoidNavigationLibrary::NavigateTo(
	AActor* Humanoid,
	FVector Destination,
	float Speed,
	float AcceptanceRadius,
	float TransitionSeconds,
	float TurnRateDegreesPerSecond,
	bool bMoveBackward,
	USkinnedMeshComponent* EntryPoseSource,
	FName WalkAction,
	const FString& WalkAnimationAsset)
{
	const FName Forward(TEXT("walk_forward"));
	const FName Backward(TEXT("walk_backward"));
	const FName Left(TEXT("walk_left"));
	const FName Right(TEXT("walk_right"));
	if (WalkAction.IsNone()) WalkAction = bMoveBackward ? Backward : Forward;
	const bool bSidestep = WalkAction == Left || WalkAction == Right;
	if (WalkAction != Forward && WalkAction != Backward && !bSidestep)
	{
		return FailureStatus(Humanoid, TEXT("Unsupported walking action"));
	}
	const float FacingOffsetDegrees = WalkAction == Backward ? 180.0f
		: WalkAction == Left ? 90.0f : WalkAction == Right ? -90.0f : 0.0f;
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	if (!IsValid(Character))
	{
		return FailureStatus(Humanoid, TEXT("Humanoid must be a valid ACharacter"));
	}
	UWorld* World = Character->GetWorld();
	if (!IsValid(World))
	{
		return FailureStatus(Humanoid, TEXT("Humanoid has no valid world"));
	}

	UHumanoidNavigationStateComponent* State = GetOrCreateState(Character);
	if (!IsValid(State))
	{
		return FailureStatus(Humanoid, TEXT("Could not create navigation state"));
	}
	State->ClearPushRelease();
	State->ClearPhysicalNavigation();
	RestoreNavigationAnimation(Character, State);
	USkeletalMeshComponent* Mesh = Character->GetMesh();
	const bool bContinuingNavigation =
		Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()) != nullptr;
	FPoseSnapshot EntryPoseSnapshot;
	const bool bExternalEntry = EntryPoseSource != nullptr;
	const bool bGroundedPoseEntry = bExternalEntry
		|| Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance()) != nullptr;
	if (bExternalEntry)
	{
		if (!IsValid(EntryPoseSource) || EntryPoseSource->GetWorld() != World ||
			!Mesh->GetSkeletalMeshAsset() || EntryPoseSource->GetSkinnedAsset() != Mesh->GetSkeletalMeshAsset())
			return FailureStatus(Humanoid, TEXT("Navigation entry pose requires the same mesh asset in the same world"));
		const auto& Ref = Mesh->GetSkeletalMeshAsset()->GetRefSkeleton();
		const auto& Transforms = EntryPoseSource->GetComponentSpaceTransforms();
		if (Transforms.Num() != Ref.GetNum())
			return FailureStatus(Humanoid, TEXT("Navigation entry pose has not been evaluated"));
		for (int32 I = 0; I < Ref.GetNum(); ++I)
		{
			const int32 Parent = Ref.GetParentIndex(I);
			EntryPoseSnapshot.BoneNames.Add(Ref.GetBoneName(I));
			EntryPoseSnapshot.LocalTransforms.Add(Parent == INDEX_NONE ? Transforms[I] :
				Transforms[I].GetRelativeTransform(Transforms[Parent]));
		}
		EntryPoseSnapshot.SkeletalMeshName = Mesh->GetSkeletalMeshAsset()->GetFName();
		EntryPoseSnapshot.bIsValid = true;
	}
	else
	{
		Mesh->SnapshotPose(EntryPoseSnapshot);
		const bool bAuthoredEntryPose = SimCapturePose::CanBlendFromSnapshot(Mesh, EntryPoseSnapshot);
		if (!bAuthoredEntryPose) EntryPoseSnapshot.Reset();
		UE_LOG(LogTemp, Display, TEXT("[PoseEntry] navigation authored_blend_source=%d"), int32(bAuthoredEntryPose));
	}
	const FName PelvisBinding = State->NavigationProfile ? State->NavigationProfile->PelvisBone : NAME_None;
	const USkeletalMesh* MeshAsset = Mesh->GetSkeletalMeshAsset();
	const FName PelvisBone = MeshAsset ? UNavigationInPlaceAnimInstance::ResolvePelvisBone(
		*MeshAsset, PelvisBinding) : NAME_None;
	if (!PelvisBinding.IsNone() && PelvisBone.IsNone())
		return FailureStatus(Humanoid, TEXT("The navigation profile's pelvis binding is missing from the mesh"));
	const bool bHasEntryPelvis = !PelvisBone.IsNone();
	const FVector EntryPelvisWorldLocation = bHasEntryPelvis
		? Mesh->GetSocketLocation(PelvisBone) : FVector::ZeroVector;
	const FTransform EntryMeshWorld = bExternalEntry ? EntryPoseSource->GetComponentTransform() : Mesh->GetComponentTransform();
	const UHumanoidInteractionComponent* EntryInteraction =
		Character->FindComponentByClass<UHumanoidInteractionComponent>();
	const bool bBlendPushOrigin = EntryPoseSnapshot.bIsValid
		&& Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance())
		&& EntryInteraction && EntryInteraction->GetStatus().Kind == TEXT("push");

	UNavigationSystemV1* NavigationSystem =
		FNavigationSystem::GetCurrent<UNavigationSystemV1>(World);
	if (!IsValid(NavigationSystem))
	{
		State->Status = FailureStatus(Humanoid, TEXT("No navigation system"));
		return State->Status;
	}

	// Navigation lives on the supporting surface, while ACharacter's actor
	// location is the capsule centre.  Projecting that centre with a very tall
	// extent can select an elevated/disconnected polygon near the spawn point.
	// Query from the capsule foot so route planning and CharacterMovement use
	// the same walkable surface.
	FVector StartQuery = Character->GetActorLocation();
	if (const UCapsuleComponent* Capsule = Character->GetCapsuleComponent())
	{
		StartQuery.Z -= Capsule->GetScaledCapsuleHalfHeight();
	}
	const FVector QueryExtent(100.0f, 100.0f, 250.0f);
	FNavLocation ProjectedStart;
	FNavLocation ProjectedDestination;
	bool bStartOnNav = NavigationSystem->ProjectPointToNavigation(
		StartQuery, ProjectedStart, QueryExtent);
	bool bDestinationOnNav = NavigationSystem->ProjectPointToNavigation(
		Destination, ProjectedDestination, QueryExtent);
	if (!bStartOnNav || !bDestinationOnNav)
	{
		// Some game launches load the map before static Recast tiles are registered.
		// Build once here, then retry the projection instead of failing a valid map.
		NavigationSystem->Build();
		bStartOnNav = NavigationSystem->ProjectPointToNavigation(
			StartQuery, ProjectedStart, QueryExtent);
		bDestinationOnNav = NavigationSystem->ProjectPointToNavigation(
			Destination, ProjectedDestination, QueryExtent);
	}
	if (!bStartOnNav)
	{
		State->Status = FailureStatus(Humanoid, TEXT("Start is not on NavMesh"));
		return State->Status;
	}
	if (!bDestinationOnNav)
	{
		State->Status = FailureStatus(Humanoid, TEXT("Destination is not on NavMesh"));
		return State->Status;
	}
	UCharacterMovementComponent* Movement = Character->GetCharacterMovement();
	if (!IsValid(Movement))
	{
		State->Status = FailureStatus(Humanoid, TEXT("Character has no movement component"));
		return State->Status;
	}
	UAnimSequence* WalkTemplate = nullptr;
	bool bUsesProfileWalkBasis = false;
	float ClipYawOffset = 0.0f;
	if (IsValid(Mesh) && IsValid(Mesh->GetSkeletalMeshAsset()))
	{
		if (CVarNavigationShowAxes.GetValueOnGameThread() != 0)
		{
			if (!IsValid(State->ActorForwardDebugArrow))
			{
				State->ActorForwardDebugArrow = CreateFacingDebugArrow(
					Character, Character->GetRootComponent(), NAME_None,
					TEXT("NavigationActorForward"), FColor::Cyan, 95.0f,
					FVector(0.0f, 0.0f, 95.0f));
			}
			if (!IsValid(State->MeshForwardDebugArrow))
			{
				State->MeshForwardDebugArrow = CreateFacingDebugArrow(
					Character, Mesh, NAME_None, TEXT("NavigationMeshForward"),
					FColor::Red, 80.0f, FVector(0.0f, 0.0f, 115.0f));
			}
			if (!IsValid(State->PelvisForwardDebugArrow))
			{
				State->PelvisForwardDebugArrow = CreateFacingDebugArrow(
					Character, Mesh, HumanoidRig::ResolveBone(*Mesh->GetSkeletalMeshAsset(), TEXT("pelvis")),
					TEXT("NavigationPelvisForward"), FColor::Yellow, 70.0f,
					FVector::ZeroVector);
			}
			for (UArrowComponent* Arrow : {
				State->ActorForwardDebugArrow.Get(),
				State->MeshForwardDebugArrow.Get(),
				State->PelvisForwardDebugArrow.Get()})
			{
				if (IsValid(Arrow)) Arrow->SetHiddenInGame(false);
			}
		}
		const UHumanoidNavigationProfile* Profile = State->NavigationProfile.Get();
		const TSoftObjectPtr<UAnimSequence>* ConfiguredWalk = nullptr;
		if (Profile)
		{
			ConfiguredWalk = bSidestep ? Profile->SideStepAnimations.Find(WalkAction)
				: WalkAction == Backward ? &Profile->BackwardWalk : &Profile->ForwardWalk;
		}
		if (!WalkAnimationAsset.IsEmpty())
		{
			WalkTemplate = LoadObject<UAnimSequence>(nullptr, *WalkAnimationAsset);
			if (!IsNavigationAnimationCompatible(WalkTemplate, Mesh))
			{
				State->Status = FailureStatus(Humanoid, FString::Printf(
					TEXT("Walking animation '%s' is missing or incompatible with the active mesh"),
					*WalkAnimationAsset));
				return State->Status;
			}
		}
		else if (ConfiguredWalk)
		{
			UAnimSequence* Candidate = ConfiguredWalk->LoadSynchronous();
			if (IsNavigationAnimationCompatible(Candidate, Mesh))
			{
				WalkTemplate = Candidate;
				ClipYawOffset = Profile->ClipYawOffset;
				bUsesProfileWalkBasis = true;
			}
			else
			{
				State->Status = FailureStatus(Humanoid, TEXT("Navigation profile has no compatible walk clip for the requested direction"));
				return State->Status;
			}
		}
		else if (UAnimActionComponent* Actions = Character->FindComponentByClass<UAnimActionComponent>())
		{
			FString Error;
			WalkTemplate = Actions->LoadSequence(WalkAction.ToString(), Error);
			if (!WalkTemplate)
			{
				State->Status = FailureStatus(Humanoid, Error);
				return State->Status;
			}
		}
		if (IsValid(WalkTemplate))
		{
			UE_LOG(LogTemp, Display,
				TEXT("Humanoid navigation selected walk clip: %s for mesh %s"),
				*WalkTemplate->GetPathName(),
				*Mesh->GetSkeletalMeshAsset()->GetPathName());
		}
	}
	if (!IsValid(WalkTemplate))
	{
		State->Status = FailureStatus(
			Humanoid,
			TEXT("Configure a navigation profile or compatible walk_forward/walk_backward action for this mesh"));
		return State->Status;
	}
	if (!State->bHasCanonicalMeshTransform)
	{
		State->CanonicalMeshRelativeLocation = Mesh->GetRelativeLocation();
		State->CanonicalMeshRelativeRotation = Mesh->GetRelativeRotation();
		State->bHasCanonicalMeshTransform = true;
	}
	// A registered clip can have a different authored basis than the clips in
	// the rig's profile, even when it was imported against the same skeleton.
	State->WalkClipYawOffset = bUsesProfileWalkBasis ? ClipYawOffset
		: InferClipYawOffset(*MeshAsset, *WalkTemplate, State->CanonicalMeshRelativeRotation,
			WalkTemplate->GetPlayLength());
	Speed = FMath::Max(0.0f, Speed);
	AcceptanceRadius = FMath::Max(0.0f, AcceptanceRadius);
	State->AnimationTransitionSeconds = FMath::Max(TransitionSeconds, 0.0f);
	State->GentleTurnRateDegreesPerSecond = FMath::Max(
		TurnRateDegreesPerSecond, 0.0f);
	HumanoidPathMovement::Configure(*Character, Speed);
	if (bExternalEntry)
	{
		// Ramp the first steps out of the planted turn while retaining the
		// caller's requested cruising speed.
		constexpr float TimeToCruise = 0.35f;
		Movement->MaxAcceleration = Speed / TimeToCruise;
	}

	AAIController* Controller = Cast<AAIController>(Character->GetController());
	if (!IsValid(Controller))
	{
		Controller = World->SpawnActor<AAIController>();
		if (IsValid(Controller))
		{
			Controller->Possess(Character);
		}
	}
	if (!IsValid(Controller))
	{
		State->Status = FailureStatus(Humanoid, TEXT("Could not create AIController"));
		return State->Status;
	}
	// SPEAR game instances may start with ticking globally paused.  Explicitly
	// enable both participants so an accepted path request advances when the
	// caller steps/unpauses the world.
	Controller->SetActorTickEnabled(true);
	Controller->PrimaryActorTick.bCanEverTick = true;
	Character->SetActorTickEnabled(true);
	Movement->Activate(true);

	UPathFollowingComponent* PathFollowing = Controller->GetPathFollowingComponent();
	if (!IsValid(PathFollowing))
	{
		State->Status = FailureStatus(Humanoid, TEXT("No path-following component"));
		return State->Status;
	}
	PathFollowing->UpdateCachedComponents();
	if (!PathFollowing->IsPathFollowingAllowed())
	{
		State->Status = FailureStatus(Humanoid, TEXT("Path following is not allowed"));
		return State->Status;
	}

	Controller->StopMovement();
	State->AcceptanceRadius = AcceptanceRadius;
	State->RecoveryCount = 0;
	State->Status = FHumanoidNavigationStatus();
	State->Status.Destination = ProjectedDestination.Location;
	State->Status.CurrentLocation = Character->GetActorLocation();
	State->Status.RemainingDistance = FVector::Dist2D(
		State->Status.CurrentLocation, State->Status.Destination);
	State->Status.Speed = Speed;
	State->Status.RecoveryCount = 0;
	State->NavMeshSamples.Reset();
	const float MinX = FMath::Min(ProjectedStart.Location.X, ProjectedDestination.Location.X) - 300.0f;
	const float MaxX = FMath::Max(ProjectedStart.Location.X, ProjectedDestination.Location.X) + 300.0f;
	const float MinY = FMath::Min(ProjectedStart.Location.Y, ProjectedDestination.Location.Y) - 400.0f;
	const float MaxY = FMath::Max(ProjectedStart.Location.Y, ProjectedDestination.Location.Y) + 400.0f;
	for (float X = MinX; X <= MaxX; X += 50.0f)
	{
		for (float Y = MinY; Y <= MaxY; Y += 50.0f)
		{
			FNavLocation Sample;
			if (NavigationSystem->ProjectPointToNavigation(
				FVector(X, Y, ProjectedStart.Location.Z), Sample, FVector(20.0f, 20.0f, 500.0f)))
			{
				State->NavMeshSamples.Add(Sample.Location);
			}
		}
	}
	State->Status.NavMeshSamples = State->NavMeshSamples;
	State->RoutePoints.Reset();
	UNavigationPath* Route = UNavigationSystemV1::FindPathToLocationSynchronously(
		World, ProjectedStart.Location, ProjectedDestination.Location, Character);
	if (Route)
	{
		for (const FVector& Point : Route->PathPoints)
		{
			State->RoutePoints.Add(Point);
		}
	}
	State->Status.RoutePoints = State->RoutePoints;
	State->Status.NavMeshSamples = State->NavMeshSamples;
	if (State->RoutePoints.Num() > 1 &&
		FVector::Dist2D(State->RoutePoints.Last(), ProjectedDestination.Location) > AcceptanceRadius + 50.0f)
	{
		State->Status.State = EHumanoidNavigationState::Failed;
		State->Status.Error = FString::Printf(
			TEXT("NavMesh path is disconnected; last route point is %.1f cm from destination"),
			FVector::Dist2D(State->RoutePoints.Last(), ProjectedDestination.Location));
		FHumanoidNavigationStatus Result = State->Status;
		State->Status.RoutePoints.Reset();
		State->Status.NavMeshSamples.Reset();
		return Result;
	}
	const float InitialDistance = FVector::Dist2D(
		Character->GetActorLocation(), ProjectedDestination.Location);
	bool bRequestSuccessful = false;
	bool bAlreadyAtGoal = InitialDistance <= AcceptanceRadius;
	if (!bAlreadyAtGoal)
	{
		if (!Route || !Route->IsValid() || Route->IsPartial()
			|| Route->PathPoints.Num() < 2)
		{
			State->Status = FailureStatus(Humanoid,
				TEXT("NavMesh path is invalid or partial"));
			return State->Status;
		}
		// Execute the exact path validated and exposed above.  MoveToLocation would
		// perform a second path query; on routes with several corners that query can
		// be accepted initially and then stop early on a different corridor.  Using
		// this native path also keeps the reported RoutePoints identical to the path
		// the character actually follows.
		FNavPathSharedPtr NativePath = Route->GetPath();
		if (NativePath.IsValid())
		{
			// Take rotation ownership before RequestMove. CharacterMovement can
			// otherwise orient to the first path segment during the small interval
			// before the navigation animation is installed, producing a one-frame
			// heading snap at carry handoff.
			if (!State->bPhysicalNavigation)
			{
				State->BeginPhysicalNavigation(WalkTemplate, WalkAction, FacingOffsetDegrees);
			}
			NativePath->EnableRecalculationOnInvalidation(false);
			FAIMoveRequest MoveRequest(ProjectedDestination.Location);
			MoveRequest.SetAcceptanceRadius(AcceptanceRadius);
			MoveRequest.SetReachTestIncludesAgentRadius(false);
			MoveRequest.SetReachTestIncludesGoalRadius(false);
			MoveRequest.SetProjectGoalLocation(false);
			MoveRequest.SetAllowPartialPath(false);
			bRequestSuccessful = Controller->RequestMove(
				MoveRequest, NativePath).IsValid();
		}
	}

	if (bRequestSuccessful)
	{
		// Interaction clips apply a temporary pelvis-origin compensation to the
		// skeletal component. Restore the character's original grounded mesh
		// transform before evaluating locomotion, otherwise the walk clip inherits
		// the compensation and appears to move in mid-air.
		Mesh->SetRelativeLocation(State->CanonicalMeshRelativeLocation);
		Mesh->SetRelativeRotation(State->CanonicalMeshRelativeRotation);
		if (!State->bHasSavedAnimationTickSettings)
		{
			State->bOriginalUpdateRateOptimizations =
				Mesh->bEnableUpdateRateOptimizations;
			State->OriginalVisibilityTickOption =
				static_cast<uint8>(Mesh->VisibilityBasedAnimTickOption);
			State->bHasSavedAnimationTickSettings = true;
		}
		// Dataset generation and interaction constraints read bone transforms on
		// every simulation frame.  URO may otherwise skip pose evaluation while
		// still interpolating ComponentSpaceTransforms; the carried object then
		// follows stale wrists and visibly detaches from the authored grip.
		Mesh->bEnableUpdateRateOptimizations = false;
		Mesh->VisibilityBasedAnimTickOption =
			EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
		// A continuation can acquire the existing path without making a new request.
		if (!State->bPhysicalNavigation)
		{
			State->BeginPhysicalNavigation(WalkTemplate, WalkAction, FacingOffsetDegrees);
		}
		if ((bExternalEntry || bBlendPushOrigin) && EntryPoseSnapshot.LocalTransforms.Num() > 0)
		{
			// Re-express the visible pose in the restored locomotion component frame.
			// Only the skeleton root changes coordinates; all limb offsets/lengths
			// remain intact. Root and compensated pelvis can now blend continuously.
			EntryPoseSnapshot.LocalTransforms[0] =
				(EntryPoseSnapshot.LocalTransforms[0] * EntryMeshWorld)
				.GetRelativeTransform(Mesh->GetComponentTransform());
		}
		if (Mesh->GetAnimClass() != UNavigationInPlaceAnimInstance::StaticClass()
			&& Mesh->GetAnimClass() != UCarryInteractionAnimInstance::StaticClass())
		{
			State->OriginalAnimationMode = static_cast<uint8>(Mesh->GetAnimationMode());
			State->OriginalAnimClass = Mesh->GetAnimClass();
		}
		else if (Mesh->GetAnimClass() == UCarryInteractionAnimInstance::StaticClass()
			&& !State->OriginalAnimClass)
		{
			// Carry is a temporary owner, never the locomotion class to restore
			// when this navigation request finishes. Direct carries may not have
			// established a previous navigation owner, so use the saved entry.
			if (const UHumanoidInteractionComponent* Interaction =
				Character->FindComponentByClass<UHumanoidInteractionComponent>())
			{
				State->OriginalAnimationMode = Interaction->GetPreCarryAnimationMode();
				State->OriginalAnimClass = Interaction->GetPreCarryAnimClass();
			}
		}
		Mesh->SetAnimationMode(EAnimationMode::AnimationBlueprint);
		if (Mesh->GetAnimClass() != UNavigationInPlaceAnimInstance::StaticClass())
		{
			Mesh->SetAnimInstanceClass(UNavigationInPlaceAnimInstance::StaticClass());
		}
		if (UNavigationInPlaceAnimInstance* InPlace =
			Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()))
		{
			InPlace->SetPelvisBone(PelvisBone);
			InPlace->SetGroundClipOriginEnabled(bGroundedPoseEntry);
			// Start the required turn before the incoming walk can replace the landing
			// pose or move the capsule. Use the same turn policy as later route turns.
			bool bTurnAtEntry = false;
			if (bExternalEntry && State->RoutePoints.IsValidIndex(1))
			{
				const FVector Travel = (State->RoutePoints[1] - Character->GetActorLocation()).GetSafeNormal2D();
				const float TargetYaw = Travel.Rotation().Yaw + FacingOffsetDegrees;
				bTurnAtEntry = !Travel.IsNearlyZero() && State->TryBeginPlantedTurn(
					FMath::FindDeltaAngleDegrees(Character->GetActorRotation().Yaw, TargetYaw), 0.0f);
			}
			InPlace->SetClipYawOffset(bTurnAtEntry ? State->TurnClipYawOffset : State->WalkClipYawOffset);
			InPlace->SetAnimationAsset(bTurnAtEntry ? State->NavigationTurnAnimation.Get() : WalkTemplate, !bTurnAtEntry, 1.0f);
			InPlace->SetRootMotionMode(ERootMotionMode::NoRootMotionExtraction);
			InPlace->PlayAnim(!bTurnAtEntry, 1.0f, 0.0f);
			if (bBlendPushOrigin)
			{
				// Do not sweep a still-extended hand through the box by turning
				// the Character. Keep the original path; resume it after retraction.
				UPathFollowingComponent* Path = Controller->GetPathFollowingComponent();
				State->PushReleaseRequestID = Path->GetCurrentRequestId().GetID();
				if (Controller->PauseMove(FAIRequestID(State->PushReleaseRequestID)))
				{
					InPlace->SetPlaying(false);
					State->SavedReleaseVisibilityTick = static_cast<uint8>(Mesh->VisibilityBasedAnimTickOption);
					Mesh->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
					State->bPushReleasing = true;
					State->SetComponentTickEnabled(true);
				}
			}
			TOptional<double> GroundedPelvisZ;
			if (bGroundedPoseEntry && !bExternalEntry && !bBlendPushOrigin && bHasEntryPelvis)
			{
				GroundedPelvisZ = EntryPelvisWorldLocation.Z;
			}
			InPlace->RequestPoseBlendFromSnapshot(
				EntryPoseSnapshot, FMath::Max(TransitionSeconds, 0.0f), bBlendPushOrigin,
				bExternalEntry, bExternalEntry, bExternalEntry, GroundedPelvisZ);
			// SetAnimInstanceClass initializes to the reference pose. Evaluate the
			// configured sequence immediately so no captured frame can observe a
			// transient T-pose at spawn or at an interaction/navigation hand-off.
			const bool bAlignEntryPelvis = bHasEntryPelvis && !bContinuingNavigation && !bExternalEntry;
			InPlace->SetFlatFloorCorrectionEnabled(!bAlignEntryPelvis);
			Mesh->TickAnimation(0.0f, false);
			Mesh->RefreshBoneTransforms();
			if (bAlignEntryPelvis)
			{
				// Animation assets on the shared SMPL skeleton can have different
				// reference-root origins.  The pose snapshot blends articulation but
				// intentionally excludes root/pelvis, so align the new navigation
				// owner once in world space.  This keeps the visible body continuous
				// while CharacterMovement continues to own all later route motion.
				const FVector NavigationPelvisWorldLocation =
					Mesh->GetSocketLocation(PelvisBone);
				FVector AlignmentDelta =
					EntryPelvisWorldLocation - NavigationPelvisWorldLocation;
				// Keep the authored planar hand-off. The gait determines height
				// from its support geometry instead of inheriting a pickup crouch.
				if (bGroundedPoseEntry) AlignmentDelta.Z = 0.f;
				if (!AlignmentDelta.IsNearlyZero(0.01f))
				{
					Mesh->AddWorldOffset(
						AlignmentDelta, false, nullptr,
						ETeleportType::TeleportPhysics);
					Mesh->RefreshBoneTransforms();
				}
				State->CanonicalMeshRelativeLocation = Mesh->GetRelativeLocation();
				State->CanonicalMeshRelativeRotation = Mesh->GetRelativeRotation();
				State->bHasCanonicalMeshTransform = true;
			}
			InPlace->SetFlatFloorCorrectionEnabled(true);
			if (bGroundedPoseEntry && !bExternalEntry)
			{
				Mesh->TickAnimation(0.0f, false);
				Mesh->RefreshBoneTransforms();
			}
		}
		else
		{
			State->ClearPhysicalNavigation();
			State->Status = FailureStatus(Humanoid,
				TEXT("Could not create in-place navigation animation instance"));
			return State->Status;
		}
		State->bOwnsNavigationAnimation = true;
		State->Status.State = EHumanoidNavigationState::Moving;
	}
	else if (bAlreadyAtGoal)
	{
		State->Status.State = EHumanoidNavigationState::Reached;
		State->Status.RemainingDistance = 0.0f;
	}
	else
	{
		State->ClearPhysicalNavigation();
		State->Status.State = EHumanoidNavigationState::Failed;
		State->Status.Error = TEXT("RequestMove failed");
	}
	FHumanoidNavigationStatus InitialResult = State->Status;
	// Detailed route geometry is a one-shot response from NavigateTo.  Polling
	// GetNavigationStatus every frame must stay lightweight.
	State->Status.RoutePoints.Reset();
	State->Status.NavMeshSamples.Reset();
	return InitialResult;
}

bool UHumanoidNavigationLibrary::SetNavigationUpperBodyOverlay(
	AActor* Humanoid,
	const FString& AnimationAsset,
	const float StartTimeSeconds,
	const float EndTimeSeconds,
	const float PlayRate,
	const float BlendInSeconds,
	const float LoopBlendSeconds,
	const FName UpperBodyRoot)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	UNavigationInPlaceAnimInstance* InPlace = IsValid(Mesh)
		? Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	if (!IsValid(InPlace) || AnimationAsset.IsEmpty())
	{
		return false;
	}
	UAnimSequence* Animation = LoadObject<UAnimSequence>(nullptr, *AnimationAsset);
	if (!IsValid(Animation) || !IsValid(Animation->GetSkeleton())
		|| !IsValid(Mesh->GetSkeletalMeshAsset())
		|| !Animation->GetSkeleton()->IsCompatibleMesh(
			Mesh->GetSkeletalMeshAsset(), true))
	{
		return false;
	}
	const FName RootRole = UpperBodyRoot.IsNone() ? FName(TEXT("spine1")) : UpperBodyRoot;
	const FName ResolvedRoot = HumanoidRig::ResolveBone(*Mesh->GetSkeletalMeshAsset(), RootRole);
	if (ResolvedRoot.IsNone()) return false;
	return InPlace->ConfigureUpperBodyOverlay(
		Animation, StartTimeSeconds, EndTimeSeconds,
		PlayRate, BlendInSeconds, LoopBlendSeconds, ResolvedRoot);
}

bool UHumanoidNavigationLibrary::ClearNavigationUpperBodyOverlay(
	AActor* Humanoid, const float BlendOutSeconds)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	UNavigationInPlaceAnimInstance* InPlace = IsValid(Mesh)
		? Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	if (!IsValid(InPlace))
	{
		return false;
	}
	InPlace->ClearUpperBodyOverlay(BlendOutSeconds);
	return true;
}

float UHumanoidNavigationLibrary::GetNavigationUpperBodyOverlayTime(AActor* Humanoid)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	UNavigationInPlaceAnimInstance* InPlace = IsValid(Mesh)
		? Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	return IsValid(InPlace) ? InPlace->GetUpperBodyTimeSeconds() : -1.0f;
}

bool UHumanoidNavigationLibrary::SetNavigationHandContactIK(
	AActor* Humanoid, AActor* Target, const FVector LeftContactWorld,
	const FVector RightContactWorld, const float Alpha)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	UNavigationInPlaceAnimInstance* InPlace = IsValid(Mesh)
		? Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	if (!IsValid(InPlace) || !IsValid(Target))
	{
		return false;
	}
	const FTransform TargetWorld = Target->GetActorTransform();
	const bool bConfigured = InPlace->ConfigureHandContactIK(
		Target, TargetWorld.InverseTransformPosition(LeftContactWorld),
		TargetWorld.InverseTransformPosition(RightContactWorld), Alpha);
	return bConfigured;
}

bool UHumanoidNavigationLibrary::SetNavigationHandSurfaceContactIK(
	AActor* Humanoid, AActor* Target, const FVector LeftContactWorld,
	const FVector RightContactWorld, const FVector LeftSurfacePointWorld,
	const FVector LeftSurfaceNormalWorld, const FVector RightSurfacePointWorld,
	const FVector RightSurfaceNormalWorld, const float SurfaceClearanceCm,
	const float Alpha)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	UNavigationInPlaceAnimInstance* InPlace = IsValid(Mesh)
		? Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	if (!IsValid(InPlace) || !IsValid(Target)
		|| LeftSurfaceNormalWorld.IsNearlyZero()
		|| RightSurfaceNormalWorld.IsNearlyZero())
	{
		return false;
	}
	const FTransform TargetWorld = Target->GetActorTransform();
	const bool bConfigured = InPlace->ConfigureHandSurfaceContactIK(
		Target,
		TargetWorld.InverseTransformPosition(LeftContactWorld),
		TargetWorld.InverseTransformPosition(RightContactWorld),
		TargetWorld.InverseTransformPosition(LeftSurfacePointWorld),
		TargetWorld.InverseTransformVectorNoScale(
			LeftSurfaceNormalWorld).GetSafeNormal(),
		TargetWorld.InverseTransformPosition(RightSurfacePointWorld),
		TargetWorld.InverseTransformVectorNoScale(
			RightSurfaceNormalWorld).GetSafeNormal(),
		SurfaceClearanceCm, Alpha);
	if (bConfigured)
	{
		Mesh->TickAnimation(0.0f, false);
		Mesh->RefreshBoneTransforms();
	}
	return bConfigured;
}

bool UHumanoidNavigationLibrary::SetNavigationRigidHandGrip(AActor* Humanoid, AActor* Target,
	const FVector LeftWristLocal, const FVector RightWristLocal,
	const FRotator LeftWristRotationLocal, const FRotator RightWristRotationLocal,
	const FVector BoxHalfExtentCm)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	UNavigationInPlaceAnimInstance* InPlace = IsValid(Mesh)
		? Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	if (!IsValid(InPlace) || !InPlace->ConfigureRigidHandGrip(Target, LeftWristLocal,
		RightWristLocal, LeftWristRotationLocal, RightWristRotationLocal, BoxHalfExtentCm))
	{
		return false;
	}
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	return true;
}

bool UHumanoidNavigationLibrary::SetAuthoredBoxHandGrip(AActor* Humanoid, AActor* Target,
	const FVector LeftWristLocal, const FVector RightWristLocal, const float Alpha,
	const FRotator LeftWristRotationLocal, const FRotator RightWristRotationLocal, const bool bAlignWrist,
	const bool bAdaptBodyToPickup)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	UHumanoidInteractionAnimInstance* Animation = IsValid(Mesh)
		? Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	if (!IsValid(Animation) || !IsValid(Target) || LeftWristLocal.ContainsNaN()
		|| RightWristLocal.ContainsNaN() || !FMath::IsFinite(Alpha)) return false;

	const bool bContactActive = Alpha > KINDA_SMALL_NUMBER;
	// The grounded place pose still needs to ease out of its body correction
	// after the hands let go. Disabling it at zero grip alpha snaps the pelvis.
	Animation->SetAdaptiveCarryBody(bAdaptBodyToPickup
		&& (bContactActive || Animation->IsGroundedFootLockEnabled()));
	if (bContactActive)
	{
		const FTransform BoxWorld(Target->GetActorQuat(), Target->GetActorLocation());
		const FTransform ComponentWorld = Mesh->GetComponentTransform();
		const FQuat BoxToComponent = ComponentWorld.GetRotation().Inverse() * BoxWorld.GetRotation();
		const FQuat Left = BoxToComponent * LeftWristRotationLocal.Quaternion();
		const FQuat Right = BoxToComponent * RightWristRotationLocal.Quaternion();
		Animation->SetInteractionTargets(
			ComponentWorld.InverseTransformPosition(BoxWorld.TransformPosition(LeftWristLocal)),
			ComponentWorld.InverseTransformPosition(BoxWorld.TransformPosition(RightWristLocal)),
			Left.GetUpVector(), Right.GetUpVector(), Left.GetForwardVector(),
			FVector::ForwardVector, FVector::ForwardVector, FVector::UpVector, FVector::UpVector,
			Alpha, bAlignWrist ? Alpha : 0.0f, 1.0f, true, 0.0f, 0.0f, true, true);
		Animation->SetCarryFingerDirections(Left.GetForwardVector(), Right.GetForwardVector());
	}
	else
	{
		Animation->ClearInteractionTargets();
	}
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	return true;
}

FVector UHumanoidNavigationLibrary::GetAuthoredCarryBodyOffset(AActor* Humanoid)
{
	const ACharacter* Character = Cast<ACharacter>(Humanoid);
	const USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	const UHumanoidInteractionAnimInstance* Animation = IsValid(Mesh)
		? Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	return Animation ? Mesh->GetComponentTransform().TransformVector(Animation->GetCarryBodyOffset())
		: FVector::ZeroVector;
}

bool UHumanoidNavigationLibrary::FindCarrySupport(AActor* Humanoid, AActor* Target,
	const FVector SearchOrigin, float& SurfaceZ)
{
	if (!IsValid(Humanoid) || !Humanoid->GetWorld() || SearchOrigin.ContainsNaN()) return false;
	FCollisionQueryParams Query(SCENE_QUERY_STAT(CarrySupport), false, Humanoid);
	if (IsValid(Target)) Query.AddIgnoredActor(Target);
	FHitResult Hit;
	if (!Humanoid->GetWorld()->LineTraceSingleByChannel(Hit, SearchOrigin,
		SearchOrigin - FVector(0, 0, 250.0), ECC_Visibility, Query)
		|| Hit.ImpactNormal.Z < 0.7f) return false;
	SurfaceZ = Hit.ImpactPoint.Z;
	return true;
}

bool UHumanoidNavigationLibrary::GroundCarryLift(AActor* Humanoid, const float SurfaceZ,
	const float MaxAdjustmentCm)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = Character ? Character->GetMesh() : nullptr;
	const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	if (!Asset || !FMath::IsFinite(SurfaceZ) || !FMath::IsFinite(MaxAdjustmentCm)
		|| MaxAdjustmentCm <= 0.0f) return false;
	TOptional<double> Lowest;
	for (const bool bLeft : {true, false})
	{
		const HumanoidRig::FLeg Leg = HumanoidRig::ResolveLeg(*Asset, bLeft);
		if (!Leg.IsValid()) continue;
		const auto Sole = HumanoidRig::ResolveSolePoint(*Asset, bLeft, Leg);
		if (!Sole) continue;
		const double Z = Mesh->GetSocketTransform(Leg.Ankle).TransformPosition(*Sole).Z;
		if (!Lowest || Z < *Lowest) Lowest = Z;
	}
	if (!Lowest) return false;
	const double Adjust = FMath::Clamp(SurfaceZ - *Lowest,
		-double(MaxAdjustmentCm), double(MaxAdjustmentCm));
	if (!FMath::IsNearlyZero(Adjust, 0.05))
	{
		Mesh->AddWorldOffset(FVector(0., 0., Adjust), false, nullptr, ETeleportType::TeleportPhysics);
	}
	return true;
}

bool UHumanoidNavigationLibrary::SetBoxHandGrip(
	AActor* Humanoid, AActor* Target, const FVector BoxCenterLocal,
	const FVector BoxHalfExtentCm, const float Alpha,
	const FVector LeftPreferredSurfaceNormalLocal,
	const FVector RightPreferredSurfaceNormalLocal,
	const bool bAlignWrist)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	if (!IsValid(Mesh) || !IsValid(Target)
		|| BoxHalfExtentCm.GetMin() <= KINDA_SMALL_NUMBER)
	{
		return false;
	}
	const FTransform TargetWorld = Target->GetActorTransform();
	const FTransform ComponentWorld = Mesh->GetComponentTransform();
	const auto SelectHandFace = [&BoxCenterLocal, &BoxHalfExtentCm](
		const FVector& PointLocal)
	{
		const FVector Relative = PointLocal - BoxCenterLocal;
		const FVector Normalized(
			Relative.X / BoxHalfExtentCm.X,
			Relative.Y / BoxHalfExtentCm.Y,
			Relative.Z / BoxHalfExtentCm.Z);
		int32 Axis = 0;
		if (FMath::Abs(Normalized.Y) > FMath::Abs(Normalized.X)) Axis = 1;
		if (FMath::Abs(Normalized.Z) > FMath::Abs(Normalized[Axis])) Axis = 2;
		FVector Normal = FVector::ZeroVector;
		Normal[Axis] = Relative[Axis] < 0.0f ? -1.0f : 1.0f;
		return Normal;
	};
	const auto ProjectToHandFace = [&BoxCenterLocal, &BoxHalfExtentCm, bAlignWrist](
		const FVector& PointLocal, const FVector& Normal)
	{
		const FVector Relative = PointLocal - BoxCenterLocal;
		FVector Outward = Normal.GetSafeNormal();
		FVector Surface(
			FMath::Clamp(Relative.X, -BoxHalfExtentCm.X, BoxHalfExtentCm.X),
			FMath::Clamp(Relative.Y, -BoxHalfExtentCm.Y, BoxHalfExtentCm.Y),
			FMath::Clamp(Relative.Z, -BoxHalfExtentCm.Z, BoxHalfExtentCm.Z));
		if (!bAlignWrist)
		{
			// The authored wrist/palm pose is immutable in HoiNav. A wrist can sit
			// beside one face while its digits reach an adjacent face or corner.
			// Project each digit from its own authored endpoint; forcing all five
			// onto the wrist face can create an unreachable 10+ cm target and fold
			// the entire hand through the box.
			const FVector Outside = Relative - Surface;
			if (!Outside.IsNearlyZero())
			{
				Outward = Outside.GetSafeNormal();
			}
			else
			{
				const FVector Remaining = BoxHalfExtentCm - Relative.GetAbs();
				int32 Axis = 0;
				if (Remaining.Y < Remaining.X) Axis = 1;
				if (Remaining.Z < Remaining[Axis]) Axis = 2;
				Outward = FVector::ZeroVector;
				Outward[Axis] = Relative[Axis] < 0.0f ? -1.0f : 1.0f;
				Surface[Axis] = Outward[Axis] * BoxHalfExtentCm[Axis];
			}
			return BoxCenterLocal + Surface + Outward * 0.35f;
		}
		if (Outward.IsNearlyZero())
		{
			const FVector Remaining = BoxHalfExtentCm - Relative.GetAbs();
			int32 Axis = 0;
			if (Remaining.Y < Remaining.X) Axis = 1;
			if (Remaining.Z < Remaining[Axis]) Axis = 2;
			Outward[Axis] = Relative[Axis] < 0.0f ? -1.0f : 1.0f;
		}
		// The acquired hand normal is authoritative. The former code replaced it
		// independently for every already-outside fingertip, so one hand could be
		// split across several box faces and collapse toward an edge. Keep all five
		// targets on the same face/edge and preserve their tangential coordinates.
		const FVector AbsNormal = Outward.GetAbs();
		for (int32 Axis = 0; Axis < 3; ++Axis)
		{
			if (AbsNormal[Axis] > 0.15f)
			{
				Surface[Axis] = FMath::Sign(Outward[Axis])
					* BoxHalfExtentCm[Axis];
			}
		}
		// The tracked endpoint is a bone centre. Keep it just outside collision so
		// the visible pad, rather than the skeleton, meets the object.
		return BoxCenterLocal + Surface + Outward * 0.35f;
	};

	const USkeletalMesh* Asset = Mesh->GetSkeletalMeshAsset();
	if (!Asset) return false;
	static const TCHAR* Fingers[5] = {
		TEXT("thumb"), TEXT("index"), TEXT("middle"),
		TEXT("ring"), TEXT("pinky")};
	TArray<FVector> TargetsLocal[2];
	TArray<FVector> JointTargetsLocal[2];
	FVector SurfaceNormalLocal[2] = {FVector::ZeroVector, FVector::ZeroVector};
	bool bAnyDigit = false;
	for (int32 Hand = 0; Hand < 2; ++Hand)
	{
		TArray<FVector> EndpointLocal;
		TArray<FVector> Joint3Local;
		EndpointLocal.Init(FVector::ZeroVector, 5);
		Joint3Local.Init(FVector::ZeroVector, 5);
		TargetsLocal[Hand].Reserve(5);
		JointTargetsLocal[Hand].Reserve(5);
		FVector HandCentroidLocal = FVector::ZeroVector;
		int32 DigitCount = 0;
		for (int32 Finger = 0; Finger < 5; ++Finger)
		{
			FName Chain[3];
			for (int32 Joint = 0; Joint < 3; ++Joint)
			{
				const FString Role = FString(Fingers[Finger]) + FString::FromInt(Joint + 1);
				Chain[Joint] = HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(Hand == 0, *Role));
			}
			if (Chain[0].IsNone() || Chain[1].IsNone() || Chain[2].IsNone()) continue;
			const FName Bone2 = Chain[1];
			const FName Bone3 = Chain[2];
			const FVector Joint2World = Mesh->GetSocketLocation(Bone2);
			const FVector Joint3World = Mesh->GetSocketLocation(Bone3);
			const FVector Distal = (Joint3World - Joint2World).GetSafeNormal();
			const float TerminalLength = FVector::Distance(
				Joint2World, Joint3World) * 0.65f;
			const FVector EndpointWorld = Joint3World + Distal * TerminalLength;
			const FVector Endpoint = TargetWorld.InverseTransformPosition(EndpointWorld);
			const FVector Joint3 = TargetWorld.InverseTransformPosition(Joint3World);
			EndpointLocal[Finger] = Endpoint;
			Joint3Local[Finger] = Joint3;
			HandCentroidLocal += Endpoint;
			++DigitCount;
		}
		bAnyDigit |= DigitCount > 0;
		const FVector Preferred = Hand == 0
			? LeftPreferredSurfaceNormalLocal : RightPreferredSurfaceNormalLocal;
		if (!Preferred.IsNearlyZero())
		{
			SurfaceNormalLocal[Hand] = Preferred.GetSafeNormal();
		}
		else
		{
			if (DigitCount > 0) HandCentroidLocal /= DigitCount;
			else
			{
				const FName Wrist = HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(Hand == 0, TEXT("wrist")));
				if (!Wrist.IsNone())
					HandCentroidLocal = TargetWorld.InverseTransformPosition(Mesh->GetSocketLocation(Wrist));
			}
			SurfaceNormalLocal[Hand] = SelectHandFace(HandCentroidLocal);
		}
		for (int32 Finger = 0; Finger < 5; ++Finger)
		{
			TargetsLocal[Hand].Add(ProjectToHandFace(
				EndpointLocal[Finger], SurfaceNormalLocal[Hand]));
			JointTargetsLocal[Hand].Add(ProjectToHandFace(
				Joint3Local[Finger], SurfaceNormalLocal[Hand]));
		}
	}
	if (!bAnyDigit) return false;

	bool bConfigured = false;
	if (UNavigationInPlaceAnimInstance* InPlace =
		Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()))
	{
		bConfigured = InPlace->ConfigureFingerGripTargets(
			Target, TargetsLocal[0], TargetsLocal[1],
			SurfaceNormalLocal[0], SurfaceNormalLocal[1],
			BoxCenterLocal, BoxHalfExtentCm, Alpha, bAlignWrist);
	}
	else if (UHumanoidInteractionAnimInstance* Interaction =
		Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance()))
	{
		const auto ToComponent = [&TargetWorld, &ComponentWorld](
			const FVector& Local)
		{
			return ComponentWorld.InverseTransformPosition(
				TargetWorld.TransformPosition(Local));
		};
		Interaction->SetHandGripTargets(false,
			ToComponent(JointTargetsLocal[0][0]), ToComponent(JointTargetsLocal[0][1]),
			ToComponent(JointTargetsLocal[0][2]), ToComponent(JointTargetsLocal[0][3]),
			ToComponent(JointTargetsLocal[0][4]), Alpha,
			ComponentWorld.InverseTransformVectorNoScale(
				TargetWorld.TransformVectorNoScale(SurfaceNormalLocal[0])).GetSafeNormal(),
			bAlignWrist);
		Interaction->SetHandGripTargets(true,
			ToComponent(JointTargetsLocal[1][0]), ToComponent(JointTargetsLocal[1][1]),
			ToComponent(JointTargetsLocal[1][2]), ToComponent(JointTargetsLocal[1][3]),
			ToComponent(JointTargetsLocal[1][4]), Alpha,
			ComponentWorld.InverseTransformVectorNoScale(
				TargetWorld.TransformVectorNoScale(SurfaceNormalLocal[1])).GetSafeNormal(),
			bAlignWrist);
		bConfigured = true;
	}
	if (bConfigured)
	{
		Mesh->TickAnimation(0.0f, false);
		Mesh->RefreshBoneTransforms();
	}
	return bConfigured;
}

bool UHumanoidNavigationLibrary::ClearBoxHandGrip(AActor* Humanoid)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	if (!IsValid(Mesh))
	{
		return false;
	}
	if (UNavigationInPlaceAnimInstance* InPlace =
		Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()))
	{
		InPlace->ClearFingerGripTargets();
	}
	else if (UHumanoidInteractionAnimInstance* Interaction =
		Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance()))
	{
		Interaction->ClearIndexFingerTargets();
	}
	else
	{
		return false;
	}
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	return true;
}

bool UHumanoidNavigationLibrary::SetNavigationHandContactIKAlpha(
	AActor* Humanoid, const float Alpha)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	UNavigationInPlaceAnimInstance* InPlace = IsValid(Mesh)
		? Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	if (!IsValid(InPlace))
	{
		return false;
	}
	InPlace->SetHandContactIKAlpha(Alpha);
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	return true;
}

bool UHumanoidNavigationLibrary::ClearNavigationHandContactIK(AActor* Humanoid)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = IsValid(Character) ? Character->GetMesh() : nullptr;
	UNavigationInPlaceAnimInstance* InPlace = IsValid(Mesh)
		? Cast<UNavigationInPlaceAnimInstance>(Mesh->GetAnimInstance()) : nullptr;
	if (!IsValid(InPlace))
	{
		return false;
	}
	InPlace->ClearHandContactIK();
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	return true;
}

FHumanoidNavigationStatus UHumanoidNavigationLibrary::GetNavigationStatus(AActor* Humanoid)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	if (!IsValid(Character))
	{
		return FailureStatus(Humanoid, TEXT("Humanoid must be a valid ACharacter"));
	}
	UHumanoidNavigationStateComponent* State =
		Character->FindComponentByClass<UHumanoidNavigationStateComponent>();
	if (!IsValid(State))
	{
		FHumanoidNavigationStatus Result;
		Result.CurrentLocation = Character->GetActorLocation();
		return Result;
	}

	State->Status.CurrentLocation = Character->GetActorLocation();
	State->Status.RemainingDistance = FVector::Dist2D(
		State->Status.CurrentLocation, State->Status.Destination);
	State->Status.RecoveryCount = State->RecoveryCount;
	if (State->Status.State == EHumanoidNavigationState::Moving ||
		State->Status.State == EHumanoidNavigationState::Paused)
	{
		AAIController* Controller = Cast<AAIController>(Character->GetController());
		const UPathFollowingComponent* PathFollowing = IsValid(Controller)
			? Controller->GetPathFollowingComponent() : nullptr;
		if (!IsValid(PathFollowing))
		{
			State->Status.State = EHumanoidNavigationState::Failed;
			State->Status.Error = TEXT("Navigation controller was lost");
		}
		else
		{
			switch (PathFollowing->GetStatus())
			{
			case EPathFollowingStatus::Moving:
			case EPathFollowingStatus::Waiting:
				State->Status.State = EHumanoidNavigationState::Moving;
				break;
			case EPathFollowingStatus::Paused:
				State->Status.State = EHumanoidNavigationState::Paused;
				break;
			case EPathFollowingStatus::Idle:
			default:
				// RequestMove deliberately excludes the agent radius so ordinary path
				// following aims at the requested point precisely.  At a terminal navmesh
				// edge, however, the capsule center may not be able to reach that point
				// even though the point is already inside the character footprint.  Treat
				// that physically occupied goal as reached before attempting a replan.
				float TerminalReachRadius = State->AcceptanceRadius + 2.0f;
				if (const UCapsuleComponent* Capsule = Character->GetCapsuleComponent())
				{
					TerminalReachRadius = FMath::Max(
						TerminalReachRadius, Capsule->GetScaledCapsuleRadius());
				}
				if (State->Status.RemainingDistance <= TerminalReachRadius)
				{
					State->Status.State = EHumanoidNavigationState::Reached;
					State->Status.RemainingDistance = 0.0f;
				}
				else if (State->RecoveryCount < State->MaxRecoveryAttempts)
				{
					// A path request can become idle at a tight polygon corner even though
					// the destination remains reachable. Replan from the capsule foot and
					// retry a bounded number of times; a persistent obstruction still
					// terminates as a real failure instead of looping forever.
					++State->RecoveryCount;
					State->Status.RecoveryCount = State->RecoveryCount;
					UNavigationSystemV1* NavigationSystem =
						FNavigationSystem::GetCurrent<UNavigationSystemV1>(Character->GetWorld());
					FVector StartQuery = Character->GetActorLocation();
					if (const UCapsuleComponent* Capsule = Character->GetCapsuleComponent())
					{
						StartQuery.Z -= Capsule->GetScaledCapsuleHalfHeight();
					}
					FNavLocation ProjectedStart;
					const bool bStartOnNav = IsValid(NavigationSystem)
						&& NavigationSystem->ProjectPointToNavigation(
							StartQuery, ProjectedStart, FVector(100.0f, 100.0f, 250.0f));
					UNavigationPath* RecoveryRoute = bStartOnNav
						? UNavigationSystemV1::FindPathToLocationSynchronously(
							Character->GetWorld(), ProjectedStart.Location,
							State->Status.Destination, Character)
						: nullptr;
					FNavPathSharedPtr RecoveryPath = RecoveryRoute
						? RecoveryRoute->GetPath() : FNavPathSharedPtr();
					if (RecoveryRoute && RecoveryRoute->IsValid()
						&& !RecoveryRoute->IsPartial() && RecoveryPath.IsValid()
						&& RecoveryRoute->PathPoints.Num() >= 2)
					{
						RecoveryPath->EnableRecalculationOnInvalidation(false);
						FAIMoveRequest MoveRequest(State->Status.Destination);
						MoveRequest.SetAcceptanceRadius(State->AcceptanceRadius);
						MoveRequest.SetReachTestIncludesAgentRadius(false);
						MoveRequest.SetReachTestIncludesGoalRadius(false);
						MoveRequest.SetProjectGoalLocation(false);
						MoveRequest.SetAllowPartialPath(false);
						if (Controller->RequestMove(MoveRequest, RecoveryPath).IsValid())
						{
							State->Status.State = EHumanoidNavigationState::Moving;
							State->Status.Error.Reset();
							break;
						}
					}
					State->Status.State = EHumanoidNavigationState::Failed;
					State->Status.Error = FString::Printf(
						TEXT("Navigation recovery %d/%d could not find an executable path; %.1f cm remain"),
						State->RecoveryCount, State->MaxRecoveryAttempts,
						State->Status.RemainingDistance);
				}
				else
				{
					State->Status.State = EHumanoidNavigationState::Failed;
					State->Status.Error = FString::Printf(
						TEXT("Path following stopped after %d recovery attempts; %.1f cm remain"),
						State->RecoveryCount, State->Status.RemainingDistance);
				}
				break;
			}
		}
	}
	if (State->Status.State == EHumanoidNavigationState::Reached)
	{
		HoldNavigationAnimation(Character, State);
	}
	else if (State->Status.State == EHumanoidNavigationState::Failed)
	{
		RestoreNavigationAnimation(Character, State);
	}
	return State->Status;
}

FHumanoidNavigationStatus UHumanoidNavigationLibrary::CancelNavigation(AActor* Humanoid)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	if (!IsValid(Character))
	{
		return FailureStatus(Humanoid, TEXT("Humanoid must be a valid ACharacter"));
	}
	if (AAIController* Controller = Cast<AAIController>(Character->GetController()))
	{
		Controller->StopMovement();
	}
	UHumanoidNavigationStateComponent* State = GetOrCreateState(Character);
	if (!IsValid(State))
	{
		return FailureStatus(Humanoid, TEXT("Could not create navigation state"));
	}
	State->ClearPushRelease();
	HoldNavigationAnimation(Character, State);
	State->Status.State = EHumanoidNavigationState::Cancelled;
	State->Status.Error.Reset();
	State->Status.CurrentLocation = Character->GetActorLocation();
	State->Status.RemainingDistance = FVector::Dist2D(
		State->Status.CurrentLocation, State->Status.Destination);
	return State->Status;
}

FHumanoidCarryKinematics UHumanoidNavigationLibrary::MeasureCarryKinematics(
	AActor* Humanoid, FVector GripDirection, const bool bWorldGripDirection)
{
	FHumanoidCarryKinematics Result;
	const ACharacter* Character = Cast<ACharacter>(Humanoid);
	const USkeletalMeshComponent* Mesh = Character ? Character->GetMesh() : nullptr;
	const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	if (!Asset || GripDirection.ContainsNaN()) return Result;

	const FName Pelvis = HumanoidRig::ResolveBone(*Asset, TEXT("pelvis"));
	const FName Hips[] = {HumanoidRig::ResolveLeg(*Asset, true).Hip,
		HumanoidRig::ResolveLeg(*Asset, false).Hip};
	if (Pelvis.IsNone() || Hips[0].IsNone() || Hips[1].IsNone()) return Result;
	Result.Pelvis = Mesh->GetSocketLocation(Pelvis);
	const FVector Across = Mesh->GetSocketLocation(Hips[1]) - Mesh->GetSocketLocation(Hips[0]);
	Result.Forward = FVector::CrossProduct(Across, FVector::UpVector).GetSafeNormal2D();
	if (Result.Forward.IsNearlyZero()) return Result;
	const FVector Right = FVector::CrossProduct(FVector::UpVector, Result.Forward);
	Result.TorsoClearanceAxis = (bWorldGripDirection ? GripDirection
		: Result.Forward * GripDirection.X + Right * GripDirection.Y).GetSafeNormal2D();
	if (Result.TorsoClearanceAxis.IsNearlyZero()) return Result;

	TArray<FName, TInlineAllocator<5>> Excluded = {Hips[0], Hips[1],
		HumanoidRig::ResolveBone(*Asset, TEXT("head"))};
	for (const bool bLeft : {true, false})
	{
		const auto Bone = [&](const TCHAR* Role)
		{
			return HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, Role));
		};
		const FName Shoulder = Bone(TEXT("shoulder")), Elbow = Bone(TEXT("elbow")), Wrist = Bone(TEXT("wrist"));
		if (Shoulder.IsNone() || Elbow.IsNone() || Wrist.IsNone()) return Result;
		Excluded.Add(Shoulder);
		const FVector S = Mesh->GetSocketLocation(Shoulder);
		const FVector E = Mesh->GetSocketLocation(Elbow);
		const FVector W = Mesh->GetSocketLocation(Wrist);
		Result.Shoulders.Add(S);
		Result.ArmReachCm.Add(FVector::Distance(S, E) + FVector::Distance(E, W));
	}

	auto* State = GetOrCreateState(Humanoid);
	if (!State) return Result;
	if (State->CarryEnvelopeMesh.Get() != Asset)
	{
		State->CarryEnvelopeMesh = Asset;
		State->CarryTorsoSamples = HumanoidRig::BuildSkinSamples(*Asset, Pelvis, Excluded);
	}
	if (State->CarryTorsoSamples.IsEmpty()) return Result;

	double Support = -TNumericLimits<double>::Max();
	TMap<FName, FTransform> WorldTransforms;
	for (const auto& Sample : State->CarryTorsoSamples)
	{
		FVector Point = FVector::ZeroVector;
		for (const auto& Influence : Sample.Weights)
		{
			FTransform* World = WorldTransforms.Find(Influence.Bone);
			if (!World) World = &WorldTransforms.Add(Influence.Bone, Mesh->GetSocketTransform(Influence.Bone));
			Point += World->TransformPosition(Influence.Local) * Influence.Weight;
		}
		Support = FMath::Max(Support, FVector::DotProduct(Point - Result.Pelvis, Result.TorsoClearanceAxis));
	}
	Result.TorsoSupportCm = Support;
	Result.bValid = FMath::IsFinite(Support) && Result.ArmReachCm[0] > 1.f && Result.ArmReachCm[1] > 1.f;
	return Result;
}

FVector UHumanoidNavigationLibrary::MeasureCarryPalmCenter(AActor* Humanoid,
	const FName WristBone, const bool bLeft)
{
	const ACharacter* Character = Cast<ACharacter>(Humanoid);
	const USkeletalMeshComponent* Mesh = Character ? Character->GetMesh() : nullptr;
	const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	if (!Asset) return FVector::ZeroVector;
	const FName Palm = HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, TEXT("palm")));
	if (!Palm.IsNone() && Palm != WristBone) return Mesh->GetSocketLocation(Palm);
	FVector FingerAxis, PalmAxis, Center;
	if (HumanoidRig::ResolveRigidHandAxes(*Asset, WristBone, bLeft, FingerAxis, PalmAxis, &Center))
		return Mesh->GetSocketTransform(WristBone).TransformPosition(Center);
	return Mesh->GetSocketLocation(WristBone);
}

TMap<FName, FVector> UHumanoidNavigationLibrary::SampleCarryGripPose(AActor* Humanoid,
	const FString& AnimationAsset, const float TimeSeconds, const FName PelvisBone,
	const FName LeftWrist, const FName RightWrist, const TArray<FName>& LeftPalmBones,
	const TArray<FName>& RightPalmBones)
{
	const ACharacter* Character = Cast<ACharacter>(Humanoid);
	const USkeletalMeshComponent* Component = Character ? Character->GetMesh() : nullptr;
	const USkeletalMesh* Mesh = Component ? Component->GetSkeletalMeshAsset() : nullptr;
	if (!Mesh || !FMath::IsFinite(TimeSeconds)) return {};
	const UAnimSequence* Clip = LoadObject<UAnimSequence>(nullptr, *AnimationAsset);
	if (!Clip || !Clip->GetSkeleton() || !Clip->GetSkeleton()->IsCompatibleMesh(Mesh, true)) return {};

	const double Time = FMath::Clamp(TimeSeconds, 0.f, Clip->GetPlayLength());
	const FTransform MeshWorld = Component->GetComponentTransform();
	const FVector Forward = HumanoidRig::ResolveClipForward(*Mesh, *Clip, Time, Time, MeshWorld.GetRotation());
	FTransform Pelvis;
	if (Forward.IsNearlyZero() || !HumanoidRig::SampleBoneComponent(*Clip, PelvisBone, Time, Pelvis))
		return {};
	const FQuat WorldToFacing = FRotator(0.f, -Forward.Rotation().Yaw, 0.f).Quaternion();
	const auto InFacing = [&](const FVector Point)
	{
		return WorldToFacing.RotateVector(MeshWorld.TransformVector(Point - Pelvis.GetLocation()));
	};

	TMap<FName, FVector> Result;
	const FName WristBones[] = {LeftWrist, RightWrist};
	for (int32 Side = 0; Side < 2; ++Side)
	{
		const FName WristBone = WristBones[Side];
		FTransform Wrist;
		if (!HumanoidRig::SampleBoneComponent(*Clip, WristBone, Time, Wrist)) return {};
		FVector Palm = FVector::ZeroVector;
		int32 Samples = 0;
		for (const FName Bone : Side == 0 ? LeftPalmBones : RightPalmBones)
		{
			FTransform Landmark;
			if (Bone != WristBone && HumanoidRig::SampleBoneComponent(*Clip, Bone, Time, Landmark))
			{
				Palm += Landmark.GetLocation();
				++Samples;
			}
		}
		if (Samples > 0) Palm /= Samples;
		else
		{
			FVector FingerAxis, PalmAxis, Center;
			Palm = HumanoidRig::ResolveRigidHandAxes(*Mesh, WristBone, Side == 0, FingerAxis, PalmAxis, &Center)
				? Wrist.TransformPosition(Center) : Wrist.GetLocation();
		}
		const FRotator Rotation = (WorldToFacing * MeshWorld.GetRotation() * Wrist.GetRotation()).Rotator();
		Result.Add(Side == 0 ? TEXT("left_wrist") : TEXT("right_wrist"), InFacing(Wrist.GetLocation()));
		Result.Add(Side == 0 ? TEXT("left_palm") : TEXT("right_palm"), InFacing(Palm));
		Result.Add(Side == 0 ? TEXT("left_rotation") : TEXT("right_rotation"),
			FVector(Rotation.Roll, Rotation.Pitch, Rotation.Yaw));
	}
	return Result;
}

FString UHumanoidNavigationLibrary::ReadMeshBoxClearance(AVertexSensorActor* Sensor, AActor* Humanoid,
	FVector BoxCentre, FVector BoxHalfExtent)
{
	if (!IsValid(Sensor) || !IsValid(Humanoid) || Sensor->GetWorld() != Humanoid->GetWorld()
		|| BoxCentre.ContainsNaN() || BoxHalfExtent.ContainsNaN() || BoxHalfExtent.GetMin() <= 0.)
		return TEXT("{\"error\":\"Invalid actor, sensor or obstacle bounds\"}");

	FFrameCaptureData Frame;
	Sensor->CaptureFrame(Frame);
	TSharedPtr<FJsonObject> Metadata;
	const TArray<TSharedPtr<FJsonValue>>* Errors = nullptr;
	if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Sensor->GetVertexCaptureMetadata()), Metadata)
		|| !Metadata.IsValid() || !Metadata->TryGetArrayField(TEXT("errors"), Errors) || !Errors->IsEmpty())
		return TEXT("{\"error\":\"Visible mesh capture is incomplete\"}");

	const FString ActorName = Humanoid->GetName();
	const FVector ActorOrigin = Humanoid->GetActorLocation();
	int64 Vertices = 0;
	int64 Inside = 0;
	double MinimumGap = TNumericLimits<double>::Max();
	double MinimumZ = TNumericLimits<double>::Max();
	double MaximumRadiusSquared = 0.;
	FVector Deepest = FVector::ZeroVector;
	for (const FActorVertexData& Chunk : Frame.ActorVertices)
	{
		if (Chunk.ActorName != ActorName) continue;
		Vertices += Chunk.Vertices.Num();
		for (const FVector& Vertex : Chunk.Vertices)
		{
			// Match the sensor's public float32 world coordinates.
			const FVector Point(float(Vertex.X), float(Vertex.Y), float(Vertex.Z));
			if (Point.ContainsNaN()) return TEXT("{\"error\":\"Non-finite visible vertex\"}");
			const FVector Offset = (Point - BoxCentre).GetAbs() - BoxHalfExtent;
			const double Gap = Offset.ComponentMax(FVector::ZeroVector).Size() + FMath::Min(Offset.GetMax(), 0.);
			Inside += Gap < 0.;
			if (Gap < MinimumGap)
			{
				MinimumGap = Gap;
				Deepest = Point;
			}
			MinimumZ = FMath::Min(MinimumZ, Point.Z);
			MaximumRadiusSquared = FMath::Max(MaximumRadiusSquared, FVector::DistSquared2D(Point, ActorOrigin));
		}
	}
	if (!Vertices) return TEXT("{\"error\":\"No visible vertices for the requested actor\"}");

	const auto Result = MakeShared<FJsonObject>();
	Result->SetNumberField(TEXT("vertices"), Vertices);
	Result->SetNumberField(TEXT("vertices_inside"), Inside);
	Result->SetNumberField(TEXT("minimum_signed_gap_cm"), MinimumGap);
	Result->SetNumberField(TEXT("maximum_horizontal_body_radius_cm"), FMath::Sqrt(MaximumRadiusSquared));
	Result->SetNumberField(TEXT("minimum_body_world_z_cm"), MinimumZ);
	Result->SetArrayField(TEXT("deepest_vertex_cm"), {
		MakeShared<FJsonValueNumber>(Deepest.X), MakeShared<FJsonValueNumber>(Deepest.Y),
		MakeShared<FJsonValueNumber>(Deepest.Z)});
	FString Json;
	FJsonSerializer::Serialize(Result, TJsonWriterFactory<>::Create(&Json));
	return Json;
}
