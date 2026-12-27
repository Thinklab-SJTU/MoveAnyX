// Copyright (c) 2026 MoveAnyX. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Engine/DataAsset.h"
#include "HumanoidRig.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "HumanoidNavigationLibrary.generated.h"

class AActor;
class ACharacter;
class UEgoLocomotionCatalog;
class UClass;
class UAnimSequence;
class UArrowComponent;
class UPoseableMeshComponent;
class USkeletalMeshComponent;
class USkinnedMeshComponent;
class AVertexSensorActor;

USTRUCT(BlueprintType)
struct FCarryBoxClearance
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	bool bValid = false;

	/** Maximum penetration of the visible skinned triangles into the oriented box. */
	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	TMap<FName, float> PenetrationCm;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	TArray<float> HandRetreatCm;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	float LowerBodyAdvanceCm = 0.f;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	TArray<FVector> BodyExitOffsetsCm;
};

UCLASS(BlueprintType)
class MOVEANYX_API UHumanoidNavigationProfile : public UDataAsset
{
	GENERATED_BODY()

public:
	/** Legacy serialized field. Navigation now uses the same controller for all rigs. */
	UPROPERTY()
	bool bUseG1Controller = false;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Humanoid|Navigation")
	TSoftObjectPtr<UAnimSequence> ForwardWalk;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Humanoid|Navigation")
	TSoftObjectPtr<UAnimSequence> BackwardWalk;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Humanoid|Navigation")
	TMap<FName, TSoftObjectPtr<UAnimSequence>> SideStepAnimations;

	/** Rig-space yaw calibration applied uniformly to the profile's locomotion clips. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Humanoid|Navigation")
	float ClipYawOffset = 0.0f;

	/** Optional semantic pelvis binding for rigs with a custom skeleton name. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Humanoid|Navigation")
	FName PelvisBone;

	/** Retargeted in-place sequences keyed by the source catalog action name. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Humanoid|Navigation")
	TMap<FName, TSoftObjectPtr<UAnimSequence>> TurnAnimations;
};

UENUM(BlueprintType)
enum class EHumanoidNavigationState : uint8
{
	Idle,
	Moving,
	Paused,
	Reached,
	Failed,
	Cancelled,
};

USTRUCT(BlueprintType)
struct MOVEANYX_API FHumanoidNavigationStatus
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	EHumanoidNavigationState State = EHumanoidNavigationState::Idle;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	FString Error;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	FVector Destination = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	FVector CurrentLocation = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	float RemainingDistance = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	float Speed = 0.0f;

	/** True while path following is paused for an authored planted turn. */
	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	bool bTurning = false;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	FString LocomotionAction;

	/** Asset played by the most recent planted turn in this navigation request. */
	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	FString TurnAnimationAsset;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	float TurnProgress = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	float TurnTargetAngle = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	int32 TurnCount = 0;

	/** True contact states and residual anchor errors from HoiNav foot locking. */
	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	bool bLeftFootPlanted = false;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	bool bRightFootPlanted = false;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	float LeftFootLockErrorCm = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	float RightFootLockErrorCm = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	float MaxFootLockErrorCm = 0.0f;

	/** Number of bounded replans performed after path following stopped early. */
	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	int32 RecoveryCount = 0;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	TArray<FVector> RoutePoints;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	TArray<FVector> NavMeshSamples;
};

USTRUCT(BlueprintType)
struct FHumanoidCarryKinematics
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	bool bValid = false;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	FVector Pelvis = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	FVector Forward = FVector::ForwardVector;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	FVector TorsoClearanceAxis = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	float TorsoSupportCm = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	TArray<FVector> Shoulders;

	UPROPERTY(BlueprintReadOnly, Category = "Humanoid|Navigation")
	TArray<float> ArmReachCm;
};

/** Per-character navigation request state used by the reflected SPEAR API. */
UCLASS(Transient)
class MOVEANYX_API UHumanoidNavigationStateComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UHumanoidNavigationStateComponent();
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;
	void ClearPushRelease();
	void BeginPhysicalNavigation(UAnimSequence* WalkAnimation, FName WalkAction, float FacingOffsetDegrees);
	bool TryBeginPlantedTurn(float DeltaYaw, float WalkTime);
	// Inherit shared angles and timing when the body binds only its turn sequences.
	static int32 ResolveTurn(ACharacter& Character, UEgoLocomotionCatalog*& Catalog,
		float DeltaYaw, UAnimSequence*& Animation);
	static float TurnSequenceYaw(const ACharacter& Character, const UAnimSequence& Animation,
		const FRotator& MeshRelativeRotation);
	void ClearPhysicalNavigation();
	UPROPERTY(Transient)
	TObjectPtr<UHumanoidNavigationProfile> NavigationProfile;
	bool bPushReleasing = false;
	uint32 PushReleaseRequestID = 0;
	uint8 SavedReleaseVisibilityTick = 0;
	FHumanoidNavigationStatus Status;
	float AcceptanceRadius = 15.0f;
	int32 RecoveryCount = 0;
	int32 MaxRecoveryAttempts = 4;
	TArray<FVector> RoutePoints;
	TArray<FVector> NavMeshSamples;
	UPROPERTY(Transient)
	TObjectPtr<UClass> OriginalAnimClass;
	uint8 OriginalAnimationMode = 0;
	bool bOwnsNavigationAnimation = false;
	bool bHasSavedAnimationTickSettings = false;
	bool bOriginalUpdateRateOptimizations = false;
	uint8 OriginalVisibilityTickOption = 0;
	FVector CanonicalMeshRelativeLocation = FVector::ZeroVector;
	FRotator CanonicalMeshRelativeRotation = FRotator::ZeroRotator;
	bool bHasCanonicalMeshTransform = false;
	bool bPhysicalNavigation = false;
	FString NavigationWalkAction;
	float WalkFacingOffsetDegrees = 0.0f;
	bool bHasSavedRotationSettings = false;
	bool bSavedOrientRotationToMovement = true;
	bool bSavedUseControllerDesiredRotation = false;
	bool bSavedUseControllerRotationYaw = false;
	UPROPERTY(Transient)
	TObjectPtr<UAnimSequence> NavigationWalkAnimation;
	float WalkClipYawOffset = 0.0f;
	float TurnClipYawOffset = 0.0f;
	UPROPERTY(Transient)
	TObjectPtr<UArrowComponent> ActorForwardDebugArrow;
	UPROPERTY(Transient)
	TObjectPtr<UArrowComponent> MeshForwardDebugArrow;
	UPROPERTY(Transient)
	TObjectPtr<UArrowComponent> PelvisForwardDebugArrow;
	UPROPERTY(Transient)
	TObjectPtr<UAnimSequence> NavigationTurnAnimation;
	TArray<float> NavigationTurnProgress;
	bool bNavigationTurning = false;
	bool bWaitingForWalkSupport = false;
	uint32 NavigationTurnRequestID = 0;
	float NavigationTurnStartYaw = 0.0f;
	float NavigationTurnTargetYaw = 0.0f;
	float NavigationTurnElapsedSeconds = 0.0f;
	float NavigationTurnDurationSeconds = 0.0f;
	float SavedWalkAnimationTimeSeconds = 0.0f;
	float NavigationTurnCooldownSeconds = 0.0f;
	TOptional<float> SavedTurnExitAcceleration;
	float TurnExitElapsedSeconds = 0.0f;
	void RestoreTurnExitAcceleration();
	int32 NavigationTurnCount = 0;
	float AnimationTransitionSeconds = 0.35f;
	float GentleTurnRateDegreesPerSecond = 90.0f;
	float TurnInPlaceEnterAngleDegrees = 50.0f;
	TWeakObjectPtr<const USkeletalMesh> CarryEnvelopeMesh;
	TArray<HumanoidRig::FSoleSample> CarryTorsoSamples;
};

/** Actor-reference navigation API intended for SPEAR and Blueprint callers. */
UCLASS()
class MOVEANYX_API UHumanoidNavigationLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Select a rig profile before starting navigation. A null profile restores legacy defaults. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool SetNavigationProfile(AActor* Humanoid, UHumanoidNavigationProfile* Profile);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static FHumanoidNavigationStatus NavigateTo(
		AActor* Humanoid,
		FVector Destination,
		float Speed = 200.0f,
		float AcceptanceRadius = 15.0f,
		float TransitionSeconds = 0.5f,
		float TurnRateDegreesPerSecond = 180.0f,
		bool bMoveBackward = false,
		USkinnedMeshComponent* EntryPoseSource = nullptr,
		FName WalkAction = NAME_None,
		const FString& WalkAnimationAsset = TEXT(""));

	/** Add an authored upper-body loop to the locomotion pose used by NavigateTo. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool SetNavigationUpperBodyOverlay(
		AActor* Humanoid,
		const FString& AnimationAsset,
		float StartTimeSeconds = 0.0f,
		float EndTimeSeconds = 0.0f,
		float PlayRate = 1.0f,
		float BlendInSeconds = 0.35f,
		float LoopBlendSeconds = 0.35f,
		FName UpperBodyRoot = TEXT("spine1"));

	/** Fade out the authored upper body without interrupting path following. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool ClearNavigationUpperBodyOverlay(
		AActor* Humanoid,
		float BlendOutSeconds = 0.35f);

	/** Return the exact source time evaluated by the active upper-body overlay. */
	UFUNCTION(BlueprintPure, Category = "Humanoid|Navigation")
	static float GetNavigationUpperBodyOverlayTime(AActor* Humanoid);

	/** Evaluate the torso clearance plane and reach at the same pose as the carry IK. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static FHumanoidCarryKinematics MeasureCarryKinematics(AActor* Humanoid, FVector GripDirection,
		bool bWorldGripDirection = false);

	/** Sample a palm socket or infer the hand center from wrist-weighted skin. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static FVector MeasureCarryPalmCenter(AActor* Humanoid, FName WristBone, bool bLeft);

	/** Read the authored carry hands in the pelvis-local, anatomical facing frame. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static TMap<FName, FVector> SampleCarryGripPose(AActor* Humanoid, const FString& AnimationAsset,
		float TimeSeconds, FName PelvisBone, FName LeftWrist, FName RightWrist,
		const TArray<FName>& LeftPalmBones, const TArray<FName>& RightPalmBones);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static FCarryBoxClearance MeasureCarryBoxClearance(AActor* Humanoid,
		FVector BoxCenter, FRotator BoxRotation, FVector BoxHalfExtent,
		FVector LeftHandFace, FVector RightHandFace, FVector PlacementDirection,
		float AllowedHandPenetrationCm, bool bFindBodyExits);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static FCarryBoxClearance MeasureCarryContactPreview(UPoseableMeshComponent* Preview,
		FVector BoxCenter, FRotator BoxRotation, FVector BoxHalfExtent);

	/** Read the skeleton and bind-space skin samples used by the offline carry contact fit. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static FString ExportCarryContactRig(AActor* Humanoid, FName LeftWrist, FName RightWrist);

	/** Snapshot the evaluated mesh pose, with its world transform as the last entry. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static TArray<FTransform> ReadCarryContactPose(AActor* Humanoid);

	/** Render a refined pose independently of the locomotion and prop controllers. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static UPoseableMeshComponent* CreateCarryContactPreview(AActor* Humanoid);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool SetCarryContactPreviewPose(UPoseableMeshComponent* Preview, const TArray<FTransform>& Pose);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static TMap<FName, FVector> FitCarryHandToBox(AActor* Humanoid, FName WristBone, bool bLeft,
		FVector PalmInWrist, FVector PalmOnBox, FVector OutwardNormal, FVector BoxHalfExtent,
		FRotator WristRotationLocal, bool bKeepPalmAnchor, float MaxWristCorrectionDegrees = 180.0f,
		FString GraspAnimation = TEXT(""), float GraspTimeSeconds = 0.0f);

	/** Pin navigation wrists to fixed contacts on a carried target actor. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool SetNavigationHandContactIK(
		AActor* Humanoid,
		AActor* Target,
		FVector LeftContactWorld,
		FVector RightContactWorld,
		float Alpha = 1.0f);

	/** Hold both wrist transforms in the object's local basis, with offsets in cm. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool SetNavigationRigidHandGrip(AActor* Humanoid, AActor* Target,
		FVector LeftWristLocal, FVector RightWristLocal,
		FRotator LeftWristRotationLocal, FRotator RightWristRotationLocal,
		FVector BoxHalfExtentCm = FVector::ZeroVector);

	/** Pin the same box-local grip while an authored pickup or placement owns the pose. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool SetAuthoredBoxHandGrip(AActor* Humanoid, AActor* Target,
		FVector LeftWristLocal, FVector RightWristLocal, float Alpha,
		FRotator LeftWristRotationLocal, FRotator RightWristRotationLocal, bool bAlignWrist,
		bool bAdaptBodyToPickup = false);

	/** World-space displacement applied by the authored interaction body solve. */
	UFUNCTION(BlueprintPure, Category = "Humanoid|Navigation")
	static FVector GetAuthoredCarryBodyOffset(AActor* Humanoid);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool FindCarrySupport(AActor* Humanoid, AActor* Target, FVector SearchOrigin, float& SurfaceZ);

	/** Ground the animated lift using its lowest current sole without changing the authored stance. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool GroundCarryLift(AActor* Humanoid, float SurfaceZ, float MaxAdjustmentCm);

	/** Preserve rigid contacts while keeping tracked hand joints outside surfaces. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool SetNavigationHandSurfaceContactIK(
		AActor* Humanoid,
		AActor* Target,
		FVector LeftContactWorld,
		FVector RightContactWorld,
		FVector LeftSurfacePointWorld,
		FVector LeftSurfaceNormalWorld,
		FVector RightSurfacePointWorld,
		FVector RightSurfaceNormalWorld,
		float SurfaceClearanceCm = 4.5f,
		float Alpha = 1.0f);

	/** Project all ten fingertips onto an oriented box and drive a surface grip.
	 * BoxCenterLocal and BoxHalfExtentCm are expressed in Target actor space. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool SetBoxHandGrip(
		AActor* Humanoid,
		AActor* Target,
		FVector BoxCenterLocal,
		FVector BoxHalfExtentCm,
		float Alpha = 1.0f,
		FVector LeftPreferredSurfaceNormalLocal = FVector::ZeroVector,
		FVector RightPreferredSurfaceNormalLocal = FVector::ZeroVector,
		bool bAlignWrist = true);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool ClearBoxHandGrip(AActor* Humanoid);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool SetNavigationHandContactIKAlpha(AActor* Humanoid, float Alpha);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static bool ClearNavigationHandContactIK(AActor* Humanoid);

	UFUNCTION(BlueprintPure, Category = "Humanoid|Navigation")
	static FHumanoidNavigationStatus GetNavigationStatus(AActor* Humanoid);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static FString ReadMeshBoxClearance(AVertexSensorActor* Sensor, AActor* Humanoid,
		FVector BoxCentre, FVector BoxHalfExtent);

	UFUNCTION(BlueprintCallable, Category = "Humanoid|Navigation")
	static FHumanoidNavigationStatus CancelNavigation(AActor* Humanoid);

private:
	static UHumanoidNavigationStateComponent* GetOrCreateState(AActor* Humanoid);
};
