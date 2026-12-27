#pragma once

#include "CoreMinimal.h"
#include "HumanoidInteractionComponent.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "FetchInteractionComponent.generated.h"

class UFetchInteractionAnimInstance;
class UAnimSequence;
class UAnimationAsset;
class USkeletalMeshComponent;
class UPrimitiveComponent;

/** Resolved searched clips. No fallback interaction animations are supplied. */
USTRUCT(BlueprintType)
struct SIMCAPTURE_API FFetchInteractionSpec
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadWrite) FString PickupAnimationAsset;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) FString PlaceAnimationAsset;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) FString WalkAnimationAsset;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) bool bLeftHand = false;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) float FacingYaw = 0.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) float PickupContactTime = 0.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) float PlaceReleaseTime = 0.0f;
	/** Target-local adjustment to the source-derived grasp center; wrist offset when surface grip is disabled. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite) FVector GripOffset = FVector::ZeroVector;
	/** Add surface standoff from the searched palm frame and target bounds. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite) bool bSurfaceGrip = true;
	/** Use a standing source pose plus constrained selected-arm IK when no source clip exists at this height. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite) bool bProceduralHighReach = false;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) float TransitionSeconds = 0.25f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) float HoldSeconds = 1.0f;
	/** Height-only adaptation from the searched source contact. Lateral contact remains limited by MaxContactErrorCm. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite) float MaxVerticalAdaptationCm = 12.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) float MaxContactErrorCm = 12.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) float SpeedCmPerSecond = 60.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) float TurnRateDegreesPerSecond = 180.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) bool bUseDestination = false;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) FVector Destination = FVector::ZeroVector;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) bool bPlaceAfterHold = true;
	UPROPERTY(EditAnywhere, BlueprintReadWrite) bool bDrawDebug = false;
};

/** One-hand searched animation execution; independent of two-hand Carry. */
UCLASS(ClassGroup=(WalkAnywhere))
class SIMCAPTURE_API UFetchInteractionComponent : public UActorComponent
{
	GENERATED_BODY()
public:
	UFetchInteractionComponent();
	bool Start(AActor* Object, const FFetchInteractionSpec& InSpec);
	void Stop();
	FHumanoidInteractionStatus GetStatus() const { return Status; }
	virtual void TickComponent(float DeltaTime, ELevelTick TickType,
		FActorComponentTickFunction* ThisTickFunction) override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;
	static FPushApproachResult ComputeApproach(AActor* Human, AActor* Object,
		const FFetchInteractionSpec& InSpec);
private:
	void Fail(const FString& Error);
	void Play(UAnimSequence* Sequence, bool bLoop = false);
	void RefreshPose();
	bool SampleGrounded(UAnimSequence* Sequence, float Time, FTransform& Out, FName Bone = NAME_None) const;
	bool PredictReleaseLocation(const FTransform& Relative, const FTransform& WristWorld, FVector& Out) const;
	void Release();
	void BeginPlace();
	bool BeginTravel();
	void Restore();
	/** Move from a conservative NavMesh arrival to the nearest collision-safe reach stance. */
	void ResolveHighReachStance();
	FName WristBone, LeftSupportBone, RightSupportBone;
	TArray<FName> OpposingDigitBones;
	FName ThumbBone;
	FVector OpposingFingerCenter() const;
	FVector GraspCenter() const;
	UPROPERTY() TObjectPtr<AActor> Target;
	UPROPERTY() TObjectPtr<USkeletalMeshComponent> Mesh;
	UPROPERTY() TObjectPtr<UPrimitiveComponent> Body;
	UPROPERTY() TObjectPtr<UFetchInteractionAnimInstance> Anim;
	UPROPERTY() TObjectPtr<UAnimSequence> Pickup;
	UPROPERTY() TObjectPtr<UAnimSequence> Place;
	UPROPERTY() TObjectPtr<UAnimSequence> Walk;
	UPROPERTY() TObjectPtr<UClass> SavedAnimClass;
	UPROPERTY() TObjectPtr<UAnimationAsset> SavedAnimation;
	UPROPERTY() FFetchInteractionSpec Spec;
	UPROPERTY() FHumanoidInteractionStatus Status;
	FTransform SavedMeshTransform;
	FTransform SavedObjectTransform;
	FVector PlaceCorrection = FVector::ZeroVector;
	FVector PlaceStartLocation = FVector::ZeroVector;
	FVector TravelGoal = FVector::ZeroVector;
	FVector PickupCorrection = FVector::ZeroVector;
	FVector PickupGoal = FVector::ZeroVector;
	/** 1 keeps the authored low-body pickup; 0 preserves the arrival standing body. */
	float PickupBodyAuthoredAlpha = 1.0f;
	FVector GripCenterToActorLocal = FVector::ZeroVector;
	bool bOppositionGrip = false;
	/** Radius from each final fingertip center to the narrow object's surface. */
	float OppositionContactRadiusCm = 0.0f;
	/** Frozen in target-local space when a narrow-object grasp starts to close. */
	FVector GripOppositionAxisTargetLocal = FVector::ZeroVector;
	FVector GripSpreadAxisTargetLocal = FVector::ZeroVector;
	bool bGripFrameInitialized = false;
	float Elapsed = 0.0f;
	float PhaseElapsed = 0.0f;
	float WalkReferenceSpeed = 0.0f;
	float SavedAnimationTime = 0.0f;
	float GroundJointOffsetCm = 0.0f;
	bool bSavedPlaying = false;
	bool bSavedLooping = false;
	uint8 SavedMode = 0;
	uint8 SavedPoseTick = 0;
	ECollisionEnabled::Type SavedCollision = ECollisionEnabled::NoCollision;
	bool bSavedPhysics = false;
	bool bAttached = false;
	bool bOwnsPose = false;
};

UCLASS()
class SIMCAPTURE_API UFetchInteractionLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()
public:
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Fetch")
	static bool IsFetchAnimationCompatible(AActor* Humanoid, const FString& AnimationAsset);
	UFUNCTION(BlueprintCallable, Category="WalkAnywhere|Fetch")
	static FPushApproachResult ComputeFetchApproach(AActor* Humanoid, AActor* Target, const FFetchInteractionSpec& Spec);
	UFUNCTION(BlueprintCallable, Category="WalkAnywhere|Fetch")
	static FHumanoidInteractionStatus StartFetch(AActor* Humanoid, AActor* Target, const FFetchInteractionSpec& Spec);
	UFUNCTION(BlueprintCallable, Category="WalkAnywhere|Fetch")
	static FHumanoidInteractionStatus StopFetch(AActor* Humanoid);
	UFUNCTION(BlueprintPure, Category="WalkAnywhere|Fetch")
	static FHumanoidInteractionStatus GetFetchStatus(AActor* Humanoid);
};
