// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Containers/Queue.h"
#include "AnimActionComponent.generated.h"

class AActor;
class USkeletalMeshComponent;
class UAnimSequence;
class USkeletalMesh;
class USkeleton;

UENUM(BlueprintType)
enum class EAnimActionState : uint8
{
	Idle,
	Playing,
	Completed,
	Stopped,
	Failed,
	Waiting,
	Paused,
};

UENUM(BlueprintType)
enum class EAnimRootMotionMode : uint8
{
	Continue = 0,
	ForceOrigin = 1,
	/** Deprecated for new animation queues; retained to avoid breaking existing callers. */
	Freeze = 2,
};

USTRUCT(BlueprintType)
struct SIMCAPTURE_API FAnimActionStatus
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly)
	EAnimActionState State = EAnimActionState::Idle;

	UPROPERTY(BlueprintReadOnly)
	FString Action;

	UPROPERTY(BlueprintReadOnly)
	FString Error;

	UPROPERTY(BlueprintReadOnly)
	int32 QueueIndex = -1;

	UPROPERTY(BlueprintReadOnly)
	int32 QueueLength = 0;

	UPROPERTY(BlueprintReadOnly)
	int32 RepeatsRemaining = 0;

	UPROPERTY(BlueprintReadOnly)
	float PlaybackPositionSeconds = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float WaitRemainingSeconds = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	float ActionElapsedSeconds = 0.0f;

	UPROPERTY(BlueprintReadOnly)
	FString MeshAsset;

	UPROPERTY(BlueprintReadOnly)
	FString MeshSkeleton;

	UPROPERTY(BlueprintReadOnly)
	FString SequenceSkeleton;

	UPROPERTY(BlueprintReadOnly)
	bool bMeshIdentityPreserved = true;

	UPROPERTY(BlueprintReadOnly)
	uint8 RootMotionMode = static_cast<uint8>(EAnimRootMotionMode::Continue);

	/** Runtime implementation marker used to reject stale plugin binaries. */
	UPROPERTY(BlueprintReadOnly)
	FString ImplementationVersion = TEXT("anim_queue_continuous_v27_root_cycle_frame");

	/** Human-readable mode that the component actually applied. */
	UPROPERTY(BlueprintReadOnly)
	FString EffectiveRootMotionMode = TEXT("continue_root");
};

/** One scheduled action. Negative EndAfterSeconds means use the clip's natural end. */
USTRUCT(BlueprintType)
struct SIMCAPTURE_API FAnimActionSpec
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	FString Name;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	int32 Count = 1;   // -1 = infinite

	/** Delay relative to the completion of the preceding queue item. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float WaitSeconds = 0.0f;

	/** Forced duration from playback start. Negative means natural clip completion. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float EndAfterSeconds = -1.0f;

	/** Freeze the final single-node pose after this many seconds; negative disables it. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PauseAfterSeconds = -1.0f;

	/** Initial source-sequence time. Negative selects the normal clip boundary. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float StartPositionSeconds = -1.0f;

	/** Signed playback rate. Negative values play the source sequence backwards. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float PlayRate = 1.0f;

	/** Source time at which forward playback holds, then reverses in-place. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float ReverseAtPositionSeconds = -1.0f;

	/** Wall-clock hold duration at ReverseAtPositionSeconds. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float HoldBeforeReverseSeconds = 0.0f;

	/** Source time at which reversed playback pauses. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float FinalPausePositionSeconds = -1.0f;

	/** Per-action root mode: continue (default), force origin, or deprecated freeze. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	uint8 RootMotionMode = static_cast<uint8>(EAnimRootMotionMode::Continue);

	/** Align the clip's initial anatomical forward to the requested world heading. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bAlignAnatomicalFacing = false;

	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	float AnatomicalFacingYawDegrees = 0.0f;

	/** Include the displayed mesh root in the pose blend for a grounded owner handoff. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite)
	bool bBlendGroundedEntryPose = false;
};

/**
 * Plays a queue of discrete animation actions on an ego character (e.g. jump x3,
 * then crawl x5), then automatically returns to locomotion.
 *
 * Actions use forced single-node playback. This deliberately does not check
 * affordances or current locomotion state. Stop and queue completion restore the
 * character Animation Blueprint.
 *
 * Exposed through UHumanoidAnimationLibrary so SPEAR can address actors directly.
 */
USTRUCT()
struct FAnimActionAsset
{
	GENERATED_BODY()

	UPROPERTY()
	FString Action;

	UPROPERTY()
	FString AssetPath;
};

UCLASS(Config = Game, ClassGroup = (Sim), meta = (BlueprintSpawnableComponent))
class SIMCAPTURE_API UAnimActionComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UAnimActionComponent();

	/** Play one named action. Count=-1 loops until StopAll. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Animation")
	bool PlayAction(const FString& ActionName, int32 Count = 1);

	/** Replace the queue with the given actions and start playing them. */
	bool PlayActions(const TArray<FAnimActionSpec>& Actions);

	/** Replace per-Ego action paths. Playback never changes the skeletal mesh. */
	void ConfigureAnimationAssets(const TMap<FString, FString>& AnimationAssets);
	void SetTransitionDuration(float DurationSeconds)
	{
		TransitionDurationSeconds = FMath::Max(DurationSeconds, 0.0f);
	}
	float GetTransitionDuration() const { return TransitionDurationSeconds; }


	/** Stop current action(s) and return to locomotion. */
	UFUNCTION(BlueprintCallable, Category = "Humanoid|Animation")
	void StopAll();

	UFUNCTION(BlueprintPure, Category = "Humanoid|Animation")
	FAnimActionStatus GetStatus() const { return Status; }

	/** Resolve an action to an animation compatible with this Ego's bound mesh. */
	UAnimSequence* LoadSequence(const FString& ActionName, FString& OutError);
	bool HasAnimationOverride(const FString& ActionName) const { return AnimationAssetOverrides.Contains(ActionName); }

	virtual void TickComponent(float DeltaTime, ELevelTick TickType,
		FActorComponentTickFunction* ThisTickFunction) override;

private:
	bool PlayNext();
	bool StartCurrentPlayback();
	void AdvanceAndPlayNext();
	void RestoreAnimationBlueprint();
	AActor* GetOwnerActor() const;
	USkeletalMeshComponent* GetMesh() const;
	void Fail(const FString& Error);
	bool EnsureMeshIdentity(FString& OutError);
	void UpdateIdentityStatus(UAnimSequence* Sequence = nullptr);
	FVector GetTrackedRootLocation(FName BoneName) const;
	void UpdateRootRotationTracking();
	void ApplyFallbackRootRotationContribution();
	bool ApplyExtractedRootMotionContribution(float PlaybackPositionSeconds);
	bool ApplyAuthoredRootTrackContribution(float PlaybackPositionSeconds);
	void ApplyRootMotionContribution();
	void ApplyForceOriginIfNeeded(AActor* Actor);

	// Queue of pending actions.
	TArray<FAnimActionSpec> Queue;
	int32 CurrentAction = 0;
	int32 CurrentCountRemaining = 0;
	float CurrentWaitRemaining = 0.0f;
	float CurrentActionElapsed = 0.0f;
	bool bWasActive = false;
	bool bPausedAtEnd = false;
	bool bHoldingBeforeReverse = false;
	bool bReversingCurrent = false;
	float CurrentReverseHoldRemaining = 0.0f;
	FAnimActionStatus Status;

	// Keep the forced single-node sequence alive while it is playing.

	UPROPERTY()
	TObjectPtr<UAnimSequence> PlayingSequence;

	UPROPERTY()
	TObjectPtr<USkeletalMesh> BoundMesh;

	UPROPERTY()
	TObjectPtr<USkeleton> BoundSkeleton;

	UPROPERTY()
	TObjectPtr<UClass> OriginalAnimClass;

	uint8 OriginalAnimationMode = 0;
	TMap<FString, FString> AnimationAssetOverrides;

	// Project-provided named actions are selected by skeleton compatibility.
	UPROPERTY(Config)
	TArray<FAnimActionAsset> ActionCatalog;

	TArray<FName> MotionRootCandidates;

	EAnimRootMotionMode CurrentRootMode = EAnimRootMotionMode::Continue;
	bool bUseNativeCharacterRootMotion = false;
	bool bCurrentPlaybackLoops = false;
	float PreviousPlaybackPositionSeconds = 0.0f;
	float CurrentLoopStartPositionSeconds = 0.0f;
	FName AuthoredRootBoneName = NAME_None;
	FTransform PreviousAuthoredRootTransform = FTransform::Identity;
	bool bHasPreviousAuthoredRootTransform = false;
	FVector AuthoredRootTurnAxis = FVector::UpVector;
	bool bAuthoredRootHasSemanticTurn = false;
	FQuat AuthoredRootTranslationToWorldRotation = FQuat::Identity;
	FVector AuthoredRootComponentScale = FVector::OneVector;
	FVector RootAnchorActorLocation = FVector::ZeroVector;
	FVector CurrentActionActorLocation = FVector::ZeroVector;
	FVector InitialMeshRelativeLocation = FVector::ZeroVector;
	FQuat InitialMeshRelativeRotation = FQuat::Identity;
	FVector QueueMeshRelativeLocation = FVector::ZeroVector;
	FQuat QueueMeshRelativeRotation = FQuat::Identity;
	FVector PendingTransitionPelvisWorldLocation = FVector::ZeroVector;
	bool bHasPendingTransitionPelvisWorldLocation = false;
	FVector ReferencePelvisLocation = FVector::ZeroVector;
	bool bHasReferencePelvisLocation = false;
	FVector RootPoseCompensation = FVector::ZeroVector;
	bool bHasRootPoseCompensation = false;
	TMap<FName, FVector> CurrentActionRootLocations;
	TMap<FName, FQuat> CurrentActionStartRootRotations;
	TMap<FName, FQuat> CurrentActionLatestRootRotations;
	float TransitionDurationSeconds = 0.5f;
};
