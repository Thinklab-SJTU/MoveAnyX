// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "AnimActionComponent.h"
#include "AnimationPoseReadiness.h"

#include "Animation/AnimInstance.h"
#include "Animation/AnimationPoseData.h"
#include "Animation/AnimSequence.h"
#include "Animation/AnimSingleNodeInstance.h"
#include "Animation/Skeleton.h"
#include "HumanoidInteractionAnimInstance.h"
#include "HumanoidRig.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "GameFramework/Character.h"

namespace
{
	FName ResolvePelvis(const USkeletalMeshComponent* Mesh)
	{
		const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
		return Asset ? HumanoidRig::ResolveBone(*Asset, TEXT("pelvis")) : NAME_None;
	}
}

UAnimActionComponent::UAnimActionComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	PrimaryComponentTick.bStartWithTickEnabled = true;
}

UAnimSequence* UAnimActionComponent::LoadSequence(const FString& ActionName, FString& OutError)
{
	USkeletalMeshComponent* Mesh = GetMesh();
	USkeletalMesh* MeshAsset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	const auto Load = [](const FString& Path) { return LoadObject<UAnimSequence>(nullptr, *Path); };
	const auto IsCompatible = [MeshAsset](const UAnimSequence* Clip)
	{
		const USkeleton* Skeleton = Clip ? Clip->GetSkeleton() : nullptr;
		return MeshAsset && Skeleton && Skeleton->IsCompatibleMesh(MeshAsset, true);
	};
	if (const FString* Override = AnimationAssetOverrides.Find(ActionName))
	{
		UAnimSequence* Clip = Load(*Override);
		if (IsCompatible(Clip)) return Clip;
		OutError = FString::Printf(
			TEXT("Cannot play '%s' from '%s' on mesh '%s'; configure a compatible animation asset"),
			*ActionName, **Override,
			MeshAsset ? *MeshAsset->GetPathName() : TEXT("None"));
		return nullptr;
	}
	UAnimSequence* CompatibleClip = nullptr;
	for (const FAnimActionAsset& Entry : ActionCatalog)
	{
		if (Entry.Action != ActionName) continue;
		UAnimSequence* Clip = Load(Entry.AssetPath);
		if (!IsCompatible(Clip)) continue;
		if (Clip->GetSkeleton() == MeshAsset->GetSkeleton()) return Clip;
		if (!CompatibleClip) CompatibleClip = Clip;
	}
	if (CompatibleClip) return CompatibleClip;
	OutError = FString::Printf(TEXT("No compatible animation asset mapping for action '%s' on mesh '%s'"),
		*ActionName, MeshAsset ? *MeshAsset->GetPathName() : TEXT("None"));
	return nullptr;
}

void UAnimActionComponent::ConfigureAnimationAssets(const TMap<FString, FString>& AnimationAssets)
{
	AnimationAssetOverrides = AnimationAssets;
}

bool UAnimActionComponent::EnsureMeshIdentity(FString& OutError)
{
	AActor* Actor = GetOwnerActor();
	USkeletalMeshComponent* Mesh = GetMesh();
	USkeletalMesh* CurrentMesh = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	if (!Mesh || !CurrentMesh)
	{
		OutError = TEXT("Character has no skeletal mesh asset");
		return false;
	}
	if (!BoundMesh)
	{
		BoundMesh = CurrentMesh;
		BoundSkeleton = CurrentMesh->GetSkeleton();
		OriginalAnimationMode = static_cast<uint8>(Mesh->GetAnimationMode());
		OriginalAnimClass = Mesh->GetAnimClass();
	}
	if (CurrentMesh != BoundMesh)
	{
		Status.bMeshIdentityPreserved = false;
		OutError = FString::Printf(
			TEXT("Ego mesh changed during animation: expected '%s', found '%s'"),
			*BoundMesh->GetPathName(), *CurrentMesh->GetPathName());
		return false;
	}
	return true;
}

void UAnimActionComponent::UpdateIdentityStatus(UAnimSequence* Sequence)
{
	Status.MeshAsset = BoundMesh ? BoundMesh->GetPathName() : FString();
	Status.MeshSkeleton = BoundSkeleton ? BoundSkeleton->GetPathName() : FString();
	Status.SequenceSkeleton = Sequence && Sequence->GetSkeleton()
		? Sequence->GetSkeleton()->GetPathName() : FString();
}

AActor* UAnimActionComponent::GetOwnerActor() const
{
	return GetOwner();
}

USkeletalMeshComponent* UAnimActionComponent::GetMesh() const
{
	AActor* Actor = GetOwnerActor();
	return Actor ? Actor->FindComponentByClass<USkeletalMeshComponent>() : nullptr;
}

void UAnimActionComponent::Fail(const FString& Error)
{
	RestoreAnimationBlueprint();
	Queue.Reset();
	CurrentAction = 0;
	CurrentCountRemaining = 0;
	CurrentWaitRemaining = 0.0f;
	CurrentActionElapsed = 0.0f;
	bPausedAtEnd = false;
	bHoldingBeforeReverse = false;
	bReversingCurrent = false;
	bCurrentPlaybackLoops = false;
	CurrentReverseHoldRemaining = 0.0f;
	Status.State = EAnimActionState::Failed;
	Status.Error = Error;
	Status.WaitRemainingSeconds = 0.0f;
	PlayingSequence = nullptr;
	bWasActive = false;
	UE_LOG(LogTemp, Error, TEXT("[SimAnim] %s"), *Error);
}

bool UAnimActionComponent::PlayAction(const FString& ActionName, int32 Count)
{
	if (Count == 0 || Count < -1)
	{
		Fail(FString::Printf(TEXT("Invalid repeat count %d; expected -1 or a positive value"), Count));
		return false;
	}

	FAnimActionSpec Spec;
	Spec.Name = ActionName;
	Spec.Count = Count;
	return PlayActions({Spec});
}

bool UAnimActionComponent::PlayActions(const TArray<FAnimActionSpec>& Actions)
{
	FString IdentityError;
	if (!EnsureMeshIdentity(IdentityError))
	{
		Fail(IdentityError);
		return false;
	}
	for (const FAnimActionSpec& Spec : Actions)
	{
		if (Spec.Name.IsEmpty())
		{
			Fail(TEXT("Animation action name cannot be empty"));
			return false;
		}
		if (Spec.RootMotionMode > static_cast<uint8>(EAnimRootMotionMode::Freeze))
		{
			Fail(FString::Printf(
				TEXT("Invalid RootMotionMode %d for action '%s'; expected continue_root/force_origin/freeze_root"),
				(int)Spec.RootMotionMode, *Spec.Name));
			return false;
		}
		if (Spec.Count == 0 || Spec.Count < -1)
		{
			Fail(FString::Printf(TEXT("Invalid repeat count %d for action '%s'; expected -1 or a positive value"), Spec.Count, *Spec.Name));
			return false;
		}
		if (Spec.WaitSeconds < 0.0f)
		{
			Fail(FString::Printf(TEXT("WaitSeconds cannot be negative for action '%s'"), *Spec.Name));
			return false;
		}
		if (Spec.EndAfterSeconds < -1.0f || Spec.PauseAfterSeconds < -1.0f)
		{
			Fail(FString::Printf(TEXT("Animation time controls cannot be less than -1 for action '%s'"), *Spec.Name));
			return false;
		}
		if (Spec.StartPositionSeconds < -1.0f || !FMath::IsFinite(Spec.StartPositionSeconds)
			|| !FMath::IsFinite(Spec.PlayRate) || FMath::IsNearlyZero(Spec.PlayRate))
		{
			Fail(FString::Printf(TEXT("Invalid start position or play rate for action '%s'"), *Spec.Name));
			return false;
		}
		if (Spec.ReverseAtPositionSeconds < -1.0f
			|| Spec.HoldBeforeReverseSeconds < 0.0f
			|| Spec.FinalPausePositionSeconds < -1.0f
			|| !FMath::IsFinite(Spec.ReverseAtPositionSeconds)
			|| !FMath::IsFinite(Spec.HoldBeforeReverseSeconds)
			|| !FMath::IsFinite(Spec.FinalPausePositionSeconds)
			|| (Spec.ReverseAtPositionSeconds >= 0.0f
				&& (Spec.PlayRate < 0.0f
					|| Spec.FinalPausePositionSeconds < 0.0f
					|| Spec.FinalPausePositionSeconds >= Spec.ReverseAtPositionSeconds)))
		{
			Fail(FString::Printf(TEXT("Invalid in-place reverse controls for action '%s'"), *Spec.Name));
			return false;
		}
	}

	AActor* Actor = GetOwnerActor();
	USkeletalMeshComponent* Mesh = GetMesh();
	// A paused action can remain recorded here while another system (for
	// example navigation) owns the mesh.  Restoring our saved AnimBP in that
	// case destroys the current owner's final pose before StartCurrentPlayback
	// snapshots it, exposing a reference/T-pose for the first transition frame.
	// Restore only while this component's interaction instance still owns the
	// mesh; otherwise preserve the externally-owned pose as the blend source.
	if (Mesh && PlayingSequence
		&& Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance()))
	{
		RestoreAnimationBlueprint();
	}
	// Capture the locomotion/reference pose once, before single-node playback.
	// A finished single-node clip can temporarily leave SpaceBases empty; asking
	// GetBoneLocation() for every queue transition then asserts inside UE.
	bHasReferencePelvisLocation = false;
	if (const FName Pelvis = ResolvePelvis(Mesh); !Pelvis.IsNone())
	{
		Mesh->RefreshBoneTransforms();
		ReferencePelvisLocation = Mesh->GetBoneLocation(
			Pelvis, EBoneSpaces::ComponentSpace);
		bHasReferencePelvisLocation = true;
	}

	Queue = Actions;
	QueueMeshRelativeLocation = Mesh->GetRelativeLocation();
	QueueMeshRelativeRotation = Mesh->GetRelativeRotation().Quaternion();
	CurrentAction = 0;
	CurrentCountRemaining = 0;
	CurrentWaitRemaining = 0.0f;
	CurrentActionElapsed = 0.0f;
	bPausedAtEnd = false;
	bHoldingBeforeReverse = false;
	bReversingCurrent = false;
	bCurrentPlaybackLoops = false;
	CurrentReverseHoldRemaining = 0.0f;
	bWasActive = false;
	bHasPendingTransitionPelvisWorldLocation = false;
	CurrentActionActorLocation = Actor ? Actor->GetActorLocation() : FVector::ZeroVector;
	RootAnchorActorLocation = CurrentActionActorLocation;
	Status = FAnimActionStatus();
	UpdateIdentityStatus();
	Status.QueueLength = Queue.Num();

	if (Queue.IsEmpty())
	{
		Fail(TEXT("Animation queue is empty"));
		return false;
	}
	UE_LOG(LogTemp, Log, TEXT("[SimAnim] play %d action(s)"), Queue.Num());
	return PlayNext();
}

void UAnimActionComponent::StopAll()
{
	Queue.Reset();
	CurrentAction = 0;
	CurrentCountRemaining = 0;
	CurrentWaitRemaining = 0.0f;
	CurrentActionElapsed = 0.0f;
	bPausedAtEnd = false;
	bHoldingBeforeReverse = false;
	bReversingCurrent = false;
	CurrentReverseHoldRemaining = 0.0f;

	RestoreAnimationBlueprint();
	PlayingSequence = nullptr;
	bWasActive = false;
	Status.State = EAnimActionState::Stopped;
	Status.RepeatsRemaining = 0;
	Status.WaitRemainingSeconds = 0.0f;
	UE_LOG(LogTemp, Log, TEXT("[SimAnim] stop — returned to locomotion"));
}

bool UAnimActionComponent::PlayNext()
{
	AActor* Actor = GetOwnerActor();
	if (!Actor)
	{
		Fail(TEXT("Animation owner is not a valid actor with a skeletal mesh"));
		return false;
	}
	USkeletalMeshComponent* Mesh = GetMesh();
	// Single-node playback creates/uses UAnimSingleNodeInstance itself.  Requiring
	// a pre-existing AnimInstance made plain SkeletalMeshActor targets (including
	// retargeted Manny/SMPL-X meshes) fail before PlayAnimation() could run.
	if (!Mesh)
	{
		Fail(TEXT("Character has no skeletal mesh"));
		return false;
	}
	// Root translation/rotation is read from the evaluated component-space pose.
	// A plain SkeletalMeshActor does not have CharacterMovement to consume root
	// motion for us, so this component must tick after the skeletal mesh has
	// advanced its animation. Otherwise every sample remains stale until the clip
	// transition and the complete displacement is applied as one visible jump.
	AddTickPrerequisiteComponent(Mesh);
	// Scene-capture-only/headless SPEAR runs have no main viewport to mark the mesh
	// visible. Keep pose evaluation active so sensor frames observe the animation.
	Mesh->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
	Mesh->SetComponentTickEnabled(true);
	bWasActive = false;   // start a fresh active-polling cycle

	// Queue exhausted -> restore character locomotion. A plain skeletal-mesh
	// actor has no locomotion AnimBP to restore; reinitializing it exposes the
	// reference pose whose floating pelvis is at Z=0 and visibly sinks G1 into
	// the floor. Freeze the final evaluated frame instead.
	if (CurrentAction >= Queue.Num())
	{
		const bool bHoldPlainSkeletalActor = Actor
			&& Actor->GetRootComponent() == Mesh
			&& !Cast<ACharacter>(Actor);
		if (bHoldPlainSkeletalActor)
		{
			if (UAnimSingleNodeInstance* Node = Mesh->GetSingleNodeInstance())
			{
				Node->SetPlaying(false);
			}
			Mesh->TickAnimation(0.0f, false);
			Mesh->RefreshBoneTransforms();
			UE_LOG(LogTemp, Log, TEXT("[SimAnim] queue done — held final skeletal pose"));
		}
		else
		{
			RestoreAnimationBlueprint();
			UE_LOG(LogTemp, Log, TEXT("[SimAnim] queue done — returned to locomotion"));
		}
		PlayingSequence = nullptr;
		bWasActive = false;
		Status.State = EAnimActionState::Completed;
		Status.QueueIndex = Queue.Num();
		Status.RepeatsRemaining = 0;
		Status.WaitRemainingSeconds = 0.0f;
		return true;
	}

	const FAnimActionSpec& Spec = Queue[CurrentAction];
	CurrentCountRemaining = Spec.Count;
	CurrentWaitRemaining = Spec.WaitSeconds;
	CurrentActionElapsed = 0.0f;
	bPausedAtEnd = false;
	bHoldingBeforeReverse = false;
	bReversingCurrent = false;
	CurrentReverseHoldRemaining = 0.0f;
	Status.Action = Spec.Name;
	Status.Error.Reset();
	Status.QueueIndex = CurrentAction;
	Status.QueueLength = Queue.Num();
	Status.RepeatsRemaining = CurrentCountRemaining;
	Status.RootMotionMode = Queue[CurrentAction].RootMotionMode;
	Status.PlaybackPositionSeconds = 0.0f;
	Status.WaitRemainingSeconds = CurrentWaitRemaining;
	Status.ActionElapsedSeconds = 0.0f;

	if (CurrentWaitRemaining > KINDA_SMALL_NUMBER)
	{
		RestoreAnimationBlueprint();
		Status.State = EAnimActionState::Waiting;
		UE_LOG(LogTemp, Log, TEXT("[SimAnim] waiting %.3fs before action #%d '%s'"),
			CurrentWaitRemaining, CurrentAction, *Spec.Name);
		return true;
	}
	return StartCurrentPlayback();
}

bool UAnimActionComponent::StartCurrentPlayback()
{
	AActor* Actor = GetOwnerActor();
	if (!Actor)
	{
		Fail(TEXT("Animation owner is not a valid actor with a skeletal mesh"));
		return false;
	}
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Mesh)
	{
		Fail(TEXT("Character has no skeletal mesh"));
		return false;
	}
	FPoseSnapshot EntryPoseSnapshot;
	Mesh->SnapshotPose(EntryPoseSnapshot);
	const FTransform EntryMeshWorld = Mesh->GetComponentTransform();
	const bool bAuthoredEntryPose = SimCapturePose::CanBlendFromSnapshot(Mesh, EntryPoseSnapshot);
	if (!bAuthoredEntryPose) EntryPoseSnapshot.Reset();
	UE_LOG(LogTemp, Display, TEXT("[PoseEntry] animation authored_blend_source=%d"), int32(bAuthoredEntryPose));
	const FAnimActionSpec& Spec = Queue[CurrentAction];
	const FString& ActionName = Spec.Name;
	CurrentRootMode = static_cast<EAnimRootMotionMode>(Spec.RootMotionMode);
	Status.EffectiveRootMotionMode = CurrentRootMode == EAnimRootMotionMode::Continue
		? TEXT("continue_root")
		: CurrentRootMode == EAnimRootMotionMode::ForceOrigin
			? TEXT("force_origin") : TEXT("freeze_root");
	if (CurrentRootMode == EAnimRootMotionMode::ForceOrigin)
	{
		ApplyForceOriginIfNeeded(Actor);
	}
	else if (CurrentRootMode == EAnimRootMotionMode::Freeze)
	{
		CurrentActionActorLocation = Actor->GetActorLocation();
	}
	// Every authored clip starts with its root track near zero.  The inverse mesh
	// offset accumulated while transferring the previous clip's root to Actor must
	// therefore not leak into this clip, or its first pose jumps back by exactly the
	// preceding clip's travel distance.
	const bool bMeshIsActorRoot = Actor->GetRootComponent() == Mesh;
	if (!bMeshIsActorRoot)
	{
		Mesh->SetRelativeLocation(QueueMeshRelativeLocation);
		Mesh->SetRelativeRotation(QueueMeshRelativeRotation);
	}
	InitialMeshRelativeLocation = Mesh->GetRelativeLocation();
	InitialMeshRelativeRotation = Mesh->GetRelativeRotation().Quaternion();
	// Pelvis translations in the converted G1 clips are absolute positions in
	// the clip-start frame. Keep that frame fixed while the actor turns; using
	// the actor's changing rotation would bend an already-curved trajectory twice.
	AuthoredRootTranslationToWorldRotation = Mesh->GetComponentQuat();
	AuthoredRootComponentScale = Mesh->GetComponentScale();
	RootPoseCompensation = FVector::ZeroVector;
	bHasRootPoseCompensation = false;
	// Imported SMPL-X clips can retain a standing pelvis height in the source
	// bind pose while UE evaluates the first animation frame relative to a zeroed
	// pelvis track. Preserve that static height as a mesh offset; root motion
	// itself remains owned by CharacterMovement and is not altered.
	FString LoadError;
	UAnimSequence* Seq = LoadSequence(ActionName, LoadError);
	if (!Seq)
	{
		Fail(LoadError);
		return false;
	}
	FString IdentityError;
	if (!EnsureMeshIdentity(IdentityError))
	{
		Fail(IdentityError);
		return false;
	}
	UpdateIdentityStatus(Seq);
	UE_LOG(LogTemp, Log, TEXT("[SimAnim] loaded seq '%s' plen=%.2fs numFrames=%d skel=%s"),
		*Seq->GetName(), Seq->GetPlayLength(), Seq->GetNumberOfSampledKeys(),
		Seq->GetSkeleton() ? *Seq->GetSkeleton()->GetName() : TEXT("NULL"));
	// This API intentionally forces the requested clip. Single-node playback bypasses
	// the character AnimGraph, matching the current no-affordance-check semantics.
	// A forced duration owns the transition time. Loop the clip so a duration longer
	// than the asset remains visually active until the scheduled deadline.
	const bool bLoop = CurrentCountRemaining == -1 || Spec.EndAfterSeconds >= 0.0f;
	bCurrentPlaybackLoops = bLoop;
	// Use the shared transient single-node instance so queue actions can blend
	// from the pose visible before this clip replaced the previous action.
	Mesh->SetAnimationMode(EAnimationMode::AnimationBlueprint);
	Mesh->SetAnimInstanceClass(UHumanoidInteractionAnimInstance::StaticClass());
	UHumanoidInteractionAnimInstance* TransitionInstance =
		Cast<UHumanoidInteractionAnimInstance>(Mesh->GetAnimInstance());
	if (!TransitionInstance)
	{
		Fail(TEXT("Could not create transition animation instance"));
		return false;
	}
	TransitionInstance->SetAnimationAsset(Seq, bLoop, Spec.PlayRate);
	// Direct sequence sampling transfers horizontal root travel to Actor below.
	// Remove the same XY translation from the evaluated pose so the visible
	// pelvis does not travel a second time inside the moving Actor. Preserve Z:
	// G1's floating pelvis carries its authored standing height there.
	TransitionInstance->SetLockHorizontalTranslation(
		CurrentRootMode == EAnimRootMotionMode::Continue && Seq->bEnableRootMotion);
	TransitionInstance->SetPreserveRootBonesDuringBlend(
		!Spec.bBlendGroundedEntryPose, !Spec.bBlendGroundedEntryPose);
	// Real skeleton segments are rigid across queue playback and interactions.
	// Enforcing the same invariant before a click transition prevents the entry
	// snapshot from containing translated/scaled limbs that would otherwise be
	// corrected in a single frame when the interaction solver takes ownership.
	TransitionInstance->SetConstrainRealBoneLengths(true);
	const float DefaultStartPosition = Spec.PlayRate < 0.0f
		? Seq->GetPlayLength()
		: FMath::Min(1.0f / 30.0f, Seq->GetPlayLength());
	const float InitialPosition = Spec.StartPositionSeconds >= 0.0f
		? FMath::Clamp(Spec.StartPositionSeconds, 0.0f, Seq->GetPlayLength())
		: DefaultStartPosition;
	if (Spec.bAlignAnatomicalFacing && CurrentRootMode == EAnimRootMotionMode::ForceOrigin)
	{
		const FRotator ActorRotation = Actor->GetActorRotation();
		const FRotator Facing(ActorRotation.Pitch, Spec.AnatomicalFacingYawDegrees, ActorRotation.Roll);
		const FQuat FacingChange = Facing.Quaternion() * ActorRotation.Quaternion().Inverse();
		const FQuat ComponentBasis = (FacingChange * Mesh->GetComponentQuat()).GetNormalized();
		const FVector WorldForward = HumanoidRig::ResolveClipForward(
			*Mesh->GetSkeletalMeshAsset(), *Seq, InitialPosition,
			InitialPosition + 0.1f, ComponentBasis);
		FTransform InitialPelvis;
		if (!FMath::IsFinite(Spec.AnatomicalFacingYawDegrees) || WorldForward.IsNearlyZero()
			|| !HumanoidRig::SampleBoneComponent(*Seq, ResolvePelvis(Mesh), InitialPosition, InitialPelvis))
		{
			Fail(TEXT("Could not resolve anatomical forward for the scheduled animation"));
			return false;
		}
		const float Correction = FMath::FindDeltaAngleDegrees(
			WorldForward.Rotation().Yaw, Spec.AnatomicalFacingYawDegrees);
		// Navigation takes over this actor after the authored pickup. Give both
		// phases the same heading so the first turn starts from the visible pose.
		Actor->SetActorRotation(Facing, ETeleportType::TeleportPhysics);
		AuthoredRootTranslationToWorldRotation = Mesh->GetComponentQuat();
		TransitionInstance->SetSourceBasisYawDegrees(Correction, InitialPelvis.GetLocation(),
			ComponentBasis.UnrotateVector(FVector::UpVector));
	}
	CurrentLoopStartPositionSeconds = bLoop ? InitialPosition : 0.0f;
	TransitionInstance->SetMinimumLoopTimeSeconds(
		bLoop ? InitialPosition : 0.0f);
	TransitionInstance->PlayAnim(bLoop, Spec.PlayRate, InitialPosition);
	// Establish the root-motion baseline from the new clip's first evaluated pose.
	// Sampling before PlayAnimation() reads the previous clip's final pose; when the
	// next clip is idle, that stale baseline can cancel the displacement just applied.
	Mesh->RefreshBoneTransforms();
	CurrentActionRootLocations.Reset();
	CurrentActionStartRootRotations.Reset();
	CurrentActionLatestRootRotations.Reset();
	UAnimSingleNodeInstance* SingleNode = Mesh->GetSingleNodeInstance();
	if (!SingleNode || !SingleNode->IsPlaying())
	{
		Fail(FString::Printf(TEXT("Skeletal mesh rejected single-node animation '%s'"), *ActionName));
		return false;
	}
	// Extract root-enabled clips from the pose, then apply the complete transform
	// ourselves each tick. CharacterMovement's single-node path did not propagate
	// rotation to the Actor, so a turn moved the skeleton while the chase camera
	// remained on the old heading.
	// Range extraction is deterministic and does not depend on when the skeletal
	// component's parallel pose buffer becomes visible. It is therefore also the
	// correct path for plain SkeletalMeshActor egos such as G1.
	bUseNativeCharacterRootMotion = Seq->bEnableRootMotion;
	SingleNode->SetRootMotionMode(bUseNativeCharacterRootMotion
		? ERootMotionMode::IgnoreRootMotion : ERootMotionMode::NoRootMotionExtraction);
	// Sep-13 FBX imports retain the source bind pose as key zero. Starting every
	// queued clip exactly at t=0 exposes a one-frame T-pose between otherwise
	// continuous actions. Begin at the first authored motion sample instead.
	SingleNode->SetPosition(InitialPosition, false);
	PreviousPlaybackPositionSeconds = SingleNode->GetCurrentTime();
	AuthoredRootBoneName = NAME_None;
	MotionRootCandidates = HumanoidRig::ResolveMotionRootCandidates(*Mesh->GetSkeletalMeshAsset());
	PreviousAuthoredRootTransform = FTransform::Identity;
	bHasPreviousAuthoredRootTransform = false;
	AuthoredRootTurnAxis = FVector::UpVector;
	bAuthoredRootHasSemanticTurn = false;
	// PlayAnimation/SetPosition only update the player state. Force evaluation now
	// so the first observable frame of the next queue item is its own pose rather
	// than the previous clip's final SpaceBases buffer.
	Mesh->TickAnimation(0.0f, false);
	Mesh->RefreshBoneTransforms();
	const FName Pelvis = ResolvePelvis(Mesh);
	const int32 PelvisIndex = Mesh->GetBoneIndex(Pelvis);
	// Imported SMPL-X character clips carry a standing pelvis height even when
	// UE root extraction is disabled. Plain skeletal-mesh actors (for example
	// G1) already encode their model-space root height and must keep it intact.
	if (Cast<ACharacter>(Actor) && PelvisIndex != INDEX_NONE && bHasReferencePelvisLocation
		&& Mesh->GetComponentSpaceTransforms().IsValidIndex(PelvisIndex))
	{
		const FVector AnimatedPelvisLocation = Mesh->GetBoneLocation(Pelvis, EBoneSpaces::ComponentSpace);
		RootPoseCompensation = ReferencePelvisLocation - AnimatedPelvisLocation;
		if (RootPoseCompensation.SizeSquared() > KINDA_SMALL_NUMBER)
		{
			// Both pelvis samples are in skeletal-component space, while
			// RelativeLocation is expressed in the mesh parent's coordinates.
			// SMPL meshes carry a 90-degree relative rotation, so adding the raw
			// component-space delta sends horizontal compensation down the wrong
			// world axis and produces metre-scale jumps at animation hand-offs.
			const FVector ParentSpaceCompensation =
				InitialMeshRelativeRotation.RotateVector(RootPoseCompensation);
			Mesh->SetRelativeLocation(
				InitialMeshRelativeLocation + ParentSpaceCompensation);
			bHasRootPoseCompensation = true;
			Mesh->RefreshBoneTransforms();
			UE_LOG(LogTemp, Log, TEXT("[SimAnim] applied static root-pose compensation pelvis delta=(%.2f, %.2f, %.2f) cm"),
				RootPoseCompensation.X, RootPoseCompensation.Y, RootPoseCompensation.Z);
		}
	}
	if (bHasPendingTransitionPelvisWorldLocation && PelvisIndex != INDEX_NONE
		&& !Seq->bEnableRootMotion)
	{
		const FVector NewPelvisWorldLocation = Mesh->GetSocketLocation(Pelvis);
		const FVector AlignmentDelta = PendingTransitionPelvisWorldLocation - NewPelvisWorldLocation;
		if (!AlignmentDelta.IsNearlyZero(0.01f))
		{
			Mesh->AddWorldOffset(AlignmentDelta, false, nullptr, ETeleportType::TeleportPhysics);
			Mesh->RefreshBoneTransforms();
		}
		bHasPendingTransitionPelvisWorldLocation = false;
	}
	else if (Seq->bEnableRootMotion)
	{
		// Extracted root motion already leaves the new clip at the accumulated
		// Actor transform. Aligning its pelvis world position would apply the
		// preceding clip's complete displacement a second time at the boundary.
		bHasPendingTransitionPelvisWorldLocation = false;
	}
	// Root-motion baselines and static mesh compensation above must come from
	// the unblended target clip. Activate the visual body cross-fade only after
	// those values are established, and never interpolate root/pelvis tracks.
	if (EntryPoseSnapshot.bIsValid
		&& TransitionDurationSeconds > KINDA_SMALL_NUMBER)
	{
		if (Spec.bBlendGroundedEntryPose)
		{
			// Static clip compensation can move the mesh during the owner change.
			// Express the old visual root in the new component frame before blending.
			const FName RootBone = Mesh->GetBoneName(0);
			const int32 Root = EntryPoseSnapshot.BoneNames.IndexOfByKey(RootBone);
			if (EntryPoseSnapshot.LocalTransforms.IsValidIndex(Root))
			{
				FTransform& Local = EntryPoseSnapshot.LocalTransforms[Root];
				Local = (Local * EntryMeshWorld).GetRelativeTransform(Mesh->GetComponentTransform());
			}
		}
		TransitionInstance->RequestPoseBlendFromSnapshot(
			EntryPoseSnapshot, TransitionDurationSeconds);
		Mesh->TickAnimation(0.0f, false);
		Mesh->RefreshBoneTransforms();
	}
	PlayingSequence = Seq;
	UE_LOG(LogTemp, Log, TEXT("[SimAnim] forced single-node action #%d (repeat remaining=%d) sequence=%s loop=%d root_enabled=%d native_character_root=%d"),
		CurrentAction, CurrentCountRemaining, *PlayingSequence->GetName(), (int)bLoop,
		(int)Seq->bEnableRootMotion, (int)bUseNativeCharacterRootMotion);

	Status.State = EAnimActionState::Playing;
	Status.Action = ActionName;
	Status.Error.Reset();
	Status.QueueIndex = CurrentAction;
	Status.QueueLength = Queue.Num();
	Status.RootMotionMode = static_cast<uint8>(CurrentRootMode);
	Status.RepeatsRemaining = CurrentCountRemaining;
	Status.PlaybackPositionSeconds = SingleNode->GetCurrentTime();
	Status.WaitRemainingSeconds = 0.0f;
	bWasActive = true;
	return true;
}

/** Advance the queue (repeat count, next action) and play the next one. */
void UAnimActionComponent::AdvanceAndPlayNext()
{
	USkeletalMeshComponent* Mesh = GetMesh();
	const FName Pelvis = ResolvePelvis(Mesh);
	if (!Pelvis.IsNone())
	{
		PendingTransitionPelvisWorldLocation = Mesh->GetSocketLocation(Pelvis);
		bHasPendingTransitionPelvisWorldLocation = true;
	}
	if (CurrentCountRemaining > 0)
	{
		CurrentCountRemaining--;
	}
	if (CurrentCountRemaining == 0)
	{
		CurrentAction++;   // move to next action (or past the end)
		CurrentCountRemaining = 0;
	}
	PlayingSequence = nullptr;
	bUseNativeCharacterRootMotion = false;
	if (Mesh)
	{
		const bool bMeshIsActorRoot = GetOwnerActor()
			&& GetOwnerActor()->GetRootComponent() == Mesh;
		if (!bMeshIsActorRoot && bHasRootPoseCompensation)
		{
			Mesh->SetRelativeLocation(InitialMeshRelativeLocation);
		}
		if (!bMeshIsActorRoot)
		{
			Mesh->SetRelativeRotation(InitialMeshRelativeRotation);
		}
		Mesh->RefreshBoneTransforms();
	}
	RootPoseCompensation = FVector::ZeroVector;
	bHasRootPoseCompensation = false;
	if (CurrentCountRemaining > 0)
	{
		StartCurrentPlayback();
	}
	else
	{
		PlayNext();
	}
}

void UAnimActionComponent::RestoreAnimationBlueprint()
{
	AActor* Actor = GetOwnerActor();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Mesh) return;
	Mesh->Stop();
	const EAnimationMode::Type Mode = static_cast<EAnimationMode::Type>(OriginalAnimationMode);
	Mesh->SetAnimationMode(Mode);
	if (Mode == EAnimationMode::AnimationBlueprint)
	{
		Mesh->SetAnimInstanceClass(OriginalAnimClass);
	}
	Mesh->InitAnim(true);
}

void UAnimActionComponent::TickComponent(float DeltaTime, ELevelTick TickType,
	FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

	if (Queue.IsEmpty())
	{
		bWasActive = false;
		return;
	}
	if (bPausedAtEnd)
	{
		return;
	}

	if (Status.State == EAnimActionState::Waiting)
	{
		CurrentWaitRemaining = FMath::Max(0.0f, CurrentWaitRemaining - DeltaTime);
		Status.WaitRemainingSeconds = CurrentWaitRemaining;
		if (CurrentWaitRemaining <= KINDA_SMALL_NUMBER)
		{
			StartCurrentPlayback();
		}
		return;
	}

	if (!PlayingSequence)
	{
		bWasActive = false;
		return;
	}

	AActor* Actor = GetOwnerActor();
	USkeletalMeshComponent* Mesh = GetMesh();
	FString IdentityError;
	if (CurrentRootMode != EAnimRootMotionMode::Continue && Actor)
	{
		ApplyForceOriginIfNeeded(Actor);
	}
	if (!EnsureMeshIdentity(IdentityError))
	{
		Fail(IdentityError);
		return;
	}
	// Some imported SMPL clips carry a root/pelvis translation in component space
	// even when the requested policy is freeze_root. Keep the actor fixed and
	// counter that component-space translation so the visible mesh stays centered.
	if (CurrentRootMode == EAnimRootMotionMode::Freeze && Mesh
		&& PlayingSequence && !PlayingSequence->bEnableRootMotion)
	{
		Mesh->RefreshBoneTransforms();
		FName CorrectionBone = NAME_None;
		FVector LargestDelta = FVector::ZeroVector;
		for (const TPair<FName, FVector>& Entry : CurrentActionRootLocations)
		{
			const FVector Candidate = Mesh->GetBoneLocation(Entry.Key, EBoneSpaces::ComponentSpace) - Entry.Value;
			if (Candidate.SizeSquared() > LargestDelta.SizeSquared())
			{
				CorrectionBone = Entry.Key;
				LargestDelta = Candidate;
			}
		}
		if (CorrectionBone != NAME_None && LargestDelta.SizeSquared() > KINDA_SMALL_NUMBER)
		{
			// Correct at the character level. Skeletal evaluation may overwrite a
			// mesh-relative offset later in the frame, while the actor transform is
			// stable for scene captures and keeps the complete visible body in view.
			const FVector WorldDelta = Mesh->GetComponentTransform().TransformVectorNoScale(LargestDelta);
			Actor->SetActorLocation(CurrentActionActorLocation - WorldDelta, false, nullptr, ETeleportType::TeleportPhysics);
		}
	}
	UAnimSingleNodeInstance* SingleNode = Mesh ? Mesh->GetSingleNodeInstance() : nullptr;
	const bool IsActive = SingleNode && SingleNode->IsPlaying();
	const float PlaybackPositionSeconds = SingleNode ? SingleNode->GetCurrentTime() : 0.0f;
	if (CurrentRootMode == EAnimRootMotionMode::Continue && bUseNativeCharacterRootMotion)
	{
		const bool bExtractedMotion = ApplyExtractedRootMotionContribution(PlaybackPositionSeconds);
		UpdateRootRotationTracking();
		// Some converted clips are flagged for root motion even though their structural
		// root is stationary and locomotion remains on pelvis. Fall back only when the
		// native range extraction supplied no translation, avoiding both lost travel
		// and double application for correctly authored root-motion clips.
		if (!bExtractedMotion)
		{
			ApplyRootMotionContribution();
			ApplyFallbackRootRotationContribution();
		}
	}
	else if (CurrentRootMode == EAnimRootMotionMode::Continue)
	{
		UpdateRootRotationTracking();
		ApplyRootMotionContribution();
		ApplyFallbackRootRotationContribution();
	}
	if (auto* Instance = Cast<UHumanoidInteractionAnimInstance>(Mesh ? Mesh->GetAnimInstance() : nullptr);
		Instance && Instance->IsGroundedFootLockEnabled())
	{
		// The first evaluation precedes the actor/root update. Sample the same
		// playback time in its final component frame so both anchors stay in world space.
		Mesh->TickAnimation(0.0f, false);
		Mesh->RefreshBoneTransforms();
	}
	// Do not edit the component-space pose buffer here. The Sep-13 motion assets
	// already contain their contact solution, and mutating that buffer during
	// SingleNode playback leaves SpaceBases empty when a root-enabled clip ends.
	// The next queued animation then remains stuck on its first frame. Interaction
	// contact correction is owned by the separate interaction component.
	CurrentActionElapsed += DeltaTime;
	Status.ActionElapsedSeconds = CurrentActionElapsed;
	Status.PlaybackPositionSeconds = PlaybackPositionSeconds;
	const FAnimActionSpec& Spec = Queue[CurrentAction];
	if (Spec.ReverseAtPositionSeconds >= 0.0f && SingleNode)
	{
		if (!bReversingCurrent && !bHoldingBeforeReverse
			&& PlaybackPositionSeconds >= Spec.ReverseAtPositionSeconds)
		{
			SingleNode->SetPosition(Spec.ReverseAtPositionSeconds, false);
			// This seek corrects scheduler overshoot and is not authored root motion.
			// Reset both extraction baselines so a held frame cannot be mistaken for
			// a complete loop wrap on the next component tick.
			PreviousPlaybackPositionSeconds = Spec.ReverseAtPositionSeconds;
			bHasPreviousAuthoredRootTransform = false;
			SingleNode->SetPlaying(false);
			Mesh->TickAnimation(0.0f, false);
			Mesh->RefreshBoneTransforms();
			bHoldingBeforeReverse = true;
			CurrentReverseHoldRemaining = Spec.HoldBeforeReverseSeconds;
			Status.PlaybackPositionSeconds = Spec.ReverseAtPositionSeconds;
		}
		if (bHoldingBeforeReverse)
		{
			CurrentReverseHoldRemaining = FMath::Max(
				0.0f, CurrentReverseHoldRemaining - DeltaTime);
			if (CurrentReverseHoldRemaining <= KINDA_SMALL_NUMBER)
			{
				bHoldingBeforeReverse = false;
				bReversingCurrent = true;
				SingleNode->SetPlayRate(-FMath::Abs(Spec.PlayRate));
				SingleNode->SetPlaying(true);
				bWasActive = true;
			}
			return;
		}
		if (bReversingCurrent
			&& PlaybackPositionSeconds <= Spec.FinalPausePositionSeconds)
		{
			SingleNode->SetPosition(Spec.FinalPausePositionSeconds, false);
			SingleNode->SetPlaying(false);
			Mesh->TickAnimation(0.0f, false);
			Mesh->RefreshBoneTransforms();
			bPausedAtEnd = true;
			Status.State = EAnimActionState::Paused;
			Status.PlaybackPositionSeconds = Spec.FinalPausePositionSeconds;
			Status.RepeatsRemaining = 0;
			return;
		}
	}
	if (Spec.EndAfterSeconds >= 0.0f && CurrentActionElapsed >= Spec.EndAfterSeconds)
	{
		CurrentCountRemaining = 0;
		CurrentAction++;
		PlayingSequence = nullptr;
		Mesh->Stop();
		PlayNext();
		return;
	}
	if (Spec.PauseAfterSeconds >= 0.0f && CurrentActionElapsed >= Spec.PauseAfterSeconds)
	{
		if (UAnimSingleNodeInstance* PausedNode = Mesh->GetSingleNodeInstance())
		{
			// Elapsed wall time equals source time only for a forward clip starting at
			// zero with play rate one. Preserve the actual evaluated source position so
			// reverse playback can pause near frame zero without jumping back to the
			// numerical elapsed-time value near the end of the clip.
			const float HoldTime = PlaybackPositionSeconds;
			PausedNode->SetPosition(HoldTime, false);
			PausedNode->SetPlaying(false);
			Mesh->TickAnimation(0.0f, false);
			Mesh->RefreshBoneTransforms();
			bPausedAtEnd = true;
			Status.State = EAnimActionState::Paused;
			Status.PlaybackPositionSeconds = HoldTime;
			Status.ActionElapsedSeconds = CurrentActionElapsed;
			Status.RepeatsRemaining = 0;
			return;
		}
	}
	if (CurrentCountRemaining == -1)
	{
		return;
	}

	// Detect the active -> inactive transition = sequence finished playing.
	if (bWasActive && !IsActive)
	{
		UE_LOG(LogTemp, Log, TEXT("[SimAnim] tick: sequence finished, advancing"));
		AdvanceAndPlayNext();
		return;
	}
	bWasActive = IsActive;
}

FVector UAnimActionComponent::GetTrackedRootLocation(const FName BoneName) const
{
	AActor* Actor = GetOwnerActor();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Mesh || !Mesh->GetSkeletalMeshAsset())
	{
		return Actor ? Actor->GetActorLocation() : FVector::ZeroVector;
	}
	const int32 BoneIndex = Mesh->GetBoneIndex(BoneName);
	if (BoneIndex != INDEX_NONE
		&& Mesh->GetComponentSpaceTransforms().IsValidIndex(BoneIndex))
	{
		return Mesh->GetBoneLocation(BoneName, EBoneSpaces::ComponentSpace);
	}
	return Actor ? Actor->GetActorLocation() : FVector::ZeroVector;
}

void UAnimActionComponent::UpdateRootRotationTracking()
{
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Mesh)
	{
		return;
	}
	const TArray<FTransform>& Transforms = Mesh->GetComponentSpaceTransforms();
	for (const FName BoneName : MotionRootCandidates)
	{
		const int32 BoneIndex = Mesh->GetBoneIndex(BoneName);
		if (!Transforms.IsValidIndex(BoneIndex))
		{
			continue;
		}
		const FTransform& Transform = Transforms[BoneIndex];
		if (!CurrentActionRootLocations.Contains(BoneName))
		{
			CurrentActionRootLocations.Add(BoneName, Transform.GetLocation());
		}
		if (!CurrentActionStartRootRotations.Contains(BoneName))
		{
			CurrentActionStartRootRotations.Add(BoneName, Transform.GetRotation());
		}
		if (!CurrentActionLatestRootRotations.Contains(BoneName))
		{
			CurrentActionLatestRootRotations.Add(BoneName, Transform.GetRotation());
		}
	}
}

bool UAnimActionComponent::ApplyExtractedRootMotionContribution(const float PlaybackPositionSeconds)
{
	if (CurrentRootMode != EAnimRootMotionMode::Continue || !PlayingSequence)
	{
		return false;
	}
	AActor* Actor = GetOwnerActor();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Actor || !Mesh)
	{
		return false;
	}
	if (FMath::IsNearlyEqual(PlaybackPositionSeconds, PreviousPlaybackPositionSeconds))
	{
		return false;
	}
	if (!AuthoredRootBoneName.IsNone())
	{
		const bool bApplied = ApplyAuthoredRootTrackContribution(PlaybackPositionSeconds);
		PreviousPlaybackPositionSeconds = PlaybackPositionSeconds;
		return bApplied;
	}
	const FAnimExtractContext Context(PlaybackPositionSeconds, true);
	FTransform LocalDelta = FTransform::Identity;
	const UAnimSingleNodeInstance* SingleNode = Mesh->GetSingleNodeInstance();
	const bool bForwardPlayback = !SingleNode || SingleNode->GetPlayRate() >= 0.0f;
	const bool bWrapped = bCurrentPlaybackLoops
		&& (bForwardPlayback
			? PlaybackPositionSeconds + KINDA_SMALL_NUMBER < PreviousPlaybackPositionSeconds
			: PlaybackPositionSeconds > PreviousPlaybackPositionSeconds + KINDA_SMALL_NUMBER);
	if (!bWrapped)
	{
		LocalDelta = PlayingSequence->ExtractRootMotionFromRange(
			PreviousPlaybackPositionSeconds, PlaybackPositionSeconds, Context);
	}
	else if (bForwardPlayback)
	{
		// Forced-duration and infinite actions may wrap. Preserve both pieces of
		// the authored root transform instead of treating the wrap as a reset.
		LocalDelta = PlayingSequence->ExtractRootMotionFromRange(
			PreviousPlaybackPositionSeconds, PlayingSequence->GetPlayLength(), Context);
		LocalDelta.Accumulate(PlayingSequence->ExtractRootMotionFromRange(
			CurrentLoopStartPositionSeconds, PlaybackPositionSeconds, Context));
	}
	else
	{
		LocalDelta = PlayingSequence->ExtractRootMotionFromRange(
			PreviousPlaybackPositionSeconds, CurrentLoopStartPositionSeconds, Context);
		LocalDelta.Accumulate(PlayingSequence->ExtractRootMotionFromRange(
			PlayingSequence->GetPlayLength(), PlaybackPositionSeconds, Context));
	}
	const FTransform WorldDelta = Mesh->ConvertLocalRootMotionToWorld(LocalDelta);
	const float DeltaYaw = WorldDelta.GetRotation().Rotator().Yaw;
	const bool bHasTranslation = !WorldDelta.GetTranslation().IsNearlyZero(0.1f);
	const bool bHasYaw = !FMath::IsNearlyZero(DeltaYaw, 0.01f);
	if (bHasTranslation || bHasYaw)
	{
		const FVector NewLocation = Actor->GetActorLocation() + WorldDelta.GetTranslation();
		const FQuat YawDelta(FVector::UpVector, FMath::DegreesToRadians(DeltaYaw));
		Actor->SetActorLocationAndRotation(
			NewLocation, (YawDelta * Actor->GetActorQuat()).Rotator(), false, nullptr,
			ETeleportType::TeleportPhysics);
		PreviousPlaybackPositionSeconds = PlaybackPositionSeconds;
		return true;
	}

	// A stationary structural root can have animated descendants carrying the trajectory.
	const bool bApplied = ApplyAuthoredRootTrackContribution(PlaybackPositionSeconds);
	PreviousPlaybackPositionSeconds = PlaybackPositionSeconds;
	return bApplied;
}

bool UAnimActionComponent::ApplyAuthoredRootTrackContribution(const float PlaybackPositionSeconds)
{
	AActor* Actor = GetOwnerActor();
	USkeletalMeshComponent* Mesh = GetMesh();
	USkeleton* Skeleton = PlayingSequence ? PlayingSequence->GetSkeleton() : nullptr;
	if (!Actor || !Mesh || !PlayingSequence || !Skeleton)
	{
		return false;
	}
	const UAnimInstance* Instance = Mesh->GetAnimInstance();
	if (!Instance || !Instance->GetRequiredBones().IsValid())
	{
		return false;
	}
	const FBoneContainer& Bones = Instance->GetRequiredBones();
	auto SampleBone = [&](const FName BoneName, const float Time, FTransform& OutTransform)
	{
		const int32 MeshIndex = Mesh->GetBoneIndex(BoneName);
		if (MeshIndex == INDEX_NONE)
		{
			return false;
		}
		const FCompactPoseBoneIndex Bone = Bones.MakeCompactPoseIndex(FMeshPoseBoneIndex(MeshIndex));
		if (Bone == INDEX_NONE) return false;
		// Sample the pose on the playing mesh so retargeting, root locking and
		// reference transforms for unkeyed ancestors match UE's animation evaluator.
		FMemMark Mark(FMemStack::Get());
		FPoseContext Sample(Bones);
		Sample.ResetToRefPose();
		FAnimationPoseData PoseData(Sample);
		PlayingSequence->GetAnimationPose(PoseData, FAnimExtractContext(Time, false));
		OutTransform = Sample.Pose[Bone];
		FVector Position = OutTransform.GetTranslation();
		for (auto Parent = Bones.GetParentBoneIndex(Bone); Parent != INDEX_NONE; Parent = Bones.GetParentBoneIndex(Parent))
		{
			Position = Sample.Pose[Parent].TransformPosition(Position);
		}
		OutTransform.SetTranslation(Position);
		return true;
	};

	if (AuthoredRootBoneName.IsNone())
	{
		float BestScore = 0.0f;
		const float BaselineTime = FMath::Clamp(
			PreviousPlaybackPositionSeconds, 0.0f, PlayingSequence->GetPlayLength());
		const UAnimSingleNodeInstance* PlaybackNode = Mesh->GetSingleNodeInstance();
		const bool bScanningForward = !PlaybackNode || PlaybackNode->GetPlayRate() >= 0.0f;
		const float ScanStartTime = bScanningForward
			? (bCurrentPlaybackLoops ? CurrentLoopStartPositionSeconds : BaselineTime)
			: (bCurrentPlaybackLoops ? CurrentLoopStartPositionSeconds : 0.0f);
		for (const FName Candidate : MotionRootCandidates)
		{
			FTransform BaselineTransform;
			FTransform StartTransform;
			FTransform EndTransform;
			if (!SampleBone(Candidate, BaselineTime, BaselineTransform)
				|| !SampleBone(Candidate, ScanStartTime, StartTransform)
				|| !SampleBone(Candidate, PlayingSequence->GetPlayLength(), EndTransform))
			{
				continue;
			}
			const FTransform Delta = EndTransform.GetRelativeTransform(StartTransform);
			// A valid root track can travel away from its start and return to the
			// same transform (push/pull and many interactions do exactly that).
			// Endpoint-only scoring classified those clips as stationary. Measure
			// the complete horizontal path while keeping the scan bounded.
			float HorizontalPath = 0.0f;
			FTransform PreviousSample = StartTransform;
			const int32 SampleCount = FMath::Clamp(
				PlayingSequence->GetNumberOfSampledKeys(), 2, 120);
			for (int32 SampleIndex = 1; SampleIndex < SampleCount; ++SampleIndex)
			{
				const float Alpha = static_cast<float>(SampleIndex)
					/ static_cast<float>(SampleCount - 1);
				const float SampleTime = FMath::Lerp(
					ScanStartTime, PlayingSequence->GetPlayLength(), Alpha);
				FTransform SampleTransform;
				if (!SampleBone(Candidate, SampleTime, SampleTransform))
				{
					continue;
				}
				const FVector SampleStep =
					SampleTransform.GetTranslation() - PreviousSample.GetTranslation();
				HorizontalPath += FVector2D(SampleStep.X, SampleStep.Y).Size();
				PreviousSample = SampleTransform;
			}
			const float Score = HorizontalPath
				+ FMath::RadiansToDegrees(Delta.GetRotation().GetAngle());
			if (Score > BestScore)
			{
				BestScore = Score;
				AuthoredRootBoneName = Candidate;
				PreviousAuthoredRootTransform = BaselineTransform;
				bHasPreviousAuthoredRootTransform = true;
				FVector TurnAxis = FVector::UpVector;
				float TurnAngle = 0.0f;
				Delta.GetRotation().ToAxisAndAngle(TurnAxis, TurnAngle);
				TurnAngle = FMath::UnwindRadians(TurnAngle);
				bAuthoredRootHasSemanticTurn =
					FMath::Abs(FMath::RadiansToDegrees(TurnAngle)) > 10.0f;
				if (bAuthoredRootHasSemanticTurn && !TurnAxis.IsNearlyZero())
				{
					const FVector AbsAxis = TurnAxis.GetAbs();
					AuthoredRootTurnAxis = AbsAxis.X >= AbsAxis.Y && AbsAxis.X >= AbsAxis.Z
						? FVector::XAxisVector
						: AbsAxis.Y >= AbsAxis.Z ? FVector::YAxisVector : FVector::ZAxisVector;
				}
			}
		}
		if (AuthoredRootBoneName.IsNone())
		{
			return false;
		}
		UE_LOG(LogTemp, Log, TEXT("[SimAnim] authored root track fallback bone=%s turn=%d axis=(%.3f, %.3f, %.3f)"),
			*AuthoredRootBoneName.ToString(), (int)bAuthoredRootHasSemanticTurn,
			AuthoredRootTurnAxis.X, AuthoredRootTurnAxis.Y, AuthoredRootTurnAxis.Z);
	}

	FTransform CurrentTransform;
	if (!SampleBone(AuthoredRootBoneName, PlaybackPositionSeconds, CurrentTransform))
	{
		return false;
	}
	if (!bHasPreviousAuthoredRootTransform)
	{
		PreviousAuthoredRootTransform = CurrentTransform;
		bHasPreviousAuthoredRootTransform = true;
		return false;
	}
	FTransform LocalDelta = CurrentTransform.GetRelativeTransform(
		PreviousAuthoredRootTransform);
	FVector LocalTranslationDelta =
		CurrentTransform.GetTranslation() - PreviousAuthoredRootTransform.GetTranslation();
	auto ExtractSemanticYawDegrees = [&](const FQuat& Rotation)
	{
		if (!bAuthoredRootHasSemanticTurn)
		{
			return 0.0f;
		}
		FQuat Swing;
		FQuat Twist;
		Rotation.ToSwingTwist(AuthoredRootTurnAxis, Swing, Twist);
		FVector TwistAxis = AuthoredRootTurnAxis;
		float TwistAngle = 0.0f;
		Twist.ToAxisAndAngle(TwistAxis, TwistAngle);
		TwistAngle = FMath::UnwindRadians(TwistAngle);
		if (FVector::DotProduct(TwistAxis, AuthoredRootTurnAxis) < 0.0f)
		{
			TwistAngle = -TwistAngle;
		}
		return FMath::RadiansToDegrees(TwistAngle);
	};
	auto TranslationToWorld = [&](const FVector& Delta, const FQuat& Frame)
	{
		FVector WorldDelta = Frame.RotateVector(Delta * AuthoredRootComponentScale);
		WorldDelta.Z = 0.f;
		return WorldDelta;
	};
	FVector Translation = TranslationToWorld(
		LocalTranslationDelta, AuthoredRootTranslationToWorldRotation);
	const UAnimSingleNodeInstance* SingleNode = Mesh->GetSingleNodeInstance();
	const bool bForwardPlayback = !SingleNode || SingleNode->GetPlayRate() >= 0.0f;
	const bool bWrapped = bCurrentPlaybackLoops
		&& (bForwardPlayback
			? PlaybackPositionSeconds + KINDA_SMALL_NUMBER < PreviousPlaybackPositionSeconds
			: PlaybackPositionSeconds > PreviousPlaybackPositionSeconds + KINDA_SMALL_NUMBER);
	if (bWrapped)
	{
		FTransform LoopStartTransform;
		FTransform LoopEndTransform;
		if (SampleBone(AuthoredRootBoneName, CurrentLoopStartPositionSeconds, LoopStartTransform)
			&& SampleBone(AuthoredRootBoneName, PlayingSequence->GetPlayLength(), LoopEndTransform))
		{
			const FQuat CycleRotation = LoopEndTransform.GetRelativeTransform(
				LoopStartTransform).GetRotation();
			const float CycleYaw = ExtractSemanticYawDegrees(CycleRotation);
			const FQuat WorldCycleYaw(
				FVector::UpVector, FMath::DegreesToRadians(CycleYaw));
			if (bForwardPlayback)
			{
				LocalDelta = LoopEndTransform.GetRelativeTransform(
					PreviousAuthoredRootTransform);
				LocalDelta.Accumulate(CurrentTransform.GetRelativeTransform(
					LoopStartTransform));
				const FVector Tail = LoopEndTransform.GetTranslation()
					- PreviousAuthoredRootTransform.GetTranslation();
				const FVector Head = CurrentTransform.GetTranslation()
					- LoopStartTransform.GetTranslation();
				const FQuat NextCycleFrame =
					WorldCycleYaw * AuthoredRootTranslationToWorldRotation;
				Translation = TranslationToWorld(
					Tail, AuthoredRootTranslationToWorldRotation)
					+ TranslationToWorld(Head, NextCycleFrame);
				AuthoredRootTranslationToWorldRotation = NextCycleFrame;
			}
			else
			{
				LocalDelta = LoopStartTransform.GetRelativeTransform(
					PreviousAuthoredRootTransform);
				LocalDelta.Accumulate(CurrentTransform.GetRelativeTransform(
					LoopEndTransform));
				const FVector Tail = LoopStartTransform.GetTranslation()
					- PreviousAuthoredRootTransform.GetTranslation();
				const FVector Head = CurrentTransform.GetTranslation()
					- LoopEndTransform.GetTranslation();
				const FQuat PreviousCycleFrame =
					WorldCycleYaw.Inverse() * AuthoredRootTranslationToWorldRotation;
				Translation = TranslationToWorld(
					Tail, AuthoredRootTranslationToWorldRotation)
					+ TranslationToWorld(Head, PreviousCycleFrame);
				AuthoredRootTranslationToWorldRotation = PreviousCycleFrame;
			}
			UE_LOG(LogTemp, Verbose,
				TEXT("[SimAnim] authored root loop wrap bone=%s direction=%s previous=%.4f current=%.4f"),
				*AuthoredRootBoneName.ToString(),
				bForwardPlayback ? TEXT("forward") : TEXT("reverse"),
				PreviousPlaybackPositionSeconds, PlaybackPositionSeconds);
		}
	}
	const FQuat LocalRotationDelta = LocalDelta.GetRotation();
	PreviousAuthoredRootTransform = CurrentTransform;
	const float DeltaYaw = ExtractSemanticYawDegrees(LocalRotationDelta);
	if (Translation.IsNearlyZero(KINDA_SMALL_NUMBER) && FMath::IsNearlyZero(DeltaYaw, KINDA_SMALL_NUMBER))
	{
		return false;
	}
	const FVector NewLocation = Actor->GetActorLocation() + Translation;
	const FQuat YawDelta(FVector::UpVector, FMath::DegreesToRadians(DeltaYaw));
	Actor->SetActorLocationAndRotation(
		NewLocation, (YawDelta * Actor->GetActorQuat()).Rotator(), false, nullptr,
		ETeleportType::TeleportPhysics);
	return true;
}

void UAnimActionComponent::ApplyFallbackRootRotationContribution()
{
	AActor* Actor = GetOwnerActor();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Actor || !Mesh || Actor->GetRootComponent() == Mesh || CurrentActionLatestRootRotations.IsEmpty())
	{
		return;
	}

	float BestYawDelta = 0.0f;
	FName BestBone = NAME_None;
	const TArray<FTransform>& Transforms = Mesh->GetComponentSpaceTransforms();
	for (const FName BoneName : MotionRootCandidates)
	{
		const int32 BoneIndex = Mesh->GetBoneIndex(BoneName);
		FQuat* Previous = CurrentActionLatestRootRotations.Find(BoneName);
		if (!Previous || !Transforms.IsValidIndex(BoneIndex))
		{
			continue;
		}
		const FQuat Current = Transforms[BoneIndex].GetRotation();
		const float Delta = FMath::FindDeltaAngleDegrees(
			Previous->Rotator().Yaw, Current.Rotator().Yaw);
		*Previous = Current;
		if (FMath::Abs(Delta) > FMath::Abs(BestYawDelta))
		{
			BestYawDelta = Delta;
			BestBone = BoneName;
		}
	}

	// Pelvis sway is normally well below one degree per frame. A real turn is
	// still gradual, so reject only discontinuities caused by a changed baseline.
	if (BestBone == NAME_None || FMath::Abs(BestYawDelta) < 0.01f
		|| FMath::Abs(BestYawDelta) > 10.0f)
	{
		return;
	}
	// The mesh retains the authored yaw. Handing yaw to Actor must preserve
	// both the mesh heading and position, including accumulated root offsets.
	const FTransform MeshWorld = Mesh->GetComponentTransform();
	Actor->AddActorWorldRotation(FRotator(0.0f, BestYawDelta, 0.0f), false, nullptr,
		ETeleportType::TeleportPhysics);
	Mesh->SetWorldLocationAndRotation(MeshWorld.GetLocation(), MeshWorld.GetRotation(),
		false, nullptr, ETeleportType::TeleportPhysics);
}

void UAnimActionComponent::ApplyRootMotionContribution()
{
	if (CurrentRootMode != EAnimRootMotionMode::Continue)
	{
		return;
	}

	AActor* Actor = GetOwnerActor();
	USkeletalMeshComponent* Mesh = GetMesh();
	if (!Actor || !Mesh)
	{
		return;
	}
	// PlayAnimation() does not evaluate the new clip synchronously during a
	// queue transition. Establish its baseline on the first tick whose component
	// transforms are available, then consume deltas on later ticks.
	if (CurrentActionRootLocations.IsEmpty())
	{
		UpdateRootRotationTracking();
		return;
	}
	FVector LocalRootDelta = FVector::ZeroVector;
	for (const FName BoneName : MotionRootCandidates)
	{
		const FVector* PreviousLocation = CurrentActionRootLocations.Find(BoneName);
		if (!PreviousLocation)
		{
			continue;
		}
		const FVector CurrentLocation = GetTrackedRootLocation(BoneName);
		// Apply only the displacement since the previous tick. Comparing against
		// the action-start pose and adding every tick repeatedly re-applied motion.
		const FVector CandidateDelta = CurrentLocation - *PreviousLocation;
		CurrentActionRootLocations[BoneName] = CurrentLocation;
		// Imported clips should move the root only a few centimetres per frame.
		// Reject FBX root resets or changed baselines instead of teleporting the
		// actor and invalidating all subsequent foot-contact traces.
		if (CandidateDelta.SizeSquared() > FMath::Square(25.0f))
		{
			UE_LOG(LogTemp, Warning, TEXT("[SimAnim] rejected root-motion discontinuity bone=%s delta=(%.1f, %.1f, %.1f) cm"),
				*BoneName.ToString(), CandidateDelta.X, CandidateDelta.Y, CandidateDelta.Z);
			continue;
		}
		if (!CandidateDelta.IsNearlyZero(0.1f))
		{
			LocalRootDelta = CandidateDelta;
			break;
		}
	}
	const FVector WorldRootDelta = Mesh->GetComponentTransform().TransformVectorNoScale(LocalRootDelta);
	if (!WorldRootDelta.IsNearlyZero())
	{
		const FVector MeshWorldLocation = Mesh->GetComponentLocation();
		const FVector NewLocation = Actor->GetActorLocation() + WorldRootDelta;
		Actor->SetActorLocation(NewLocation, false, nullptr, ETeleportType::TeleportPhysics);
		// Moving the attached Actor also moves Mesh. Keep the component at its prior
		// world location so the root track contributes visually once while Actor takes
		// ownership of the same displacement for the next clip and attached sensors.
		Mesh->SetWorldLocation(MeshWorldLocation, false, nullptr, ETeleportType::TeleportPhysics);
	}
}

void UAnimActionComponent::ApplyForceOriginIfNeeded(AActor* Actor)
{
	if (!Actor)
	{
		return;
	}
	if (CurrentRootMode == EAnimRootMotionMode::ForceOrigin)
	{
		Actor->SetActorLocation(RootAnchorActorLocation, false, nullptr, ETeleportType::TeleportPhysics);
	}
	else if (CurrentRootMode == EAnimRootMotionMode::Freeze)
	{
		Actor->SetActorLocation(CurrentActionActorLocation, false, nullptr, ETeleportType::TeleportPhysics);
	}
}
