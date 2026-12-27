#include "HumanoidLocomotionLibrary.h"
#include "AnimNode_EgoHandContact.h"
#include "AnimNode_EgoTerrainFeet.h"
#include "EgoLegIK.h"
#include "HumanoidNavigationLibrary.h"
#include "HumanoidPathMovement.h"
#include "EgoStairPolicy.h"
#include "TimerManager.h"
#include "TwoBoneIK.h"
#include "NavigationData.h"
#include "NavigationSystem.h"
#include "NavMesh/RecastNavMesh.h"
#include "EngineUtils.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonSerializer.h"
#include "EgoLocomotionCatalog.h"
#include "EgoTerrainProfile.h"
#include "AIController.h"
#include "AlphaBlend.h"
#include "Animation/AnimClassInterface.h"
#include "Animation/AnimInstance.h"
#include "Animation/AnimSequence.h"
#include "Animation/Skeleton.h"
#include "Animation/TrajectoryTypes.h"
#include "Components/CapsuleComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "DrawDebugHelpers.h"
#include "Engine/SkeletalMesh.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "Navigation/PathFollowingComponent.h"
#include "NavigationPath.h"
#include "PoseSearch/AnimNode_MotionMatching.h"
#include "PoseSearch/AnimNode_PoseSearchHistoryCollector.h"
#include "PoseSearch/PoseSearchDatabase.h"
#include "UObject/UnrealType.h"

namespace
{
template<class T> T* AnimNode(UAnimInstance* Anim)
{
    const IAnimClassInterface* Interface = Anim ? IAnimClassInterface::GetFromClass(Anim->GetClass()) : nullptr;
    if (Interface) for (const FStructProperty* Property : Interface->GetAnimNodeProperties())
        if (Property && Property->Struct == T::StaticStruct()) return Property->ContainerPtrToValuePtr<T>(Anim);
    return nullptr;
}
void MatchingFloat(FAnimNode_MotionMatching* Node, const TCHAR* Name, float Value)
{
    if (FFloatProperty* Property = FindFProperty<FFloatProperty>(FAnimNode_MotionMatching::StaticStruct(), Name))
        Property->SetPropertyValue_InContainer(Node, Value);
}
FHumanoidLocomotionStatus Failure(const FString& Error)
{
    FHumanoidLocomotionStatus Result; Result.Error = Error; Result.Stage = TEXT("Failed"); return Result;
}

UHumanoidLocomotionComponent* FindOrCreateLocomotionComponent(ACharacter* Character)
{
    auto* Component = Character->FindComponentByClass<UHumanoidLocomotionComponent>();
    if (!Component)
    {
        Component = NewObject<UHumanoidLocomotionComponent>(Character);
        Character->AddInstanceComponent(Component);
        Component->RegisterComponent();
    }
    return Component;
}

bool ResolveLocomotionRig(const UEgoLocomotionCatalog& Catalog, const USkeletalMeshComponent& Mesh,
    UClass*& AnimationClass, UPoseSearchDatabase*& Stairs, FString& Error)
{
    if (!Catalog.ResolveRig(AnimationClass, Stairs, Error)) return false;
    const IAnimClassInterface* Interface = IAnimClassInterface::GetFromClass(AnimationClass);
    const USkeleton* Skeleton = Interface ? Interface->GetTargetSkeleton() : nullptr;
    const USkeletalMesh* Asset = Mesh.GetSkeletalMeshAsset();
    if (!Skeleton || !Asset || !Skeleton->IsCompatibleMesh(Asset, true))
    {
        Error = FString::Printf(TEXT("Locomotion catalog %s uses an animation blueprint incompatible with %s"),
            *Catalog.GetPathName(), *GetPathNameSafe(Asset));
        return false;
    }
    const FEgoStairSkeleton& Rig = Catalog.StairSkeleton;
    if (!FMath::IsFinite(Rig.SoleDepthCm) || Rig.SoleDepthCm < 0.f ||
        !FMath::IsFinite(Rig.ForefootExtensionCm) || Rig.ForefootExtensionCm < 0.f)
    {
        Error = FString::Printf(TEXT("Locomotion catalog %s has invalid sole dimensions"), *Catalog.GetPathName());
        return false;
    }
    for (FName Bone : {Rig.Pelvis, Rig.Left.Hip, Rig.Left.Knee, Rig.Left.Ankle, Rig.Left.Toe,
        Rig.Right.Hip, Rig.Right.Knee, Rig.Right.Ankle, Rig.Right.Toe})
    {
        if (Bone.IsNone() || Mesh.GetBoneIndex(Bone) == INDEX_NONE)
        {
            Error = FString::Printf(TEXT("Locomotion catalog %s has an unresolved terrain bone %s on %s"),
                *Catalog.GetPathName(), *Bone.ToString(), *Asset->GetPathName());
            return false;
        }
    }
    return true;
}
}

const FEgoStairSkeleton& UHumanoidLocomotionComponent::GetStairSkeleton() const
{
    static const FEgoStairSkeleton Legacy;
    return ActionCatalog ? ActionCatalog->StairSkeleton : Legacy;
}

bool UHumanoidLocomotionComponent::IsStairSequence(const UAnimSequence* Sequence) const
{
    if (!StairDatabase || !Sequence) return false;
    for (int32 Index = 0; Index < StairDatabase->GetNumAnimationAssets(); ++Index)
        if (StairDatabase->GetAnimationAsset(Index) == Sequence) return true;
    return false;
}

UHumanoidLocomotionComponent::UHumanoidLocomotionComponent()
{
    PrimaryComponentTick.bCanEverTick = true;
    PrimaryComponentTick.bStartWithTickEnabled = false;
    PrimaryComponentTick.TickGroup = TG_PrePhysics;
}

void UHumanoidLocomotionComponent::BeginPlay()
{
    Super::BeginPlay();
    if (AutoStart) GetWorld()->GetTimerManager().SetTimerForNextTick(FTimerDelegate::CreateWeakLambda(this, [this]() {
        if (Status.Enabled) return; // An explicit caller already chose a speed.
        FString Error;
        if (!Enable(120.f, false, Error)) { Status.Error = Error; UE_LOG(LogTemp, Error, TEXT("Default locomotion: %s"), *Error); }
    }));
}

bool UHumanoidLocomotionComponent::Enable(float Speed, bool bDrawDebug, FString& Error)
{
    ACharacter* Character = Cast<ACharacter>(GetOwner());
    if (!Character || !Character->GetMesh() || !FMath::IsFinite(Speed) || Speed <= 0)
    { Error = TEXT("Requires an ACharacter with a mesh and positive finite speed"); return false; }
    if (Status.Enabled) { Status.RequestedSpeed = Speed; DebugDraw = bDrawDebug; return true; }
    USkeletalMeshComponent* Mesh = Character->GetMesh();
    if (Mesh->GetAnimationMode() != EAnimationMode::AnimationBlueprint)
    { Error = TEXT("Automatic locomotion requires AnimationBlueprint mode; stop forced animation first"); return false; }
    ActionCatalog = LocomotionCatalog.IsNull() ? UEgoLocomotionCatalog::LoadDefault() : LocomotionCatalog.LoadSynchronous();
    if (!ActionCatalog)
    { Error = TEXT("Locomotion catalog is missing; configure the component or run EgoLocomotionSetup -InstallGroundActions"); return false; }
    UClass* AutoClass = nullptr;
    UPoseSearchDatabase* Stairs = nullptr;
    if (!ActionCatalog->Validate(Error) || !ResolveLocomotionRig(*ActionCatalog, *Mesh, AutoClass, Stairs, Error)) return false;
    StairDatabase = Stairs;
    GroundAction = ActionCatalog->Select(Speed, INDEX_NONE);
    GroundDatabase = ActionCatalog->GroundActions[GroundAction].Database;
    GroundActionTime = 0;
    TurnAction = INDEX_NONE;
    TurnCooldown = 0;
    OriginalAnimClass = Mesh->GetAnimClass();
    OriginalSpeed = Character->GetCharacterMovement()->MaxWalkSpeed;
    Mesh->SetAnimInstanceClass(AutoClass);
    if (!AnimNode<FAnimNode_MotionMatching>(Mesh->GetAnimInstance()))
    { Mesh->SetAnimInstanceClass(OriginalAnimClass); Error = TEXT("Automatic AnimBP has no Motion Matching node"); return false; }
    OriginalMeshRelativeLocation.Reset();
    if (!ActionCatalog->IdleSolePoints.IsEmpty())
    {
        const auto* Capsule = Character->GetCapsuleComponent();
        const double FloorZ = Capsule->GetComponentLocation().Z - Capsule->GetScaledCapsuleHalfHeight();
        const FTransform MeshWorld = Mesh->GetComponentTransform();
        double SoleZ = TNumericLimits<double>::Max();
        for (const FVector& Point : ActionCatalog->IdleSolePoints)
            SoleZ = FMath::Min(SoleZ, MeshWorld.TransformPosition(Point).Z);
        OriginalMeshRelativeLocation = Mesh->GetRelativeLocation();
        Mesh->AddWorldOffset(FVector(0, 0, FloorZ - SoleZ), false, nullptr, ETeleportType::TeleportPhysics);
    }
    // Contacts and captured joints must stay current when UE is occluded or
    // cameras do not see the character. Restore the manual setting on Disable.
    OriginalVisibilityTickOption = static_cast<uint8>(Mesh->VisibilityBasedAnimTickOption);
    Mesh->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
    Status = FHumanoidLocomotionStatus();
    Status.Enabled = true;
    Status.RequestedSpeed = Speed;
    Status.Stage = TEXT("Walking");
    Status.Action = ActionCatalog->GroundActions[GroundAction].Name;
    DebugDraw = bDrawDebug;
    ModeTime = ConfirmTime = FlatTime = 0;
    ExitingStairs = false;
    CandidateMode = 0;
    auto* Matching = AnimNode<FAnimNode_MotionMatching>(Mesh->GetAnimInstance());
    MatchingFloat(Matching, TEXT("BlendTime"), TransitionDuration);
    if (FEnumProperty* Property = FindFProperty<FEnumProperty>(FAnimNode_MotionMatching::StaticStruct(), TEXT("BlendOption")))
        Property->GetUnderlyingProperty()->SetIntPropertyValue(Property->ContainerPtrToValuePtr<void>(Matching),
            static_cast<int64>(EAlphaBlendOption::Cubic));
    LastLocation = Character->GetActorLocation();
    Character->GetCharacterMovement()->PrimaryComponentTick.AddPrerequisite(this, PrimaryComponentTick);
    Mesh->PrimaryComponentTick.AddPrerequisite(this, PrimaryComponentTick);
    SetComponentTickEnabled(true);
    if (!SetMode(0, Error)) { Disable(); return false; }
    SetIdle(Character->GetVelocity().Size2D() <= 2.f);
    return true;
}

void UHumanoidLocomotionComponent::SetPathFacing(bool bActive)
{
    if (bActive == bOwnsPathFacing) return;
    ACharacter* Character = CastChecked<ACharacter>(GetOwner());
    UCharacterMovementComponent* Movement = Character->GetCharacterMovement();
    if (bActive)
    {
        bSavedControllerYaw = Character->bUseControllerRotationYaw;
        bSavedControllerDesiredRotation = Movement->bUseControllerDesiredRotation;
        bSavedOrientToMovement = Movement->bOrientRotationToMovement;
        SavedPathRotationRate = Movement->RotationRate;
        // AI focus can change by a full corner in one tick. Only movement or
        // the active turn clip should rotate the capsule while following a path.
        HumanoidPathMovement::ConfigureFacing(*Character);
        Movement->bUseControllerDesiredRotation = false;
    }
    else
    {
        Movement->bOrientRotationToMovement = bSavedOrientToMovement;
        Movement->bUseControllerDesiredRotation = bSavedControllerDesiredRotation;
        Movement->RotationRate = SavedPathRotationRate;
        Character->bUseControllerRotationYaw = bSavedControllerYaw;
    }
    bOwnsPathFacing = bActive;
}

void UHumanoidLocomotionComponent::Disable()
{
    if (DropActive) { DropDisablePending = true; return; }
    if (VaultActive) { VaultDisablePending = true; return; }
    RestoreDropBounds();
    ACharacter* Character = Cast<ACharacter>(GetOwner());
    if (Status.Enabled && Character && Character->GetMesh())
    {
        FinishObstacleJump(true);
        FinishRequestedAction();
        ClearCrossStep();
        FinishTurn(true);
        TurnSequence = nullptr;
        SetPathFacing(false);
        FString Error;
        EgoLocomotion::SetMode(Character, 0, Error);
        Character->GetCharacterMovement()->PrimaryComponentTick.RemovePrerequisite(this, PrimaryComponentTick);
        Character->GetMesh()->PrimaryComponentTick.RemovePrerequisite(this, PrimaryComponentTick);
        Character->GetMesh()->SetAnimInstanceClass(OriginalAnimClass);
        if (OriginalMeshRelativeLocation)
            Character->GetMesh()->SetRelativeLocation(OriginalMeshRelativeLocation.GetValue());
        OriginalMeshRelativeLocation.Reset();
        Character->GetMesh()->VisibilityBasedAnimTickOption = static_cast<EVisibilityBasedAnimTickOption>(OriginalVisibilityTickOption);
        Character->GetCharacterMovement()->MaxWalkSpeed = OriginalSpeed;
        // Bind the restored AnimBP as well, so stale absolute goals cannot survive.
        EgoLocomotion::SetMode(Character, 0, Error);
    }
    Status.Enabled = false; Status.Stage = TEXT("Disabled");
    SetComponentTickEnabled(false);
}

void UHumanoidLocomotionComponent::EndPlay(const EEndPlayReason::Type Reason)
{
    FinishDrop(false);
    VaultStarted = false;
    FinishVault(false);
    Disable();
    Super::EndPlay(Reason);
}

bool UHumanoidLocomotionComponent::SetMode(int32 Mode, FString& Error)
{
    ACharacter* Character = CastChecked<ACharacter>(GetOwner());
    // Seed the stair executor at stair speed even when entering directly from fast walk.
    if (Mode == 1)
        Character->GetCharacterMovement()->MaxWalkSpeed = FMath::Min(55.f, Status.RequestedSpeed);
    // The outgoing animator still reads the previous pose and goals until the
    // incoming database is sampled. Keep their coordinate space at both ends.
    const bool bKeepGroundGoals = (Mode == 1 && Status.Mode == 0) || (Mode == 0 && ExitingStairs);
    if (!EgoLocomotion::SetMode(Character, Mode, Error, bKeepGroundGoals)) return false;
    FAnimNode_MotionMatching* MM = AnimNode<FAnimNode_MotionMatching>(Character->GetMesh()->GetAnimInstance());
    if (!MM) { Error = TEXT("Motion Matching node unavailable"); return false; }
    // Keep the currently selected ground family; IK mode is independent of gait.
    // The exit blend already selected and phase-aligned the ground player.
    // Retain that continuing pose when releasing the last stair constraints.
    if (Mode != 0 || !ExitingStairs)
    {
        MatchingFloat(MM, TEXT("BlendTime"), Mode == 1 ? ActionCatalog->StairEntryBlendSeconds : TransitionDuration);
        MM->SetDatabaseToSearch(Mode == 1 ? StairDatabase : GroundDatabase,
            EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
        MatchingFloat(MM, TEXT("SearchThrottleTime"), 0.f);
    }
    if (Mode != Status.Mode) ++Status.ModeChanges;
    Status.Mode = Mode;
    IdleActive = false;
    Status.StairBlend = 0;
    ExitingStairs = false;
    ModeTime = 0;
    return true;
}

void UHumanoidLocomotionComponent::SetIdle(bool Idle)
{
    if (IdleActive == Idle || !ActionCatalog || !ActionCatalog->IdleDatabase) return;
    auto* Character = CastChecked<ACharacter>(GetOwner());
    auto* MM = AnimNode<FAnimNode_MotionMatching>(Character->GetMesh()->GetAnimInstance());
    if (!MM) return;
    IdleActive = Idle;
    MM->SetDatabaseToSearch(Idle ? ActionCatalog->IdleDatabase : GroundDatabase,
        EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
    MatchingFloat(MM, TEXT("SearchThrottleTime"), 0.f);
    MatchingFloat(MM, TEXT("BlendTime"), TransitionDuration);
    MatchingFloat(MM, TEXT("PlayRateMultiplier"), 1.f);
    ++Status.ActionChanges;
}

void UHumanoidLocomotionComponent::FinishTurn(bool ResumePath)
{
    if (TurnAction == INDEX_NONE) return;
    ACharacter* Character = CastChecked<ACharacter>(GetOwner());
    auto* Movement = Character->GetCharacterMovement();
    Movement->bOrientRotationToMovement = TurnOriginalOrient;
    auto* Controller = Cast<AAIController>(Character->GetController());
    auto* Following = Controller ? Controller->GetPathFollowingComponent() : nullptr;
    if (ResumePath && Following && Following->GetCurrentRequestId().GetID() == TurnRequestID &&
        Following->GetStatus() == EPathFollowingStatus::Paused) Following->ResumeMove();
    GroundAction = ActionCatalog->Select(Status.RequestedSpeed, GroundAction);
    GroundDatabase = ActionCatalog->GroundActions[GroundAction].Database;
    Character->GetMesh()->HandleExistingParallelEvaluationTask(true, true);
    if (auto* Graph = AnimNode<FAnimNode_EgoTerrainFeet>(Character->GetMesh()->GetAnimInstance()))
        Graph->QueueTurn(nullptr, nullptr, 0.f);
    if (auto* MM = AnimNode<FAnimNode_MotionMatching>(Character->GetMesh()->GetAnimInstance()))
    {
        MM->SetDatabaseToSearch(Status.Mode == 1 ? StairDatabase.Get() : GroundDatabase.Get(), EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
        MatchingFloat(MM, TEXT("BlendTime"), TransitionDuration);
        MatchingFloat(MM, TEXT("SearchThrottleTime"), 0.f);
        MatchingFloat(MM, TEXT("PlayRateMultiplier"), 1.f);
    }
    TurnAction = INDEX_NONE;
    TurnCatalog = nullptr;
    // The requested gait database takes over on the next animation update.
    // Keep the outgoing sequence identifiable until that player changes.
    TurnPlaybackStarted = false;
    TurnCooldown = .5f;
    GroundActionTime = 0;
    ++Status.ActionChanges;
}

float UHumanoidLocomotionComponent::TurnFacing(float Phase) const
{
    return TurnAction == INDEX_NONE ? GetOwner()->GetActorRotation().Yaw :
        TurnStartYaw + TurnTargetYaw * FMath::Max(0.f, TurnCatalog->TurnActions[TurnAction].EvaluateProgress(Phase) - TurnEntryProgress);
}

bool UHumanoidLocomotionComponent::UpdateTurn(float Dt, bool CanStart)
{
    ACharacter* Character = CastChecked<ACharacter>(GetOwner());
    auto* Movement = Character->GetCharacterMovement();
    auto* Controller = Cast<AAIController>(Character->GetController());
    auto* Following = Controller ? Controller->GetPathFollowingComponent() : nullptr;
    UAnimInstance* Anim = Character->GetMesh()->GetAnimInstance();
    auto* MM = AnimNode<FAnimNode_MotionMatching>(Anim);
    auto* Graph = AnimNode<FAnimNode_EgoTerrainFeet>(Anim);
    if (TurnAction == INDEX_NONE)
    {
        if (!CanStart || !Following || Following->GetStatus() != EPathFollowingStatus::Moving ||
            (TurnCooldown > 0 && Following->GetCurrentRequestId().GetID() == TurnRequestID) ||
            !Movement->IsMovingOnGround()) return false;
        const FVector Direction = (PathPoint(35.f) - Character->GetActorLocation()).GetSafeNormal2D();
        if (Direction.IsNearlyZero()) return false;
        const float Delta = FMath::FindDeltaAngleDegrees(Character->GetActorRotation().Yaw, Direction.Rotation().Yaw);
        if (FMath::Abs(Delta) < ActionCatalog->TurnEnterAngle) return false;
        if (Status.Mode == 1 && (Status.StairBlend < .999f || !EgoLocomotion::CanTurnOnStairs(Character))) return false;
        // Check the local footprint on a landing. During a stair turn the
        // stair executor owns the support-foot plan.
        if (!Movement->CurrentFloor.IsWalkableFloor()) return false;
        const FHitResult& Floor = Movement->CurrentFloor.HitResult;
        FCollisionQueryParams TurnParams(SCENE_QUERY_STAT(EgoTurnFootprint), false, Character);
        const float Radius = FMath::Max(60.f, Character->GetCapsuleComponent()->GetScaledCapsuleRadius());
        for (int32 I = 0; Status.Mode == 0 && I < 8; ++I)
        {
            const float Angle = 2.f * PI * I / 8.f;
            FVector Point = Character->GetActorLocation() + FVector(FMath::Cos(Angle), FMath::Sin(Angle), 0) * Radius;
            Point.Z = Floor.ImpactPoint.Z;
            FHitResult Hit;
            if (!GetWorld()->LineTraceSingleByChannel(Hit, Point + FVector(0,0,60), Point - FVector(0,0,60), ECC_Visibility, TurnParams) ||
                Hit.ImpactNormal.Z < Movement->GetWalkableFloorZ() ||
                FVector::DotProduct(Hit.ImpactNormal, Floor.ImpactNormal) < .985f ||
                FMath::Abs(FVector::DotProduct(Hit.ImpactPoint - Floor.ImpactPoint, Floor.ImpactNormal)) > 3.f) return false;
        }
        UEgoLocomotionCatalog* Catalog = ActionCatalog;
        UAnimSequence* Sequence = nullptr;
        const int32 Index = UHumanoidNavigationStateComponent::ResolveTurn(*Character, Catalog, Delta, Sequence);
        if (Index == INDEX_NONE) return false;
        const auto& Source = Catalog->TurnActions[Index];
        const bool bCatalogDatabase = Sequence == Source.Animation && Source.Database;
        if (!Graph && !bCatalogDatabase) return false;
        const FAIRequestID RequestID = Following->GetCurrentRequestId();
        Following->PauseMove(RequestID, EPathFollowingVelocityMode::Reset);
        if (Following->GetStatus() != EPathFollowingStatus::Paused) return false;
        TurnAction = Index;
        TurnCatalog = Catalog;
        TurnSequence = Sequence;
        TurnStartYaw = Character->GetActorRotation().Yaw;
        TurnTargetYaw = Delta;
        TurnEntryProgress = 0.f;
        TurnRequestID = RequestID.GetID();
        TurnOriginalOrient = Movement->bOrientRotationToMovement;
        TurnElapsed = 0;
        // PauseMove resets velocity while retaining the request. StopMovementImmediately
        // would abort that same request and make ResumeMove impossible.
        Movement->bOrientRotationToMovement = false;
        Character->GetMesh()->HandleExistingParallelEvaluationTask(true, true);
        if (Graph)
        {
            // A turn is a complete authored event. An unrestricted pose search
            // can select a pose near the end before the first frame is seen.
            const float ClipYaw = bCatalogDatabase ? 0.f : UHumanoidNavigationStateComponent::TurnSequenceYaw(
                *Character, *Sequence, Character->GetMesh()->GetRelativeRotation());
            Graph->QueueTurn(MM, Sequence, TransitionDuration, ClipYaw);
        }
        else
        {
            MM->SetDatabaseToSearch(Source.Database, EPoseSearchInterruptMode::ForceInterruptAndInvalidateContinuingPose);
            MatchingFloat(MM, TEXT("SearchThrottleTime"), 0.f);
            MatchingFloat(MM, TEXT("BlendTime"), TransitionDuration);
        }
        MatchingFloat(MM, TEXT("PlayRateMultiplier"), 0.f);
        TurnPlaybackStarted = false;
        ++Status.ActionChanges;
        Status.TurnProgress = 0;
        Status.TurnAngle = Delta;
    }
    else if (!Following || Following->GetCurrentRequestId().GetID() != TurnRequestID ||
        Following->GetStatus() != EPathFollowingStatus::Paused)
    {
        // A canceled or replaced navigation request must never resume the old path.
        FinishTurn(false);
        return false;
    }
    const auto& Turn = TurnCatalog->TurnActions[TurnAction];
    TurnElapsed += Dt;
    Character->GetMesh()->HandleExistingParallelEvaluationTask(true, true);
    if (MM->GetAnimAsset() != TurnSequence || (Graph && Graph->HasQueuedTurn()))
    {
        // A pose search or a queued turn first runs in the animation update
        // after this component tick. Hold the heading until that player exists.
        if (!TurnPlaybackStarted && TurnElapsed <= 1.f)
        {
            Status.Stage = TEXT("EnterTurn");
            Status.Action = Turn.Name;
            Status.Animation = GetPathNameSafe(MM->GetAnimAsset());
            Status.AnimationTime = MM->GetAccumulatedTime();
            Status.AppliedSpeed = 0.f;
            LastLocation = Character->GetActorLocation();
            return true;
        }
        Status.Error = TEXT("Turn playback was interrupted");
        FinishTurn(true);
        return false;
    }
    if (!TurnPlaybackStarted)
    {
        // Old graphs without an explicit sequence hook may select a nonzero
        // database phase. Consume just its remaining authored rotation. Never
        // rewind an already displayed pose or apply its skipped yaw at once.
        if (!Graph)
            TurnEntryProgress = Turn.EvaluateProgress(MM->GetAccumulatedTime() / TurnSequence->GetPlayLength());
        TurnPlaybackStarted = true;
        MatchingFloat(MM, TEXT("SearchThrottleTime"), 100000.f);
    }
    const bool Settling = IsTurningOnStairs() && TurnElapsed < .2f;
    MatchingFloat(MM, TEXT("PlayRateMultiplier"), Settling ? 0.f : 1.f);
    const float PlayRate = Settling ? 0.f : TurnSequence->RateScale * Character->GetMesh()->GlobalAnimRateScale;
    const float Duration = TurnSequence->GetPlayLength();
    const float NextTime = FMath::Min(MM->GetAccumulatedTime() + Dt * PlayRate, Duration);
    Status.TurnProgress = FMath::Max(0.f, Turn.EvaluateProgress(NextTime / Duration) - TurnEntryProgress);
    FRotator Rotation = Character->GetActorRotation();
    Rotation.Yaw = TurnStartYaw + TurnTargetYaw * Status.TurnProgress;
    Character->SetActorRotation(Rotation);
    if (NextTime >= Duration)
    {
        FinishTurn(true);
        return false;
    }
    if (auto* History = AnimNode<FAnimNode_PoseSearchHistoryCollector>(Anim))
    {
        History->TransformTrajectory.Samples.Reset();
        for (float Time : {-.2f, 0.f, .2f, .5f, .9f})
        {
            FTransformTrajectorySample Sample;
            Sample.TimeInSeconds = Time;
            Sample.Position = Character->GetMesh()->GetComponentLocation();
            Sample.Facing = Character->GetMesh()->GetComponentQuat();
            History->TransformTrajectory.Samples.Add(Sample);
        }
    }
    Status.Action = Turn.Name;
    Status.Stage = TEXT("Turning");
    Status.Animation = GetPathNameSafe(MM->GetAnimAsset());
    Status.AnimationTime = MM->GetAccumulatedTime();
    Status.AnimationRate = PlayRate;
    Status.AppliedSpeed = Movement->MaxWalkSpeed;
    LastLocation = Character->GetActorLocation();
    return true;
}

FVector UHumanoidLocomotionComponent::PathPoint(float Distance, FVector* Direction, bool ExtendPastGoal) const
{
    const ACharacter* Character = CastChecked<ACharacter>(GetOwner());
    FVector Position = Character->GetActorLocation();
    const AAIController* Controller = Cast<AAIController>(Character->GetController());
    const UPathFollowingComponent* Following = Controller ? Controller->GetPathFollowingComponent() : nullptr;
    if (Following && Following->GetPath().IsValid() && Following->GetStatus() == EPathFollowingStatus::Moving)
    {
        FVector LastDirection = Character->GetActorForwardVector().GetSafeNormal2D();
        const TArray<FNavPathPoint>& Points = Following->GetPath()->GetPathPoints();
        for (int32 I = Following->GetNextPathIndex(); I < Points.Num(); ++I)
        {
            const FVector Delta = Points[I].Location - Position;
            const float Length = Delta.Size2D();
            if (Length <= KINDA_SMALL_NUMBER) continue;
            LastDirection = Delta.GetSafeNormal2D();
            if (Direction) *Direction = Delta.GetSafeNormal2D();
            if (Distance <= Length) return Position + Delta * (Distance / Length);
            Distance -= Length;
            Position = Points[I].Location;
        }
        // Terrain probing must not collapse every sample onto a short path's
        // endpoint and mistake a single stair tread for an extended landing.
        return ExtendPastGoal ? Position + LastDirection * Distance : Position;
    }
    if (Direction) *Direction = Character->GetActorForwardVector();
    return Position + Character->GetActorForwardVector() * Distance;
}

bool UHumanoidLocomotionComponent::MotionSample(UAnimInstance* Anim, UAnimSequence*& Sequence, float& Time, float& Rate)
{
    FAnimNode_MotionMatching* MM = AnimNode<FAnimNode_MotionMatching>(Anim);
    if (!MM) return false;
    Sequence = Cast<UAnimSequence>(MM->GetAnimAsset());
    if (!Sequence) return false;
    Time = MM->GetAccumulatedTime();
    Rate = MM->GetMotionMatchingState().SearchResult.WantedPlayRate;
    if (FFloatProperty* Property = FindFProperty<FFloatProperty>(FAnimNode_MotionMatching::StaticStruct(), TEXT("PlayRateMultiplier")))
        Rate *= Property->GetPropertyValue_InContainer(MM);
    return true;
}

bool UHumanoidLocomotionComponent::IsGroundGait(UAnimInstance* Anim) const
{
    const auto* MM = AnimNode<FAnimNode_MotionMatching>(Anim);
    return Status.Enabled && MM && GroundDatabase && !IdleActive && TurnAction == INDEX_NONE &&
        RequestedAction == INDEX_NONE && !VaultActive && !DropActive && !ObstacleJumpActive &&
        MM->GetMotionMatchingState().SearchResult.SelectedDatabase == GroundDatabase;
}

bool UHumanoidLocomotionComponent::CanReleaseGroundTurnSupport(bool bAlreadyReleasing) const
{
    // FinishTurn requests the gait database one animation update before
    // its new player is visible. Carry the released goals across that gap.
    return (TurnAction != INDEX_NONE || bAlreadyReleasing) && Status.Enabled && Status.Mode == 0 &&
        !IdleActive && !ExitingStairs && !CrossStepActive && RequestedAction == INDEX_NONE &&
        !VaultActive && !DropActive && !ObstacleJumpActive;
}

bool UHumanoidLocomotionComponent::UsesGroundSoleClearance(UAnimInstance* Anim) const
{
    if (Status.Mode != 0) return false;
    if (IsGroundGait(Anim)) return true;
    const auto* Matching = AnimNode<FAnimNode_MotionMatching>(Anim);
    const bool bOutgoingTurn = TurnSequence && Matching && Matching->GetAnimAsset() == TurnSequence;
    return CanReleaseGroundTurnSupport(bOutgoingTurn);
}

#include "EgoRequestedActions.inl"
#include "EgoClearanceRoute.inl"
#include "EgoStepTraversal.inl"
#include "EgoVaultTraversal.inl"
#include "EgoDropTraversal.inl"
#include "EgoObstacleJump.inl"
#include "EgoNavigationTraversal.inl"

void UHumanoidLocomotionComponent::TickComponent(float Dt, ELevelTick TickType, FActorComponentTickFunction* ThisTick)
{
    Super::TickComponent(Dt, TickType, ThisTick);
    if (!Status.Enabled || Dt <= 0) return;
    ACharacter* Character = CastChecked<ACharacter>(GetOwner());
    USkeletalMeshComponent* Mesh = Character->GetMesh();
    Mesh->HandleExistingParallelEvaluationTask(true, true);
    UpdateDropBoundsRecovery(Dt);
    UAnimInstance* Anim = Mesh->GetAnimInstance();
    FAnimNode_MotionMatching* MM = AnimNode<FAnimNode_MotionMatching>(Anim);
    if (!MM) { Status.Error = TEXT("Automatic AnimBP was replaced during navigation"); Disable(); return; }
    if (Status.Mode == 1 && Status.StairBlend >= .999f && !ExitingStairs)
    {
        // The graph's history sits before the procedural IK. During committed
        // stairs update its latest sample with the completed visible pose, so
        // the eventual walk search sees real contacts. Evaluation is joined
        // above and DeltaTime=0 does not age the history a second time.
        if (auto* History = AnimNode<FAnimNode_PoseSearchHistoryCollector>(Anim))
        {
            UE::PoseSearch::FSKMCComponentSpacePoseProvider Pose(Mesh);
            History->GetPoseHistoryPtr()->EvaluateComponentSpace_AnyThread(0.f, Pose, History->bStoreScales,
                0.f, 1.f, 1.f, false, false, TArray<FBoneIndexType>());
        }
    }
    ModeTime += Dt;
    const FVector Location = Character->GetActorLocation();
    UCharacterMovementComponent* Movement = Character->GetCharacterMovement();
    const AAIController* Controller = Cast<AAIController>(Character->GetController());
    const UPathFollowingComponent* Following = Controller ? Controller->GetPathFollowingComponent() : nullptr;
    TurnCooldown = FMath::Max(0.f, TurnCooldown-Dt);
    if (TurnAction != INDEX_NONE && UpdateTurn(Dt, false)) return;
    // FinishTurn can resume the request this tick. Read the state afterwards,
    // avoiding a spurious stopped/idle frame between the turn and walking.
    const bool Navigating = Following && Following->GetStatus() == EPathFollowingStatus::Moving;
    // Foot placement can briefly brake the capsule while a new tread is
    // acquired. Pending input still owns the stair gait during that interval.
    const bool Moving = Navigating || Movement->Velocity.Size2D() > 2.f ||
        (Status.Mode == 1 && !Character->GetPendingMovementInputVector().IsNearlyZero());
    if (CrossStepActive && ((!Navigating && (!Following || Following->GetStatus() != EPathFollowingStatus::Paused)) ||
        (Status.Mode == 1 && EgoLocomotion::CrossStepComplete(Character,CrossStepFar,CrossStepDirection)))) CrossStepActive = false;
    // Requested actions own their contact phase, including grounded preparation
    // and landing. Do not run a second recovery interpolation before their tick.
    if (DropActive && UpdateDrop(Dt)) return;
    if (VaultActive && UpdateVault(Dt)) return;
    if (ObstacleJumpActive && UpdateObstacleJump(Dt)) return;
    if (RequestedAction == INDEX_NONE)
        GroundIKAlpha = FMath::FInterpTo(GroundIKAlpha, Movement->IsFalling() ? 0.f : 1.f, Dt, 12.f);
    if (RequestedAction != INDEX_NONE && UpdateRequestedAction(Dt)) return;
    if (!Following || Following->GetStatus() == EPathFollowingStatus::Idle)
        SetPathFacing(false);
    if (Status.Mode == 0 && !ExitingStairs && TurnAction == INDEX_NONE) SetIdle(!Moving);
    if (UpdateAutomaticNavigationTraversal(Dt)) return;
    // UE 5.8's node uses SearchThrottleTime for this gate. Permit a database
    // handoff search, then preserve the selected phase for stairs and ground
    // databases that only have one looping sequence. Re-matching a different
    // pose in that same cycle can skip a foot's release.
    const auto* DesiredDatabase = Status.Mode == 1 && !ExitingStairs ? StairDatabase.Get() : IdleActive ? ActionCatalog->IdleDatabase.Get() : GroundDatabase.Get();
    const bool DatabaseReady = MM->GetMotionMatchingState().SearchResult.SelectedDatabase == DesiredDatabase;
    const bool bSingleGroundLoop = DesiredDatabase && DesiredDatabase == GroundDatabase.Get() &&
        DesiredDatabase->GetNumAnimationAssets() == 1 && MM->IsLooping();
    const bool bKeepPhase = Status.Mode == 1 || !Moving || bSingleGroundLoop;
    MatchingFloat(MM, TEXT("SearchThrottleTime"), DatabaseReady && bKeepPhase ? 100000.f : 0.f);
    constexpr float MaxStairApproachDistance = 70.f;
    constexpr float TerrainSampleSpacing = 3.f;
    const float Horizon = FMath::Clamp(Status.RequestedSpeed * 1.2f + 60.f, 120.f, 240.f);
    const int32 ExitSampleCount = FMath::CeilToInt(MaxStairApproachDistance / TerrainSampleSpacing) + 1;
    const auto IsGround = [](const EgoTerrain::FProfile& Profile)
    {
        return Profile.Kind == EgoTerrain::EKind::Flat || Profile.Kind == EgoTerrain::EKind::Ramp;
    };
    bool bFlatStairExit = Status.Mode == 1 && !ExitingStairs && !CrossStepActive;
    EgoTerrain::FProfile Profiles[3];
    FCollisionQueryParams Params(SCENE_QUERY_STAT(EgoAutoTerrain), false, Character);
    for (int32 Lane = 0; Lane < 3; ++Lane)
    {
        TArray<EgoTerrain::FSample> Samples;
        for (float D = 0; D <= Horizon; D += TerrainSampleSpacing)
        {
            FVector Forward = Character->GetActorForwardVector();
            FVector Point = PathPoint(D, &Forward, true);
            Point += FVector(-Forward.Y, Forward.X, 0) * ((Lane - 1) * 12.f);
            FHitResult Hit;
            EgoTerrain::FSample Sample;
            Sample.Distance = D;
            const FVector Top(Point.X, Point.Y, Location.Z + 130.f);
            Sample.Valid = GetWorld()->LineTraceSingleByChannel(Hit, Top, Top - FVector(0,0,430), ECC_Visibility, Params)
                && Hit.ImpactNormal.Z >= Movement->GetWalkableFloorZ();
            if (Sample.Valid) { Sample.Height = Hit.ImpactPoint.Z; Sample.NormalZ = Hit.ImpactNormal.Z; }
            Samples.Add(Sample);
            if (DebugDraw && Sample.Valid) DrawDebugPoint(GetWorld(), Hit.ImpactPoint, 4, FColor::Cyan, false, Dt * 1.5f);
        }
        Profiles[Lane] = EgoTerrain::Classify(Samples);
        // A far landing edge or the next flight can affect the approach profile
        // without being inside the corridor needed to hand off to ground gait.
        if (bFlatStairExit)
            bFlatStairExit = IsGround(EgoTerrain::Classify(MakeArrayView(Samples).Left(ExitSampleCount)));
    }
    const auto Kind = Profiles[1].Kind;
    const bool Stair = CrossStepActive || ((Kind == EgoTerrain::EKind::Up || Kind == EgoTerrain::EKind::Down)
        && Profiles[0].Kind == Kind && Profiles[2].Kind == Kind);
    const bool Flat = !CrossStepActive && IsGround(Profiles[0]) && IsGround(Profiles[1]) && IsGround(Profiles[2]);
    Status.Terrain = Stair ? (Kind == EgoTerrain::EKind::Up ? TEXT("Up") : TEXT("Down"))
        : Flat ? (Kind == EgoTerrain::EKind::Ramp ? TEXT("Ramp") : TEXT("Flat")) : TEXT("Uncertain");
    Status.EdgeDistance = Stair ? Profiles[1].EdgeDistance : -1.f;
    Status.StepHeight = Stair ? Profiles[1].StepHeight : 0.f;
    if (CrossStepActive)
    {
        Status.Terrain = TEXT("CrossStep");
        Status.EdgeDistance = FMath::Max(0.f,float(FVector::DotProduct(CrossStepFar-Location,CrossStepDirection))-20.f);
    }
    if (!ExitingStairs && UpdateTurn(Dt, true)) return;
    GroundActionTime += Dt;
    if (Status.Mode == 0 && Moving && GroundActionTime >= ActionCatalog->MinimumActionTime)
    {
        // Only the policy chooses the family. MM chooses the phase inside it.
        const int32 Selected = ActionCatalog->Select(Status.RequestedSpeed, GroundAction);
        if (Selected != INDEX_NONE && Selected != GroundAction)
        {
            GroundAction = Selected;
            GroundActionTime = 0;
            GroundDatabase = ActionCatalog->GroundActions[Selected].Database;
            MM->SetDatabaseToSearch(GroundDatabase, EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
            MatchingFloat(MM, TEXT("SearchThrottleTime"), 0.f);
            ++Status.ActionChanges;
        }
    }
    // Use requested approach speed as well: a capsule slowed by the first riser
    // must not shrink the entry threshold and get stuck outside stair mode.
    const float ApproachSpeed = FMath::Max(Movement->Velocity.Size2D(), Status.RequestedSpeed);
    const float EnterDistance = FMath::Clamp(ApproachSpeed * 0.55f + 30.f, 45.f, MaxStairApproachDistance);
    const int32 Wanted = Moving && Stair && Status.EdgeDistance <= EnterDistance ? 1 : 0;
    if (Wanted != CandidateMode) { CandidateMode = Wanted; ConfirmTime = 0; }
    else ConfirmTime += Dt;
    FlatTime = Flat ? FlatTime + Dt : 0.f;
    FString Error;
    if (Status.Mode == 0 && Wanted == 1 && ConfirmTime >= 0.10f && Movement->IsMovingOnGround())
    {
        AscentTreadDepth = Kind == EgoTerrain::EKind::Up && Profiles[1].TreadDepth <= 55.f
            ? Profiles[1].TreadDepth : 0.f;
        if (!SetMode(1, Error)) Status.Error = Error;
    }
    else if (bFlatStairExit && ModeTime >= 0.6f && EgoLocomotion::StairReadyToExit(Character))
    {
        // Change the pose database first, then release stair constraints over the
        // same blend interval. Keep world goals valid until that handoff ends.
        ExitingStairs = true;
        ExitPhaseAligned = false;
        StairExitStartSpeed = Movement->MaxWalkSpeed;
        // Select the requested ground family once, then keep it throughout the
        // contact handoff. Running should not blend through an intermediate walk.
        GroundAction = ActionCatalog->Select(Status.RequestedSpeed, GroundAction);
        GroundDatabase = ActionCatalog->GroundActions[GroundAction].Database;
        GroundActionTime = 0;
        MatchingFloat(MM, TEXT("BlendTime"), ActionCatalog->StairExitBlendSeconds);
        MM->SetDatabaseToSearch(GroundDatabase, EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
        MatchingFloat(MM, TEXT("SearchThrottleTime"), 0.f);
    }
    // After MM selects the ground asset, align its initial low-weight player to
    // the actual support side. Public asset-player time API keeps the native
    // blend stack and pose-history pipeline intact. No visible SingleNode.
    if (ExitingStairs && !ExitPhaseAligned &&
        MM->GetMotionMatchingState().SearchResult.SelectedDatabase == GroundDatabase && !MM->AnimPlayers.IsEmpty())
    {
        UAnimSequence* Incoming = Cast<UAnimSequence>(MM->GetAnimAsset());
        float Time = MM->GetAccumulatedTime();
        if (Incoming && EgoLocomotion::AlignStairExit(Character, Incoming, Time))
        {
            // Refine only the incoming player's low-weight starting phase.
            // UE updates its search-state time from this player on the next tick.
            if (auto* Player = MM->AnimPlayers[0].GetAssetPlayerNode()) Player->SetAccumulatedTime(Time);

        }
        ExitPhaseAligned = true;
    }
    if (Status.Mode == 1)
    {
        const bool SourceReady = MM->GetMotionMatchingState().SearchResult.SelectedDatabase == (ExitingStairs ? GroundDatabase.Get() : StairDatabase.Get());
        // Read the actual native blend stack rather than running a separate
        // timer. Predict its upcoming pose update, just as the stair sampler does.
        float T = 0.f;
        float Blend = 0.f;
        if (SourceReady && !MM->AnimPlayers.IsEmpty())
        {
            const FBlendStackAnimPlayer& Player = MM->AnimPlayers[0];
            const float Duration = Player.GetTotalBlendInTime();
            T = Duration > UE_SMALL_NUMBER ? FMath::Clamp((Player.GetCurrentBlendInTime() + Dt) / Duration, 0.f, 1.f) : 1.f;
            Blend = FAlphaBlend::AlphaToBlendOption(T, Player.GetBlendOption());
        }
        Status.StairBlend = ExitingStairs ? 1.f - Blend : Blend;
        if (ExitingStairs && T >= 1.f && EgoLocomotion::StairExitComplete(Character))
        {
            if (!SetMode(0, Error)) Status.Error = Error;
            MatchingFloat(MM, TEXT("BlendTime"), TransitionDuration);
        }
    }
    Status.Stage = ExitingStairs ? TEXT("ExitStairs") : Status.Mode == 1 && Status.StairBlend < 1.f ? TEXT("EnterStairs")
        : !Moving ? (IdleActive ? TEXT("Idle") : TEXT("Stopped")) : Status.Mode == 1 ? TEXT("Stairs") : Stair ? TEXT("Approach") : TEXT("Walking");
    Status.Action = Status.Mode == 1 && !ExitingStairs ? FName(TEXT("Stair")) :
        ActionCatalog->GroundActions.IsValidIndex(GroundAction) ? ActionCatalog->GroundActions[GroundAction].Name : FName(TEXT("Walk"));
    if (IdleActive) Status.Action = TEXT("idle_neutral");
    // Release the stair speed limit over the same interval as its stance
    // constraints, so the incoming walk does not stride ahead of the capsule.
    if (ExitingStairs)
        Movement->MaxWalkSpeed = FMath::Lerp(StairExitStartSpeed, Status.RequestedSpeed, 1.f - Status.StairBlend);
    else if (Status.Mode == 0)
        Movement->MaxWalkSpeed = Status.RequestedSpeed;
    const bool bStairGait = Status.Mode == 1 && !ExitingStairs;
    float Playback = 1.f;
    if (bStairGait && AscentTreadDepth > UE_SMALL_NUMBER)
    {
        const auto* Sequence = Cast<UAnimSequence>(MM->GetAnimAsset());
        if (Sequence && IsStairSequence(Sequence))
        {
            // Pair one half-cycle with one measured tread. Lowering the
            // travel speed must not shorten the stride to the same tread.
            const float AuthoredHalfCycle = Sequence->GetPlayLength() /
                (2.f * FMath::Max(Sequence->RateScale * Mesh->GlobalAnimRateScale, .01f));
            const float Rate = FMath::Clamp(Status.RequestedSpeed * AuthoredHalfCycle / AscentTreadDepth, .55f, 1.f);
            Playback = Rate / FMath::Max(MM->GetMotionMatchingState().SearchResult.WantedPlayRate, .01f);
        }
    }
    else if (!bStairGait)
    {
        Playback = ActionCatalog->PlaybackRate(GroundAction, Movement->MaxWalkSpeed) /
            FMath::Max(MM->GetMotionMatchingState().SearchResult.WantedPlayRate, .01f);
    }
    MatchingFloat(MM, TEXT("PlayRateMultiplier"), IdleActive ? 1.f : Moving ? Playback : 0.f);
    Status.AppliedSpeed = Movement->MaxWalkSpeed;

    if (auto* History = AnimNode<FAnimNode_PoseSearchHistoryCollector>(Anim))
    {
        History->TransformTrajectory.Samples.Reset();
        for (float T : {-0.2f, 0.f, 0.2f, 0.5f, 0.9f})
        {
            FTransformTrajectorySample Sample;
            Sample.TimeInSeconds = T;
            FVector Forward = Character->GetActorForwardVector();
            Sample.Position = T < 0 ? LastLocation + Movement->Velocity * T
                : Navigating ? PathPoint(FMath::Min(Status.RequestedSpeed, Status.AppliedSpeed) * T, &Forward) : Location;
            Sample.Position.Z = Mesh->GetComponentLocation().Z;
            if (Forward.IsNearlyZero()) Forward = Character->GetActorForwardVector();
            Sample.Facing = Forward.Rotation().Quaternion() * Mesh->GetRelativeRotation().Quaternion();
            History->TransformTrajectory.Samples.Add(Sample);
        }
    }
    UAnimSequence* Sequence = nullptr;
    float Time = 0, Rate = 1;
    if (MotionSample(Anim, Sequence, Time, Rate)) { Status.Animation = Sequence->GetPathName(); Status.AnimationTime = Time; Status.AnimationRate = Rate; }
    LastLocation = Location;
}

bool UHumanoidLocomotionLibrary::SetLocomotionCatalog(AActor* Humanoid, UEgoLocomotionCatalog* Catalog)
{
    auto* Character = Cast<ACharacter>(Humanoid);
    if (!IsValid(Character) || !IsValid(Character->GetMesh()) || !IsValid(Catalog)) return false;
    const auto* Existing = Character->FindComponentByClass<UHumanoidLocomotionComponent>();
    if (Existing && Existing->Status.Enabled) return false;
    UClass* AnimationClass = nullptr;
    UPoseSearchDatabase* Stairs = nullptr;
    FString Error;
    if (!Catalog->Validate(Error) ||
        !ResolveLocomotionRig(*Catalog, *Character->GetMesh(), AnimationClass, Stairs, Error)) return false;
    FindOrCreateLocomotionComponent(Character)->LocomotionCatalog = Catalog;
    return true;
}

FHumanoidLocomotionStatus UHumanoidLocomotionLibrary::EnableAutomaticLocomotion(AActor* Humanoid, float Speed, bool DrawDebug)
{
    auto* Character = Cast<ACharacter>(Humanoid);
    if (!IsValid(Character)) return Failure(TEXT("Humanoid must be an ACharacter"));
    auto* Component = FindOrCreateLocomotionComponent(Character);
    FString Error;
    if (!Component->Enable(Speed, DrawDebug, Error)) return Failure(Error);
    return Component->Status;
}
FHumanoidLocomotionStatus UHumanoidLocomotionLibrary::DisableAutomaticLocomotion(AActor* Humanoid)
{
    if (Humanoid) if (auto* Component = Humanoid->FindComponentByClass<UHumanoidLocomotionComponent>())
    { Component->Disable(); return Component->Status; }
    return FHumanoidLocomotionStatus();
}
FHumanoidLocomotionStatus UHumanoidLocomotionLibrary::GetLocomotionStatus(AActor* Humanoid)
{
    if (Humanoid) if (auto* Component = Humanoid->FindComponentByClass<UHumanoidLocomotionComponent>())
    {
        auto Result = Component->Status;
        ACharacter* Character = Cast<ACharacter>(Humanoid);
        EgoLocomotion::ReadSupport(Character, Result);
        UAnimSequence* Sequence = nullptr; float Time = 0, Rate = 1;
        if (Character && UHumanoidLocomotionComponent::MotionSample(Character->GetMesh()->GetAnimInstance(), Sequence, Time, Rate))
        { Result.Animation = Sequence->GetPathName(); Result.AnimationTime = Time; Result.AnimationRate = Rate; }
        return Result;
    }
    return FHumanoidLocomotionStatus();
}


FHumanoidLocomotionStatus UHumanoidLocomotionLibrary::RequestLocomotionAction(AActor* Humanoid, FName Action, float Speed, float Duration)
{
    auto Result = GetLocomotionStatus(Humanoid);
    if (!Result.Enabled) Result = EnableAutomaticLocomotion(Humanoid);
    if (!Result.Enabled) return Result;
    auto* Component = Humanoid->FindComponentByClass<UHumanoidLocomotionComponent>();
    FString Error;
    if (!Component->RequestAction(Action, Speed, Duration, Error)) return Failure(Error);
    return Component->Status;
}

FHumanoidLocomotionStatus UHumanoidLocomotionLibrary::NavigateMixamo(AActor* Humanoid, FVector Destination, float Speed, float AcceptanceRadius, bool TraverseObstacles, float MaxObstacleHeight)
{
    auto* Character = Cast<ACharacter>(Humanoid);
    if (!IsValid(Character) || Destination.ContainsNaN() || !FMath::IsFinite(Speed) || Speed <= 0.f ||
        !FMath::IsFinite(AcceptanceRadius) || AcceptanceRadius < 0.f || !FMath::IsFinite(MaxObstacleHeight) || MaxObstacleHeight < 8.f || MaxObstacleHeight > 120.f)
        return Failure(TEXT("Invalid Mixamo navigation request"));
    auto Result = EnableAutomaticLocomotion(Character, Speed);
    if (!Result.Enabled || !Result.Error.IsEmpty()) return Result;
    if (!Character->GetController()) Character->SpawnDefaultController();
    auto* AI = Cast<AAIController>(Character->GetController());
    if (!AI) return Failure(TEXT("Mixamo navigation requires an AIController"));
    auto* Component = Character->FindComponentByClass<UHumanoidLocomotionComponent>();
    Component->SetAutomaticNavigationTraversal(TraverseObstacles, MaxObstacleHeight);
    const auto Request = AI->MoveToLocation(Destination, AcceptanceRadius, false, true, true, false, nullptr, false);
    if (Request == EPathFollowingRequestResult::Failed)
    {
        Component->Status.Error = TEXT("No complete NavMesh route for Mixamo navigation");
        return Component->Status;
    }
    Component->Status.Error.Reset();
    if (Request == EPathFollowingRequestResult::RequestSuccessful)
        Component->SetPathFacing(true);
    if (const auto Path = AI->GetPathFollowingComponent()->GetPath(); Path.IsValid())
        for (const auto& Point : Path->GetPathPoints()) Component->Status.NavigationRoute.Add(Point.Location);
    return Component->Status;
}

FString UHumanoidLocomotionLibrary::ConfigureMixamoTraversalNavMesh(AActor* WorldActor, float MaxObstacleHeight)
{
    const auto Report = MakeShared<FJsonObject>();
    FString Error;
    UWorld* World = IsValid(WorldActor) ? WorldActor->GetWorld() : nullptr;
    TArray<TSharedPtr<FJsonValue>> Meshes;
    if (!World || !FMath::IsFinite(MaxObstacleHeight) || MaxObstacleHeight < 8.f || MaxObstacleHeight > 120.f)
        Error = TEXT("Requires a world actor and traversal height in 8..120 cm");
    else
    {
        for (TActorIterator<ARecastNavMesh> It(World); It; ++It)
        {
            auto* NavMesh = *It;
            const auto Entry = MakeShared<FJsonObject>();
            Entry->SetStringField(TEXT("name"), NavMesh->GetPathName());
            TArray<TSharedPtr<FJsonValue>> Before, After;
            // This is a fixed C++ array, not a TArray. SPEAR's indexed property
            // path currently aliases all three indices to element zero.
            for (uint8 I = 0; I < uint8(ENavigationDataResolution::MAX); ++I)
            {
                const auto Resolution = ENavigationDataResolution(I);
                const auto Original = MakeShared<FJsonObject>();
                Original->SetNumberField(TEXT("cell_size"), NavMesh->GetCellSize(Resolution));
                Original->SetNumberField(TEXT("cell_height"), NavMesh->GetCellHeight(Resolution));
                Original->SetNumberField(TEXT("max_step_height"), NavMesh->GetAgentMaxStepHeight(Resolution));
                Before.Add(MakeShared<FJsonValueObject>(Original));
                NavMesh->SetCellSize(Resolution, 10.f);
                NavMesh->SetCellHeight(Resolution, 2.f);
                NavMesh->SetAgentMaxStepHeight(Resolution, MaxObstacleHeight);
                const auto Applied = MakeShared<FJsonObject>();
                Applied->SetNumberField(TEXT("cell_size"), NavMesh->GetCellSize(Resolution));
                Applied->SetNumberField(TEXT("cell_height"), NavMesh->GetCellHeight(Resolution));
                Applied->SetNumberField(TEXT("max_step_height"), NavMesh->GetAgentMaxStepHeight(Resolution));
                After.Add(MakeShared<FJsonValueObject>(Applied));
            }
            NavMesh->TileSizeUU = 300.f;
            NavMesh->SimplificationElevationRatio = 1.f;
            Entry->SetArrayField(TEXT("before"), Before);
            Entry->SetArrayField(TEXT("after"), After);
            Meshes.Add(MakeShared<FJsonValueObject>(Entry));
        }
        if (Meshes.IsEmpty()) Error = TEXT("No RecastNavMesh in this world");
    }
    // Caller explicitly rebuilds after adding all scene geometry, through the
    // existing MapCheck API. No saved map/config or movement step height changes.
    Report->SetStringField(TEXT("error"), Error);
    Report->SetArrayField(TEXT("navmeshes"), Meshes);
    FString Json;
    FJsonSerializer::Serialize(Report, TJsonWriterFactory<>::Create(&Json));
    return Json;
}
