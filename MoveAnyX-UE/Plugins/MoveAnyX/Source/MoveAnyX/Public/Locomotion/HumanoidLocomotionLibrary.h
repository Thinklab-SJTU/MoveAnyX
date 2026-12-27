#pragma once
#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "EgoVaultTypes.h"
#include "EgoDropTypes.h"
#include "HumanoidLocomotionLibrary.generated.h"

class ACharacter;
class UAnimInstance;
class UAnimSequence;
class UPoseSearchDatabase;
class UEgoLocomotionCatalog;
struct FEgoStairSkeleton;
class UPrimitiveComponent;
class USkeletalMeshComponent;

USTRUCT(BlueprintType)
struct MOVEANYX_API FHumanoidLocomotionStatus
{
    GENERATED_BODY()
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float LeftHandWeight = 0.f;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float RightHandWeight = 0.f;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") FVector LeftHandGoal = FVector::ZeroVector;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") FVector RightHandGoal = FVector::ZeroVector;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") bool Enabled = false;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") bool AutomaticNavigationTraversal = false;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") FName NavigationDecision;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") FString NavigationDecisionReason;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") int32 NavigationDecisions = 0;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") TArray<FVector> NavigationRoute;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") int32 Mode = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") FString Terrain = TEXT("Unknown");
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") FString Stage = TEXT("Disabled");
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") FString Error;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float EdgeDistance = -1;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float StepHeight = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float RequestedSpeed = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float AppliedSpeed = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") FString Animation;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float AnimationTime = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") FName Action;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float AnimationRate = 1;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") int32 ActionChanges = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float TurnProgress = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float TurnAngle = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") int32 ModeChanges = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") bool LeftPlanted = false;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") bool RightPlanted = false;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float PelvisOffset = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float MaxAnchorError = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float AnchorError = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") float StairBlend = 0;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") FVector LeftGoal = FVector::ZeroVector;
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") FVector RightGoal = FVector::ZeroVector;
    /** Minimum skinned sole height above the local floor (cm), left then right. */
    UPROPERTY(BlueprintReadOnly, Category="Locomotion") TArray<float> GroundSoleClearanceCm;
};

/** Geometry assessment and the policy's selected response. No actor movement during a probe. */
USTRUCT(BlueprintType)
struct MOVEANYX_API FObstacleJumpAssessment
{
    GENERATED_BODY()
    UPROPERTY(BlueprintReadOnly, Category="Traversal") bool CanVault = false;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") FString VaultReason;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") bool CanJump = false;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") FName Decision = TEXT("Rejected");
    UPROPERTY(BlueprintReadOnly, Category="Traversal") FName ReasonCode;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") FString Reason;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") float ObstacleHeight = 0.f;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") float ObstacleDepth = 0.f;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") float EdgeDistance = -1.f;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") float HeightLimit = 0.f;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") float DistanceLimit = 0.f;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") float JumpDistance = 0.f;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") float JumpHeight = 0.f;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") float FlightTime = 0.f;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") FVector Landing = FVector::ZeroVector;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") bool UsedClearanceDetour = false;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") float StepHeightLimit = 0.f;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") float LargestStep = 0.f;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") FString StepReason;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") FString CrossStepReason;
    UPROPERTY(BlueprintReadOnly, Category="Traversal") TArray<FVector> RoutePoints;
};

/** Local execution coordinator. NavMesh owns routing; each IK mode retains its own solver. */
UCLASS(ClassGroup=(Locomotion), meta=(BlueprintSpawnableComponent))
class MOVEANYX_API UHumanoidLocomotionComponent : public UActorComponent
{
    GENERATED_BODY()
public:
    UHumanoidLocomotionComponent();
    virtual void BeginPlay() override;
    UPROPERTY(EditAnywhere, Category="Locomotion") bool AutoStart = false;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Locomotion") TSoftObjectPtr<UEgoLocomotionCatalog> LocomotionCatalog;
    bool Enable(float Speed, bool bDrawDebug, FString& Error);
    bool RequestAction(FName Action, float Speed, float Duration, FString& Error);
    bool RequestObstacleJump(FVector Direction, FString& Error);
    FDropAssessment InspectDrop(FVector Direction);
    bool RequestDrop(FVector Direction,FString& Error);
    FObstacleJumpAssessment InspectObstacleJump(FVector Direction);
    bool RequestObstacleVault(FVector Direction, FString& Error);
    FObstacleVaultAssessment InspectObstacleVault(FVector Direction, const FVector* PreviewFoot = nullptr);
    FEgoHandIKTarget HandContact(int32 Index) const { return Status.Enabled && Index >= 0 && Index < 2 ? (DropActive ? DropHands[Index] : VaultHands[Index]) : FEgoHandIKTarget(); }
    bool GetVaultFootTargets(FEgoVaultFootTarget (&Targets)[2]) const;
    bool GetVaultTorsoLean(FName& Bone, FQuat& Rotation) const;
    float GroundIKWeight() const { return GroundIKAlpha; }
    const FEgoStairSkeleton& GetStairSkeleton() const;
    void Disable();
    virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTick) override;
    virtual void EndPlay(const EEndPlayReason::Type Reason) override;
    FHumanoidLocomotionStatus Status;
    bool IsExitingStairs() const { return ExitingStairs; }
    bool IsStairSequence(const UAnimSequence* Sequence) const;
    bool IsGroundGait(UAnimInstance* Anim) const;
    bool IsGroundTurnSample(const UAnimSequence* Sequence) const
    { return Sequence && Sequence == TurnSequence.Get() && CanReleaseGroundTurnSupport(true); }
    bool UsesGroundSoleClearance(UAnimInstance* Anim) const;
    bool IsCrossStepping() const { return CrossStepActive; }
    void ArmCrossStep(FVector Far, FVector Direction) { CrossStepFar = Far; CrossStepDirection = Direction; CrossStepActive = true; }
    void ClearCrossStep() { CrossStepActive = false; }
    void SetAutomaticNavigationTraversal(bool Enabled, float MaxHeight);
    void SetPathFacing(bool bActive);
    bool IsTurningOnStairs() const { return TurnAction != INDEX_NONE && Status.Mode == 1; }
    bool CanReleaseGroundTurnSupport(bool bAlreadyReleasing) const;
    float TurnFacing(float Phase) const;
    float TurnSettleWeight() const { return FMath::Clamp(TurnElapsed / .2f, 0.f, 1.f); }
    float TurnDelta() const { return TurnTargetYaw; }
    // Read the actual Motion Matching player, used by the stair reference sampler.
    static bool MotionSample(UAnimInstance* Anim, UAnimSequence*& Sequence, float& Time, float& Rate);
private:
    UPROPERTY(Transient) TObjectPtr<UClass> OriginalAnimClass;
    UPROPERTY(Transient) TObjectPtr<UPoseSearchDatabase> StairDatabase;
    UPROPERTY(Transient) TObjectPtr<UEgoLocomotionCatalog> ActionCatalog;
    UPROPERTY(Transient) TObjectPtr<UPoseSearchDatabase> GroundDatabase;
    int32 GroundAction = INDEX_NONE;
    float GroundActionTime = 0;
    bool IdleActive = false;
    int32 RequestedAction = INDEX_NONE;
    float RequestedActionSpeed = 0.f;
    float RequestedActionDuration = 0.f;
    float RequestedActionElapsed = 0.f;
    bool RequestedPhaseAligned = false;
    bool RequestedOriginalOrient = true;
    bool JumpLaunched = false;
    bool JumpWasAirborne = false;
    float JumpFlightDuration = 0.f;
    float GroundIKAlpha = 1.f;
    friend class FEgoVaultGeometryTest;
    friend class FEgoVaultBoxContactTest;
    friend class FEgoVaultAdaptationTest;
    friend class FEgoVaultApproachReplayTest;
    friend class FEgoDropTest;
    FDropAssessment DropAssessment;
    FEgoHandIKTarget DropHands[2];
    FTransform DropHandGoal,DropSupportTransform;
    FVector DropPalmGoal=FVector::ZeroVector,DropSupportNormal=FVector::ForwardVector;
    TWeakObjectPtr<UPrimitiveComponent> DropSupport;
    FVector DropRootStart=FVector::ZeroVector,DropMeshOffset=FVector::ZeroVector,DropOriginalMesh=FVector::ZeroVector;
    float DropOriginalRadius=0,DropOriginalHalf=0;
    FDelegateHandle DropBoundsHandle;
    float DropOriginalBoundsScale=1.f,DropBoundsRecovery=0.f;
    void BeginDropBounds();
    void RefreshDropBounds();
    void UpdateDropBoundsRecovery(float Dt);
    void RestoreDropBounds();
    bool FitDropHand(FString& Error);
    bool DropGroundSupport=false;
    const FEgoDropAction& DropAction() const;
    bool SolveDropBody(float Time,TArray<FVector>& Body,FString& Error) const;
    bool DropActive=false,DropStarted=false,DropOriginalOrient=true,DropDisablePending=false;
    float DropClock=0,DropWait=0,DropFloor=0,DropGravity=980,DropFlight=0;
    FVector DropStart=FVector::ZeroVector,DropDirection=FVector::ForwardVector,DropVelocity=FVector::ZeroVector;
    uint32 DropRequestID=0;
    FVector DropPosition(float ClipTime) const;
    bool CheckDropSegment(float From,float To,FString& Error) const;
    bool UpdateDrop(float Dt);
    void FinishDrop(bool Success,bool Falling=false);
    friend class FEgoAutomaticTraversalTest;
    friend class FEgoJumpCoverageTest;
    friend class FEgoVaultNavigationTest;
    FObstacleVaultAssessment VaultAssessment;
    FEgoHandIKTarget VaultHands[2];
    FEgoVaultFootTarget VaultFeet[2];
    float VaultNear = 0.f, VaultFar = 0.f;
    float VaultSupportAdvance = 0.f;
    float VaultSupportLean = 0.f;
    int32 VaultTorsoSample = INDEX_NONE;
    TArray<int32> VaultUpperSamples;
    FTransform VaultHandGoals[2];
    TWeakObjectPtr<UPrimitiveComponent> VaultSurface;
    FTransform VaultSurfaceTransform;
    TOptional<FEgoVaultAction> WorldVaultGeometry;
    float VaultBodyScale = 1.f;
    bool PrepareVaultGeometry(const USkeletalMeshComponent& Mesh);
    const FEgoVaultAction& VaultGeometry() const;
    bool VaultActive=false, VaultStarted=false, VaultReversing=false, VaultWasMoving=false, VaultOriginalOrient=true;
    bool VaultDisablePending=false;
    uint32 VaultRequestID=0;
    float VaultClock=0, VaultWait=0, VaultBaseHeight=0, VaultOriginalRadius=0, VaultOriginalHalf=0;
    FVector VaultOrigin=FVector::ZeroVector, VaultDirection=FVector::ForwardVector;
    FVector VaultOriginalMesh=FVector::ZeroVector, VaultStartLocation=FVector::ZeroVector;
    FVector VaultPoint(FVector Point, float Time, bool IsTravel) const;
    float VaultSupportLowering=0.f;
    float VaultFloorZ=0.f;
    float NavigationProbeWait=0.f, NavigationMaxObstacleHeight=80.f;
    uint32 NavigationProbeRequest=0;
    bool UpdateAutomaticNavigationTraversal(float Dt);
    bool FitVaultContacts(FString& Error);
    bool PlanVaultApproach(FVector Incoming,float Height,FVector Goal,FString& Reason);
    TWeakObjectPtr<UPrimitiveComponent> NavigationVaultApproachSurface;
    FVector NavigationVaultApproachGoal=FVector::ZeroVector;
    bool NavigationVaultApproachActive=false;
    FVector NavigationVaultApproachEntry=FVector::ZeroVector;
    FVector NavigationVaultApproachDirection=FVector::ForwardVector;
    bool SolveVaultBody(float T, TArray<FVector>& Body, FString& Error, float ReachReserve,
        FEgoVaultFootTarget* FootTargets = nullptr) const;
    FQuat VaultLeanRotation(float T) const;
    void BindVaultTorso(const USkeletalMeshComponent& Mesh);
    FQuat VaultBodyPose(float T, const FEgoVaultPose& Sample, TArray<FVector>& Body) const;
    bool CheckVaultSegment(float From, float To, FString& Error, float ReachReserve = .1f,
        FEgoVaultFootTarget* FootTargets = nullptr) const;
    void HoldVaultMovement();
    bool UpdateVault(float Dt);
    void FinishVault(bool Resume);
    FObstacleJumpAssessment JumpAssessment;
    bool ObstacleJumpActive = false;
    bool ObstacleJumpLaunched = false;
    bool ObstacleJumpAirborne = false;
    bool ObstacleJumpLanded = false;
    bool ObstacleJumpWasMoving = false;
    bool ObstacleJumpOriginalOrient = true;
    uint32 ObstacleJumpRequestID = 0;
    float ObstacleJumpElapsed = 0.f;
    float ObstacleJumpLandingElapsed = 0.f;
    float ObstacleJumpFlightTime = 0.f;
    float ObstacleJumpAirControl = 0.f;
    float ObstacleJumpFriction = 0.f;
    float ObstacleJumpBraking = 0.f;
    FVector ObstacleJumpDirection = FVector::ForwardVector;
    FVector ObstacleJumpLanding = FVector::ZeroVector;
    FVector ObstacleJumpVelocity = FVector::ZeroVector;
    bool PlanObstacleJump(FVector Direction, FString& Error);
    bool UpdateObstacleJump(float Dt);
    void FinishObstacleJump(bool ResumePath);
    bool UpdateRequestedAction(float Dt);
    void FinishRequestedAction();
    void SetIdle(bool Idle);
    int32 TurnAction = INDEX_NONE;
    UPROPERTY(Transient) TObjectPtr<UEgoLocomotionCatalog> TurnCatalog;
    UPROPERTY(Transient) TObjectPtr<UAnimSequence> TurnSequence;
    bool TurnPlaybackStarted = false;
    bool TurnOriginalOrient = true;
    uint32 TurnRequestID = 0;
    float TurnStartYaw = 0;
    float TurnTargetYaw = 0;
    float TurnEntryProgress = 0.f;
    float TurnElapsed = 0;
    float TurnCooldown = 0;
    bool DebugDraw = false;
    float ConfirmTime = 0;
    float FlatTime = 0;
    float ModeTime = 0;
    bool ExitingStairs = false;
    bool ExitPhaseAligned = false;
    bool CrossStepActive = false;
    FVector CrossStepFar = FVector::ZeroVector;
    FVector CrossStepDirection = FVector::ForwardVector;
    static constexpr float TransitionDuration = 0.40f;
    float StairExitStartSpeed = 0.f;
    float AscentTreadDepth = 0.f;
    int32 CandidateMode = 0;
    float OriginalSpeed = 0;
    bool bOwnsPathFacing = false;
    bool bSavedControllerYaw = false;
    bool bSavedControllerDesiredRotation = false;
    bool bSavedOrientToMovement = false;
    FRotator SavedPathRotationRate = FRotator::ZeroRotator;
    TOptional<FVector> OriginalMeshRelativeLocation;
    uint8 OriginalVisibilityTickOption = 0;
    FVector LastLocation = FVector::ZeroVector;
    FVector PathPoint(float Distance, FVector* Direction = nullptr, bool ExtendPastGoal = false) const;
    bool SetMode(int32 Mode, FString& Error);
    bool UpdateTurn(float Dt, bool CanStart);
    void FinishTurn(bool ResumePath);
};

UCLASS()
class MOVEANYX_API UHumanoidLocomotionLibrary : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintCallable, Category="Humanoid|Locomotion")
    static bool SetLocomotionCatalog(AActor* Humanoid, UEgoLocomotionCatalog* Catalog);

    UFUNCTION(BlueprintCallable, Category="Humanoid|Locomotion")
    static FHumanoidLocomotionStatus EnableAutomaticLocomotion(AActor* Humanoid, float Speed=120.f, bool DrawDebug=false);
    UFUNCTION(BlueprintCallable, Category="Humanoid|Locomotion")
    static FHumanoidLocomotionStatus DisableAutomaticLocomotion(AActor* Humanoid);
    UFUNCTION(BlueprintPure, Category="Humanoid|Locomotion")
    static FHumanoidLocomotionStatus GetLocomotionStatus(AActor* Humanoid);
    UFUNCTION(BlueprintCallable, Category="Humanoid|Locomotion")
    static FHumanoidLocomotionStatus SetAutomaticNavigationTraversal(AActor* Humanoid, bool Enabled=true, float MaxObstacleHeight=80.f);
    UFUNCTION(BlueprintCallable, Category="Humanoid|Locomotion")
    static FHumanoidLocomotionStatus NavigateMixamo(AActor* Humanoid, FVector Destination, float Speed=120.f, float AcceptanceRadius=12.f, bool TraverseObstacles=true, float MaxObstacleHeight=80.f);
    // Explicit world setup for traversal-capable Mixamo scenes. Not called by
    // ordinary navigation, HiPHI replay, or EnableAutomaticLocomotion.
    UFUNCTION(BlueprintCallable, Category="Humanoid|Locomotion")
    static FString ConfigureMixamoTraversalNavMesh(AActor* WorldActor, float MaxObstacleHeight=80.f);

    UFUNCTION(BlueprintCallable, Category="Humanoid|Locomotion")
    static FHumanoidLocomotionStatus RequestLocomotionAction(AActor* Humanoid, FName Action, float Speed=0.f, float Duration=0.f);
    // Local policy hook: probe in a world direction, preserve any active navigation request.
    UFUNCTION(BlueprintCallable, Category="Humanoid|Locomotion")
    static FHumanoidLocomotionStatus RequestObstacleJump(AActor* Humanoid, FVector Direction);
    UFUNCTION(BlueprintPure, Category="Humanoid|Locomotion")
    static FDropAssessment InspectDrop(AActor* Humanoid,FVector Direction);
    UFUNCTION(BlueprintCallable, Category="Humanoid|Locomotion")
    static FHumanoidLocomotionStatus RequestDrop(AActor* Humanoid,FVector Direction);
    UFUNCTION(BlueprintPure, Category="Humanoid|Locomotion")
    static FObstacleJumpAssessment InspectObstacleJump(AActor* Humanoid, FVector Direction);
    UFUNCTION(BlueprintPure, Category="Humanoid|Locomotion")
    static FObstacleVaultAssessment InspectObstacleVault(AActor* Humanoid, FVector Direction);
    UFUNCTION(BlueprintCallable, Category="Humanoid|Locomotion")
    static FHumanoidLocomotionStatus RequestObstacleVault(AActor* Humanoid, FVector Direction);
    // One local decision at a potential jump entry. Ordinary navigation remains unchanged.
    UFUNCTION(BlueprintCallable, Category="Humanoid|Locomotion")
    static FObstacleJumpAssessment NavigateWithObstacleChoice(AActor* Humanoid, FVector Destination, float Speed=120.f);
};

// Direct native bridge to the existing two IK modes; no console/TCP dispatch.
namespace EgoLocomotion
{
    MOVEANYX_API bool SetMode(ACharacter* Character, int32 Mode, FString& Error, bool bKeepGroundGoals = false);
    MOVEANYX_API bool StairReadyToExit(ACharacter* Character);
    MOVEANYX_API bool CrossStepComplete(ACharacter* Character, FVector Far, FVector Direction);
    MOVEANYX_API bool StairExitComplete(ACharacter* Character);
    MOVEANYX_API bool CanTurnOnStairs(ACharacter* Character);
    MOVEANYX_API bool AlignStairExit(ACharacter* Character, UAnimSequence* Walk, float& Time);
    MOVEANYX_API void ReadSupport(ACharacter* Character, FHumanoidLocomotionStatus& Status);
    MOVEANYX_API void ReadGroundContactWeights(const ACharacter& Character, float (&Weights)[2]);
}
