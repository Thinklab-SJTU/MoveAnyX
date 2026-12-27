// Included after the animation-variable helpers in MoveAnyX.cpp.
// Kept separate from FLocomotionIKState so Live Coding does not change the
// layout of an already populated runtime-state array.
namespace EgoStairs
{
static TAutoConsoleVariable<int32> Debug(TEXT("ego.StairIK.Debug"), 0,
    TEXT("Draw automatically sampled stair contacts, swing targets and planted feet."));
static TAutoConsoleVariable<int32> SwingToeClearance(TEXT("ego.StairIK.SwingToeClearance"), 0,
    TEXT("1: swing. 2: tread landings and exit. 3: walking handoff. 4: sole depth. 5: earlier swing lift on ascent. 6: descent entry and support clearance. 7: descent sole envelope. 8: reserve space behind the descending ankle. 9: extend pelvis range by the measured descending riser. 10: estimate the planted ankle orientation at the current source phase. 11: measure the planted sole from skinned foot samples."));

struct FFoot
{
    bool bInitialized = false;
    bool bPlanted = false;
    bool bWasContact = false;
    bool bHasGoal = false;
    FVector Anchor = FVector::ZeroVector;
    FVector LocalAnchor = FVector::ZeroVector;
    TWeakObjectPtr<UPrimitiveComponent> Base;
    FVector SwingStart = FVector::ZeroVector;
    float SwingStartPhase = 0.0f;
    float SwingStartLift = 0.0f;
    float SwingElapsed = 0.f;
    float RetimedSwingDuration = 0.f;
    FVector Goal = FVector::ZeroVector;
    TOptional<double> PreviousGoalZ;
    bool bSettling = false;
    FQuat PreviousSoleSource = FQuat::Identity;
    bool bHasPreviousSoleSource = false;
    FPlan Plan;
};

struct FPhase
{
    bool bContact = false;
    float Swing = 0.0f;
    float Remaining = 0.0f;
};

static float SwingProgress(const FFoot& Foot, const FPhase& Phase)
{
    if (Foot.RetimedSwingDuration > 0.f)
        return FMath::Clamp(Foot.SwingElapsed / Foot.RetimedSwingDuration, 0.f, 1.f);
    return Phase.bContact ? 1.f : FMath::Clamp(
        (Phase.Swing - Foot.SwingStartPhase) / FMath::Max(1.f - Foot.SwingStartPhase, .01f), 0.f, 1.f);
}

static FPhase SamplePhase(float Length, float Time, TFunctionRef<bool(float)> IsContact)
{
    FPhase Result;
    const float Interval = Length / 256.0f;
    auto Contact = [&](float At)
    {
        At = FMath::Fmod(At + Length * 2.0f, Length);
        return IsContact(At);
    };
    Result.bContact = Contact(Time);
    if (Result.bContact) return Result;
    float Before = Interval;
    float After = Interval;
    while (Before < Length && !Contact(Time - Before)) Before += Interval;
    while (After < Length && !Contact(Time + After)) After += Interval;
    Result.Swing = Before / (Before + After);
    Result.Remaining = After;
    return Result;
}

static FPhase SamplePhase(UAnimSequence* Sequence, FName Curve, float Time)
{
    return SamplePhase(Sequence->GetPlayLength(), Time, [&](float At)
    {
        return Sequence->EvaluateCurveData(Curve, FAnimExtractContext(At), false) >= .5f;
    });
}

using FGoalKey = TPair<FName, FName>; // Animation node property and goal within that node.
struct FGoalSpaceState
{
    TWeakObjectPtr<UAnimInstance> Anim;
    TMap<FGoalKey, EIKRigGoalSpace> Original;
};
static TMap<FName, FGoalSpaceState> GoalSpaceStates;

template<typename F>
static void VisitRigNodes(UAnimInstance* Anim, F&& Visit)
{
    const auto* Class = Anim ? IAnimClassInterface::GetFromClass(Anim->GetClass()) : nullptr;
    if (!Class) return;
    for (const FStructProperty* Property : Class->GetAnimNodeProperties())
    {
        if (Property && Property->Struct == FAnimNode_IKRig::StaticStruct())
            Visit(Property->GetFName(), *Property->ContainerPtrToValuePtr<FAnimNode_IKRig>(Anim));
    }
}

static void RestoreBlueprintGoalSpaces(FName CharacterName)
{
    FGoalSpaceState State;
    if (!GoalSpaceStates.RemoveAndCopyValue(CharacterName, State)) return;
    UAnimInstance* Anim = State.Anim.Get();
    if (!Anim) return;
    VisitRigNodes(Anim, [&](FName NodeName, FAnimNode_IKRig& Node)
    {
        for (FIKRigGoal& Goal : Node.Goals)
            if (const auto* Space = State.Original.Find({NodeName, Goal.Name}))
                Goal.PositionSpace = *Space;
    });
    // Absolute targets from the previous frame are invalid in additive space.
    FString Error;
    SetAnimVectorVariable(Anim, TEXT("leftAnkleIKOffset"), FVector::ZeroVector, Error);
    SetAnimVectorVariable(Anim, TEXT("rightAnkleIKOffset"), FVector::ZeroVector, Error);
    SetAnimVectorVariable(Anim, TEXT("pelvisIKOffset"), FVector::ZeroVector, Error);
    SetAnimFloatVariable(Anim, TEXT("leftFootIKAlpha"), 0.f, Error);
    SetAnimFloatVariable(Anim, TEXT("rightFootIKAlpha"), 0.f, Error);
}

struct FAnkleGoalPair
{
    FIKRigGoal* Goals[2] = {};
    FGoalKey Keys[2];
    bool bAmbiguous = false;

    void Consider(FName NodeName, FAnimNode_IKRig& Node, const FEgoStairSkeleton& Rig)
    {
        if (!Node.RigDefinitionAsset) return;
        for (const UIKRigEffectorGoal* Effector : Node.RigDefinitionAsset->GetGoalArray())
        {
            if (!Effector || Effector->BoneName.IsNone()) continue;
            const int32 Side = Effector->BoneName == Rig.Left.Ankle ? 0 :
                Effector->BoneName == Rig.Right.Ankle ? 1 : INDEX_NONE;
            if (Side == INDEX_NONE) continue;
            for (FIKRigGoal& Goal : Node.Goals)
            {
                if (Goal.Name != Effector->GoalName || Goal.TransformSource != EIKRigGoalTransformSource::Manual) continue;
                bAmbiguous |= Goals[Side] != nullptr;
                Goals[Side] = &Goal;
                Keys[Side] = {NodeName, Goal.Name};
            }
        }
    }

    bool IsComplete() const { return !bAmbiguous && Goals[0] && Goals[1] && Keys[0] != Keys[1]; }
};

static bool BindWorldFootGoals(FName CharacterName, UAnimInstance* Anim, const FEgoStairSkeleton& Rig)
{
    const FGoalSpaceState* Old = GoalSpaceStates.Find(CharacterName);
    if (Old && Old->Anim.Get() != Anim)
    {
        RestoreBlueprintGoalSpaces(CharacterName);
        Old = nullptr;
    }
    if (auto* Terrain = Cast<UEgoTerrainAnimInstance>(Anim))
    {
        Terrain->bWorldFootTargets = true;
        return true;
    }
    FAnkleGoalPair Pair;
    VisitRigNodes(Anim, [&](FName NodeName, FAnimNode_IKRig& Node) { Pair.Consider(NodeName, Node, Rig); });
    if (!Pair.IsComplete())
    {
        RestoreBlueprintGoalSpaces(CharacterName);
        return false;
    }
    if (Old && (!Old->Original.Contains(Pair.Keys[0]) || !Old->Original.Contains(Pair.Keys[1])))
        RestoreBlueprintGoalSpaces(CharacterName);
    auto& State = GoalSpaceStates.FindOrAdd(CharacterName);
    State.Anim = Anim;
    for (int32 Side = 0; Side < 2; ++Side)
    {
        State.Original.FindOrAdd(Pair.Keys[Side], Pair.Goals[Side]->PositionSpace);
        Pair.Goals[Side]->PositionSpace = EIKRigGoalSpace::World;
    }
    return true;
}

static bool GroundContact(FLocomotionIKState& State, UAnimSequence* Sequence,
    const FEgoStairSkeleton& Rig, int32 Side, float Time)
{
    if (State.GroundSupportSequence.Get() != Sequence)
    {
        State.GroundSupportSequence = Sequence;
        for (int32 I = 0; I < 2; ++I)
        {
            constexpr int32 Samples = 64;
            float Low = BIG_NUMBER, High = -BIG_NUMBER;
            State.bGroundHasContactCurve[I] = Sequence->HasCurveData(Rig.ContactCurve(I), false);
            if (State.bGroundHasContactCurve[I]) continue;
            for (int32 Sample = 0; Sample < Samples; ++Sample)
            {
                const float At = Sequence->GetPlayLength() * Sample / Samples;
                const float Z = NavigationFootLock::SampleSequenceBoneComponent(Sequence, Rig.Leg(I).Ankle, At).GetLocation().Z;
                Low = FMath::Min(Low, Z);
                High = FMath::Max(High, Z);
            }
            State.GroundSupportHeight[I] = FMath::Lerp(Low, High, .25f);
        }
    }
    if (State.bGroundHasContactCurve[Side])
        return Sequence->EvaluateCurveData(Rig.ContactCurve(Side), FAnimExtractContext(Time, false), false) >= .5f;
    return NavigationFootLock::SampleSequenceBoneComponent(Sequence, Rig.Leg(Side).Ankle, Time).GetLocation().Z
        <= State.GroundSupportHeight[Side];
}

class FExecutor final : public FTickFunction
{
public:
    TWeakObjectPtr<ACharacter> Character;
    TWeakObjectPtr<UWorld> TickWorld;
    bool bDeactivated = false;
    TWeakObjectPtr<USkeletalMeshComponent> Mesh;
    TWeakObjectPtr<USkeletalMeshComponent> Reference;
    FName CharacterName;
    FSettings Settings;
    FEgoStairSkeleton Rig;
    FFoot Feet[2];
    TWeakObjectPtr<USkeletalMesh> SoleSampleAsset;
    TArray<NavigationFootLock::FSoleSample> RenderedSoleSamples[2];
    TArray<FVector> HeelSamplesLocal[2];
    float Pelvis = 0.0f;
    TOptional<double> PreviousPelvisZ;
    FVector PelvisPlanar = FVector::ZeroVector;
    float RequestedSpeed = 0.0f;
    float SpeedLimit = TNumericLimits<float>::Max();
    float LastAppliedSpeed = -1.0f;
    FVector PreviousActorLocation = FVector::ZeroVector;
    float PreviousTime = -1.0f;
    bool bWarned = false;
    float SourceFloorZ[2] = {0, 0};
    float SourceLiftRange[2] = {1, 1};
    TWeakObjectPtr<UAnimSequence> ContactSequence;
    bool bAuthoredContactCurve[2] = {false, false};
    static constexpr int32 ContactSamples = 256;
    TBitArray<> SampledContact[2];
    float HeelExtent[2] = {0.f, 0.f};
    int32 ContactCount[2] = {0, 0};
    float MaxAnchorError = 0.0f;
    float AnchorError = 0.0f;
    float AppliedAlpha = 0.0f;
    float CurrentGroundOffset = 5.0f;
    uint64 LastTickFrame = MAX_uint64;
    FVector AppliedPelvisWorld = FVector::ZeroVector;
    bool bExitInitialized = false;
    bool bExitComplete = false;
    float ExitStartPelvis = 0.f;
    FVector ExitStartPelvisPlanar = FVector::ZeroVector;
    int32 ExitSupport = INDEX_NONE;
    uint64 ContactFrame[2] = {0, 0};
    FVector ExitStartGoals[2];
    TWeakObjectPtr<UAnimSequence> ExitTargetSequence;
    float ExitLiftPhase[2] = {0.f, 0.f};
    float ExitLandPhase[2] = {0.f, 0.f};
    bool bExitLandingReady = false;
    bool bTurning = false;
    bool bDescending = false;
    bool bAscendingContact = false;
    float DescentRiserHeight = 0.f;
    int32 TurnStep = INDEX_NONE;
    int32 TurnSwing = INDEX_NONE;
    FVector TurnEntryGoals[2];
    FSurface TurnEntrySurfaces[2];
    FVector TurnSwingStart = FVector::ZeroVector;
    FSurface TurnLanding;
    float TurnStartPelvis = 0.f;
    FVector TurnStartPelvisPlanar = FVector::ZeroVector;

    // Turn-only landing search. Contacts come from collision surfaces, never
    // authored markers. Normal forward stair strides keep their original solver.
    FSurface FindTurnSurface(const FVector& Desired, const FVector& Forward, float FloorZ,
        const FVector HipPositions[2], const float Lengths[2], int32 Swing) const
    {
        FSurface Best;
        float BestScore = BIG_NUMBER;
        auto SurfaceTrace = [&](const FVector& Point) { return Trace(Point, FloorZ); };
        for (int32 X = -6; X <= 6; ++X) for (int32 Y = -6; Y <= 6; ++Y)
        {
            const FVector Point = Desired + FVector(X * 3.f, Y * 3.f, 0);
            const FSurface Surface = SurfaceTrace(Point);
            if (!Surface.bValid || FMath::Abs(Surface.Point.Z - FloorZ) > Settings.MaxStepHeight ||
                !FootprintFits(Surface, Forward, Settings, SurfaceTrace)) continue;
            const FVector Goal = Surface.Point + FVector(0,0,CurrentGroundOffset);
            if (FVector::DistSquared2D(Goal, Character->GetActorLocation()) > FMath::Square(65.f)) continue;
            float Lower = -Settings.MaxPelvisDown, Upper = Settings.MaxPelvisUp;
            const bool ReachSwing = ReachInterval(HipPositions[Swing], Goal, Lengths[Swing], Lower, Upper);
            const bool ReachSupport = ReachInterval(HipPositions[1-Swing], Feet[1-Swing].Goal, Lengths[1-Swing], Lower, Upper);
            if (!ReachSwing || !ReachSupport || Lower > Upper) continue;
            const float Score = FVector::DistSquared2D(Goal, Desired) + .2f*FMath::Square(Goal.Z-Desired.Z);
            if (Score < BestScore) { BestScore = Score; Best = Surface; }
        }
        return Best;
    }

    void ApplyTurn(UAnimInstance* Anim, FLocomotionIKState& State, float Dt, const UHumanoidLocomotionComponent& Auto)
    {
        UAnimSequence* Sequence = nullptr;
        float Time = 0.f, Rate = 1.f;
        if (!Reference.IsValid() || !UHumanoidLocomotionComponent::MotionSample(Anim, Sequence, Time, Rate) || !Sequence) return;
        const FName Ankles[2] = {Rig.Left.Ankle, Rig.Right.Ankle};
        const FName Hips[2] = {Rig.Left.Hip, Rig.Right.Hip};
        const FName Knees[2] = {Rig.Left.Knee, Rig.Right.Knee};
        const FVector Center = Character->GetActorLocation();
        const float FloorZ = Character->GetCharacterMovement()->CurrentFloor.HitResult.ImpactPoint.Z;
        CurrentGroundOffset = State.StairGroundOffset;
        FVector Sources[2], HipPositions[2];
        float Lengths[2];
        for (int32 I=0; I<2; ++I)
        {
            Sources[I] = Mesh->GetBoneLocation(Ankles[I]);
            HipPositions[I] = Mesh->GetBoneLocation(Hips[I]) - AppliedPelvisWorld;
            const FVector Knee = Mesh->GetBoneLocation(Knees[I]);
            Lengths[I] = (FVector::Distance(Mesh->GetBoneLocation(Hips[I]), Knee) + FVector::Distance(Knee, Sources[I])) * .96f;
        }
        if (!bTurning)
        {
            bTurning = true; TurnStep = INDEX_NONE; TurnSwing = INDEX_NONE; TurnStartPelvis = Pelvis;
            TurnStartPelvisPlanar = PelvisPlanar;
            for (int32 I=0; I<2; ++I)
            {
                TurnEntryGoals[I] = Feet[I].Goal;
                TurnEntrySurfaces[I] = Trace(Feet[I].Goal, Feet[I].Goal.Z-CurrentGroundOffset);
                auto EntryTrace = [&](const FVector& Point) { return Trace(Point, Feet[I].Goal.Z-CurrentGroundOffset); };
                if (!FootprintFits(TurnEntrySurfaces[I], Heading(), Settings, EntryTrace))
                    TurnEntrySurfaces[I] = FindTurnSurface(Feet[I].Goal, Heading(), FloorZ, HipPositions, Lengths, I);
                UE_LOG(LogTemp, Display, TEXT("[StairTurn] entry foot=%d valid=%d goal=%s"), I, TurnEntrySurfaces[I].bValid, *TurnEntrySurfaces[I].Point.ToCompactString());
            }
        }
        // Settle the previous swing before rotating. The turn player stays at
        // its entry while the native pose blend changes to the turn animation.
        const float Settle = SmoothStep(Auto.TurnSettleWeight());
        PelvisPlanar = TurnStartPelvisPlanar * (1.f-Settle);
        if (Settle < 1.f || Auto.IsStairSequence(Sequence))
        {
            for (int32 I=0; I<2; ++I) if (TurnEntrySurfaces[I].bValid)
            {
                Feet[I].Goal = FMath::Lerp(TurnEntryGoals[I], TurnEntrySurfaces[I].Point + FVector(0,0,CurrentGroundOffset), Settle);
                Feet[I].bPlanted = false;
            }
        }
        else
        {
            if (TurnStep == INDEX_NONE)
                for (int32 I=0; I<2; ++I) if (TurnEntrySurfaces[I].bValid) AnchorTo(Feet[I], TurnEntrySurfaces[I], CurrentGroundOffset);
            const float Length = Sequence->GetPlayLength();
            const float Advance = Mesh->ShouldTickPose() ? Dt*Rate*Sequence->RateScale*Mesh->GlobalAnimRateScale : 0.f;
            const float Phase = FMath::Clamp((Time+Advance)/Length, 0.f, 1.f);
            const int32 Steps = FMath::Abs(Auto.TurnDelta()) > 135.f ? 4 : 2;
            const int32 Step = FMath::Min(FMath::FloorToInt(Phase*Steps), Steps-1);
            const int32 Leading = Auto.TurnDelta() > 0.f ? 1 : 0;
            const int32 Swing = (Leading+Step)%2;
            if (Step != TurnStep)
            {
                if (TurnStep != INDEX_NONE && TurnLanding.bValid)
                    AnchorTo(Feet[(Leading+TurnStep)%2], TurnLanding, CurrentGroundOffset);
                TurnStep = Step; TurnSwing = Swing; TurnSwingStart = Feet[Swing].Goal;
                const float LandingPhase = float(Step+1)/Steps;
                Reference->SetAnimation(Sequence);
                Reference->SetPosition(Length*LandingPhase, false);
                Reference->TickAnimation(0.f, false); Reference->RefreshBoneTransforms();
                const FVector Root = Reference->GetBoneLocation(Rig.Pelvis, EBoneSpaces::ComponentSpace);
                const FQuat Facing = FRotator(0,Auto.TurnFacing(LandingPhase),0).Quaternion();
                const FQuat MeshFacing = Facing*Mesh->GetRelativeRotation().Quaternion();
                const FVector Foot = Reference->GetBoneLocation(Ankles[Swing], EBoneSpaces::ComponentSpace);
                FVector Desired = Center + MeshFacing.RotateVector((Foot-Root)*Mesh->GetComponentTransform().GetScale3D());
                Desired.Z = FloorZ + CurrentGroundOffset;
                TurnLanding = FindTurnSurface(Desired, Facing.GetForwardVector(), FloorZ, HipPositions, Lengths, Swing);
                UE_LOG(LogTemp, Display, TEXT("[StairTurn] step=%d foot=%d valid=%d goal=%s"), Step, Swing, TurnLanding.bValid, *TurnLanding.Point.ToCompactString());
                Feet[Swing].bPlanted = false;
            }
            const float SwingPhase = FMath::Clamp(Phase*Steps-Step, 0.f, 1.f);
            if (TurnLanding.bValid)
            {
                const FVector Goal = TurnLanding.Point + FVector(0,0,CurrentGroundOffset);
                Feet[Swing].Goal = FMath::Lerp(TurnSwingStart, Goal, SmoothStep(SwingPhase));
                Feet[Swing].Goal.Z += FMath::Sin(PI*SwingPhase) * FMath::Max(18.f, FMath::Abs(Goal.Z-TurnSwingStart.Z)*.5f+12.f);
                Feet[Swing].bHasGoal = true;
                if (SwingPhase >= .999f) AnchorTo(Feet[Swing], TurnLanding, CurrentGroundOffset);
            }
        }
        float Lower = -Settings.MaxPelvisDown, Upper = Settings.MaxPelvisUp;
        for (int32 I=0; I<2; ++I) ReachInterval(HipPositions[I]+PelvisPlanar, Feet[I].Goal, Lengths[I], Lower, Upper);
        Pelvis = Lower <= Upper ? FMath::Clamp(TurnStartPelvis, Lower, Upper) : FMath::Clamp(Upper, -Settings.MaxPelvisDown, Settings.MaxPelvisUp);
        const float Alphas[2] = {1.f,1.f};
        Apply(Anim, State, Sources, 1.f, Alphas, &Pelvis);
        LastTickFrame = GFrameCounter;
    }

    void ObservePose()
    {
        if (LastTickFrame != GFrameCounter || !Mesh.IsValid()) return;
        Mesh->HandleExistingParallelEvaluationTask(true, true);
        AnchorError = 0.f;
        for (int32 I = 0; I < 2; ++I)
        {
            if (Feet[I].bPlanted)
                AnchorError = FMath::Max(AnchorError, static_cast<float>(FVector::Distance(
                    Mesh->GetBoneLocation(Rig.Leg(I).Ankle), Feet[I].Anchor)));
        }
        MaxAnchorError = FMath::Max(MaxAnchorError, AnchorError);
    }

    virtual FString DiagnosticMessage() override { return TEXT("Ego stair placement before animation"); }
    virtual FName DiagnosticContext(bool) override { return TEXT("EgoStairIK"); }

    virtual ~FExecutor() { Deactivate(); }

    void Deactivate(bool bKeepGroundGoals = false)
    {
        // Queued tick tasks keep a raw pointer even after unregistration. Stop
        // work now, but the owner retains this object until all world ticks end.
        if (bDeactivated) return;
        bDeactivated = true;
        SetTickFunctionEnable(false);
        if (Mesh.IsValid()) Mesh->PrimaryComponentTick.RemovePrerequisite(Character.Get(), *this);
        UnRegisterTickFunction();
        if (!bKeepGroundGoals) RestoreBlueprintGoalSpaces(CharacterName);
        RestoreSpeed();
    }

    void RestoreSpeed()
    {
        if (Character.IsValid())
        {
            UCharacterMovementComponent* Movement = Character->GetCharacterMovement();
            if (Movement && FMath::IsNearlyEqual(Movement->MaxWalkSpeed, LastAppliedSpeed, 0.01f))
                Movement->MaxWalkSpeed = RequestedSpeed;
        }
        LastAppliedSpeed = -1.0f;
        SpeedLimit = TNumericLimits<float>::Max();
    }

    void ClearContacts()
    {
        Feet[0] = FFoot();
        Feet[1] = FFoot();
        bAscendingContact = false;
        Pelvis = 0.0f;
        PreviousPelvisZ.Reset();
        PelvisPlanar = FVector::ZeroVector;
        PreviousTime = -1.0f;
        RestoreSpeed();
    }

    FAnimNode_SequencePlayer* FindPlayer(UAnimInstance* Anim) const
    {
        const IAnimClassInterface* Interface = IAnimClassInterface::GetFromClass(Anim->GetClass());
        if (!Interface) return nullptr;
        FAnimNode_SequencePlayer* Active = nullptr;
        float BestWeight = -1.f;
        for (const FStructProperty* Property : Interface->GetAnimNodeProperties())
        {
            if (Property && Property->Struct->IsChildOf(FAnimNode_SequencePlayer::StaticStruct()))
            {
                auto* Node = Property->ContainerPtrToValuePtr<FAnimNode_SequencePlayer>(Anim);
                const auto* Sequence = Cast<UAnimSequence>(Node->GetSequence());
                // A legacy graph can play a stair clip without authored contacts.
                // Its evaluated player supplies the pose for the ankle-height phase estimator.
                if (!Sequence) continue;
                const float Weight = Node->GetCachedBlendWeight();
                const bool bHasContacts = Sequence->HasCurveData(Rig.ContactCurve(0), false)
                    && Sequence->HasCurveData(Rig.ContactCurve(1), false);
                if ((Weight > 0.f || bHasContacts) && (Weight > BestWeight || (Weight == BestWeight && bHasContacts)))
                {
                    BestWeight = Weight;
                    Active = Node;
                }
            }
        }
        return Active;
    }

    bool PrepareReference(UAnimSequence* Sequence, FLocomotionIKState& State)
    {
        if (!Reference.IsValid())
        {
            Reference = State.StairReferenceMesh;
            if (!Reference.IsValid())
            {
                for (UActorComponent* Component : Character->GetComponents())
                {
                    auto* Existing = Cast<USkeletalMeshComponent>(Component);
                    if (Existing && Existing != Mesh.Get() && Existing->ComponentHasTag(TEXT("StairIKReference")))
                    {
                        Reference = Existing;
                        break;
                    }
                }
            }
            if (!Reference.IsValid())
            {
                auto* NewReference = NewObject<USkeletalMeshComponent>(Character.Get(), NAME_None, RF_Transient);
                NewReference->ComponentTags.Add(TEXT("StairIKReference"));
                NewReference->SetupAttachment(Character->GetRootComponent());
                NewReference->SetSkeletalMesh(Mesh->GetSkeletalMeshAsset());
                NewReference->SetCollisionEnabled(ECollisionEnabled::NoCollision);
                NewReference->SetGenerateOverlapEvents(false);
                NewReference->SetCastShadow(false);
                NewReference->SetHiddenInGame(true);
                NewReference->SetVisibility(false);
                Character->AddInstanceComponent(NewReference);
                NewReference->RegisterComponent();
                Reference = NewReference;
            }
            Reference->SetAnimationMode(EAnimationMode::AnimationSingleNode);
            Reference->SetAnimation(Sequence);
            if (auto* SingleNode = Reference->GetSingleNodeInstance()) SingleNode->SetPlaying(false);
            Reference->SetComponentTickEnabled(false);
            Reference->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
            State.StairReferenceMesh = Reference;
        }
        if (ContactSequence.Get() != Sequence)
        {
            if (Sequence->GetPlayLength() <= 0.f) return false;
            ContactSequence = Sequence;
            UpdateSoleSamples();
            float MinZ[2] = {TNumericLimits<float>::Max(), TNumericLimits<float>::Max()};
            float MaxZ[2] = {-TNumericLimits<float>::Max(), -TNumericLimits<float>::Max()};
            float Height[2][ContactSamples];
            for (int32 Sample = 0; Sample < ContactSamples; ++Sample)
            {
                const float Time = Sequence->GetPlayLength() * Sample / ContactSamples;
                for (int32 I = 0; I < 2; ++I)
                {
                    const float Z = NavigationFootLock::SampleSequenceBoneComponent(Sequence, Rig.Leg(I).Ankle, Time)
                        .GetLocation().Z;
                    Height[I][Sample] = Z;
                    MinZ[I] = FMath::Min(MinZ[I], Z);
                    MaxZ[I] = FMath::Max(MaxZ[I], Z);
                }
            }
            for (int32 I = 0; I < 2; ++I)
            {
                SourceFloorZ[I] = MinZ[I];
                SourceLiftRange[I] = FMath::Max(MaxZ[I] - MinZ[I], 1.0f);
                bAuthoredContactCurve[I] = Sequence->HasCurveData(Rig.ContactCurve(I), false);
                SampledContact[I].Init(false, ContactSamples);
                const float ContactHeight = SourceFloorZ[I] + .20f * SourceLiftRange[I];
                for (int32 Sample = 0; Sample < ContactSamples; ++Sample)
                    SampledContact[I][Sample] = Height[I][Sample] <= ContactHeight;
            }
        }
        Reference->SetRelativeTransform(Mesh->GetRelativeTransform());
        return Reference->GetSingleNodeInstance() != nullptr;
    }

    FSurface Trace(const FVector& Point, float FloorZ) const
    {
        FSurface Result;
        FHitResult Hit;
        FCollisionQueryParams Params(SCENE_QUERY_STAT(EgoAutomaticStairTrace), true, Character.Get());
        const FVector Start(Point.X, Point.Y, FloorZ + Settings.MaxStepHeight + 25.0f);
        const FVector End(Point.X, Point.Y, FloorZ - Settings.MaxStepHeight - 35.0f);
        // Object queries have explicit object types. ECC_WorldStatic is not used
        // as a substitute trace channel (it could include unrelated responses).
        FCollisionObjectQueryParams Objects;
        Objects.AddObjectTypesToQuery(ECC_WorldStatic);
        Objects.AddObjectTypesToQuery(ECC_WorldDynamic);
        if (Character->GetWorld()->LineTraceSingleByObjectType(Hit, Start, End, Objects, Params)
            && Hit.ImpactNormal.Z >= Settings.MinNormalZ)
        {
            Result.bValid = true;
            Result.Point = Hit.ImpactPoint;
            Result.Normal = Hit.ImpactNormal;
            Result.Component = Hit.GetComponent();
        }
        return Result;
    }

    FVector Heading() const
    {
        // During automatic navigation the capsule rotates toward its route. Do
        // not plan in the opposite direction while its hips still face forward.
        if (const auto* Auto = Character->FindComponentByClass<UHumanoidLocomotionComponent>(); Auto && Auto->Status.Enabled)
            return Character->GetActorForwardVector().GetSafeNormal2D();
        if (const auto* AI = Cast<AAIController>(Character->GetController()))
        {
            const UPathFollowingComponent* Following = AI->GetPathFollowingComponent();
            if (Following && Following->GetStatus() == EPathFollowingStatus::Moving)
            {
                const FVector Direction = (Following->GetCurrentTargetLocation() - Character->GetActorLocation()).GetSafeNormal2D();
                if (!Direction.IsNearlyZero()) return Direction;
            }
        }
        const FVector Velocity = Character->GetVelocity().GetSafeNormal2D();
        return Velocity.IsNearlyZero() ? Character->GetActorForwardVector().GetSafeNormal2D() : Velocity;
    }

    bool HasMoveIntent() const
    {
        if (!Character->GetLastMovementInputVector().IsNearlyZero() ||
            !Character->GetPendingMovementInputVector().IsNearlyZero() ||
            Character->GetVelocity().SizeSquared2D() > 1.0f) return true;
        const auto* AI = Cast<AAIController>(Character->GetController());
        return AI && AI->GetPathFollowingComponent() && AI->GetPathFollowingComponent()->GetStatus() == EPathFollowingStatus::Moving;
    }

    void AnchorTo(FFoot& Foot, const FSurface& Surface, float GroundOffset)
    {
        Foot.Anchor = Surface.Point + FVector(0, 0, GroundOffset);
        Foot.Base = Surface.Component;
        Foot.LocalAnchor = Foot.Base.IsValid()
            ? Foot.Base->GetComponentTransform().InverseTransformPosition(Foot.Anchor) : Foot.Anchor;
        Foot.Goal = Foot.Anchor;
        Foot.bPlanted = true;
        Foot.bHasGoal = true;
    }

    void LiftFootGoal(int32 Side, FVector& Goal, const FVector& SourceAnkle, float ReferenceFloor,
        float ToePadding, float SoleDepth = .6f, bool bCheckHeel = false)
    {
        const FName Ankle = Rig.Leg(Side).Ankle;
        const FName Toe = Rig.Leg(Side).Toe;
        if (Mesh->GetBoneIndex(Toe) == INDEX_NONE || Reference->GetBoneIndex(Toe) == INDEX_NONE) return;
        const FVector Offsets[] = {
            Reference->GetBoneLocation(Toe) - SourceAnkle,
            Mesh->GetBoneLocation(Toe) - Mesh->GetBoneLocation(Ankle),
        };
        const float MaxFloor = ReferenceFloor + Settings.MaxStepHeight;
        float Lift = 0.f;
        for (const FVector& Offset : Offsets)
        {
            const FVector ToeEnd = Offset + Offset.GetSafeNormal2D() * ToePadding;
            for (int32 Sample = 0; Sample <= 4; ++Sample)
            {
                const FVector Point = Goal + ToeEnd * (.25f * Sample);
                const FSurface Surface = Trace(Point, ReferenceFloor);
                if (Surface.bValid && Surface.Point.Z <= MaxFloor)
                    Lift = FMath::Max(Lift, float(Surface.Point.Z - Point.Z) + SoleDepth);
            }
        }
        if (bCheckHeel)
        {
            // The heel can still be above the higher tread after the toes
            // clear its edge. Sample its shape with the two evaluated ankle poses.
            const FTransform AnklePoses[] = {Mesh->GetSocketTransform(Ankle), Reference->GetSocketTransform(Ankle)};
            for (const FTransform& Pose : AnklePoses)
            {
                for (const FVector& Local : HeelSamplesLocal[Side])
                {
                    const FVector Point = Goal + Pose.TransformVector(Local);
                    const FSurface Surface = Trace(Point, ReferenceFloor);
                    if (Surface.bValid && Surface.Point.Z <= MaxFloor)
                        Lift = FMath::Max(Lift, float(Surface.Point.Z - Point.Z));
                }
            }
        }
        Goal.Z += Lift;
    }

    void UpdateSoleSamples()
    {
        USkeletalMesh* Asset = Mesh->GetSkeletalMeshAsset();
        if (!Asset || SoleSampleAsset.Get() == Asset) return;
        SoleSampleAsset = Asset;
        const FReferenceSkeleton& Skeleton = Asset->GetRefSkeleton();
        const FVector Forward = HumanoidRig::ResolveForward(*Asset);
        const FVector Lateral = FVector::CrossProduct(FVector::UpVector, Forward);
        float FootHalfLength = 0.f;
        float FootHalfWidth = 0.f;
        for (int32 Side = 0; Side < 2; ++Side)
        {
            HeelSamplesLocal[Side].Reset();
            HeelExtent[Side] = 0.f;
            const FName Ankle = Rig.Leg(Side).Ankle;
            RenderedSoleSamples[Side] = NavigationFootLock::BuildSoleSamples(*Asset, Ankle);
            const int32 AnkleIndex = Skeleton.FindBoneIndex(Ankle);
            if (AnkleIndex == INDEX_NONE || Forward.IsNearlyZero()) continue;
            const FTransform AnkleRest = FAnimationRuntime::GetComponentSpaceTransformRefPose(Skeleton, AnkleIndex);
            FBox Shape(ForceInit);
            const auto Include = [&](const FVector& Point)
            {
                const FVector Offset = Point - AnkleRest.GetLocation();
                const double Along = FVector::DotProduct(Offset, Forward);
                Shape += FVector(Along, FVector::DotProduct(Offset, Lateral), Offset.Z);
                if (Along <= 0. && Offset.Z <= 0.)
                    HeelSamplesLocal[Side].AddUnique(AnkleRest.InverseTransformPosition(Point));
            };
            for (const auto& Sample : RenderedSoleSamples[Side])
            {
                FVector Point = FVector::ZeroVector;
                for (const auto& Influence : Sample.Weights)
                {
                    const int32 Bone = Skeleton.FindBoneIndex(Influence.Bone);
                    Point += FAnimationRuntime::GetComponentSpaceTransformRefPose(Skeleton, Bone)
                        .TransformPosition(Influence.Local) * Influence.Weight;
                }
                Include(Point);
            }
            if (!Shape.IsValid)
            {
                for (const FVector& Point : Rig.SoleEnvelopeCm) Include(AnkleRest.TransformPosition(Point));
                for (const FVector& Point : Rig.RearHeelEnvelopeCm) Include(AnkleRest.TransformPosition(Point));
            }
            if (Shape.IsValid)
            {
                // The planner requires a central support patch on the tread.
                // The full toe and heel envelopes are checked separately for clearance.
                FootHalfLength = FMath::Max(FootHalfLength, static_cast<float>(Shape.GetExtent().X * .6));
                FootHalfWidth = FMath::Max(FootHalfWidth, static_cast<float>(Shape.GetExtent().Y * .6));
                HeelExtent[Side] = FMath::Max(0.f, static_cast<float>(-Shape.Min.X));
            }
        }
        if (FootHalfLength > KINDA_SMALL_NUMBER) Settings.FootHalfLength = FootHalfLength;
        if (FootHalfWidth > KINDA_SMALL_NUMBER) Settings.FootHalfWidth = FootHalfWidth;
    }

    TOptional<float> RenderedDescentLift(int32 Side, FName Ankle, const FQuat& PhaseDelta,
        float ReferenceFloor)
    {
        UpdateSoleSamples();
        const FVector AnkleWorld = Mesh->GetSocketLocation(Ankle);
        TMap<FName, FTransform> WorldTransforms;
        TOptional<float> Lift;
        for (const NavigationFootLock::FSoleSample& Sample : RenderedSoleSamples[Side])
        {
            FVector WorldPoint = FVector::ZeroVector;
            for (const auto& Influence : Sample.Weights)
            {
                FTransform* Bone = WorldTransforms.Find(Influence.Bone);
                if (!Bone)
                    Bone = &WorldTransforms.Add(Influence.Bone, Mesh->GetSocketTransform(Influence.Bone, RTS_World));
                WorldPoint += Bone->TransformPosition(Influence.Local) * Influence.Weight;
            }
            // Use the visible foot shape, rotated by the next authored ankle
            // increment and moved to the current planted target.
            const FVector Expected = Feet[Side].Goal + PhaseDelta.RotateVector(WorldPoint - AnkleWorld);
            const FSurface Surface = Trace(Expected, ReferenceFloor);
            if (!Surface.bValid || Surface.Point.Z > ReferenceFloor + Settings.MaxStepHeight) continue;
            const float Error = float(Surface.Point.Z - Expected.Z);
            if (!Lift || Error > Lift.GetValue()) Lift = Error;
        }
        return Lift;
    }

    void AdjustDescentSole(int32 Side, FName Ankle, float ReferenceFloor, bool bIncludeRearHeel,
        bool bPredictPlantedOrientation, bool bUseRenderedSole)
    {
        FFoot& Foot = Feet[Side];
        const FQuat VisibleFoot = Mesh->GetSocketTransform(Ankle, RTS_World).GetRotation();
        const FQuat SourceFoot = Reference->GetSocketTransform(Ankle, RTS_World).GetRotation();
        const FQuat PhaseDelta = SourceFoot * Foot.PreviousSoleSource.Inverse();
        const bool bCanPredict = bPredictPlantedOrientation && Foot.bHasPreviousSoleSource
            && PhaseDelta.AngularDistance(FQuat::Identity) <= FMath::DegreesToRadians(30.);
        Foot.PreviousSoleSource = SourceFoot;
        Foot.bHasPreviousSoleSource = true;
        if (Rig.SoleEnvelopeCm.IsEmpty())
        {
            const FQuat Delta = bCanPredict ? PhaseDelta.GetNormalized() : FQuat::Identity;
            if (const TOptional<float> Lift = RenderedDescentLift(Side, Ankle, Delta, ReferenceFloor))
                Foot.Goal.Z += FMath::Max(-1.f, Lift.GetValue() + .15f);
            return;
        }
        auto RequiredLift = [&](const FQuat& Rotation)
        {
            float Lift = -BIG_NUMBER;
            auto CheckPoint = [&](const FVector& Offset)
            {
                const FVector Point = Foot.Goal + Rotation.RotateVector(Offset);
                const FSurface Surface = Trace(Point, ReferenceFloor);
                if (Surface.bValid && Surface.Point.Z <= ReferenceFloor + Settings.MaxStepHeight)
                    Lift = FMath::Max(Lift, float(Surface.Point.Z - Point.Z));
            };
            for (const FVector& Offset : Rig.SoleEnvelopeCm) CheckPoint(Offset);
            if (bIncludeRearHeel)
                for (const FVector& Offset : Rig.RearHeelEnvelopeCm) CheckPoint(Offset);
            return Lift;
        };
        if (bCanPredict)
        {
            // Transfer only the next source rotation increment to the already
            // adapted visible foot. Permit up to one centimetre of settling
            // to counter the nominal ankle-height offset on planted contacts.
            const FQuat RotationDelta = PhaseDelta.GetNormalized();
            const float Lift = RequiredLift((RotationDelta * VisibleFoot).GetNormalized());
            if (Lift > -BIG_NUMBER)
            {
                const float EnvelopeLift = FMath::Max(-1.f, Lift + .1f);
                float MeshCorrection = 0.f;
                if (bUseRenderedSole)
                {
                    // Limit changes to the tread-clearance envelope. The
                    // planted foot may roll across a riser edge between ticks.
                    if (const TOptional<float> MeshLift = RenderedDescentLift(Side, Ankle, RotationDelta, ReferenceFloor))
                        MeshCorrection = FMath::Clamp(MeshLift.GetValue() + .15f - EnvelopeLift, -.55f, .35f);
                }
                Foot.Goal.Z += EnvelopeLift + MeshCorrection;
            }
        }
        else Foot.Goal.Z += FMath::Max(0.f, FMath::Max(RequiredLift(VisibleFoot), RequiredLift(SourceFoot)));
    }

    FSurface FitTreadFootprint(const FSurface& Surface, const FVector& Forward, float ToeReach, float HeelReach) const
    {
        if (!Surface.bValid || ToeReach <= 0.f) return Surface;
        const float Top = Surface.Point.Z;
        constexpr float EdgePadding = 1.f;
        for (int32 Delta = 0; Delta <= 14; ++Delta)
        {
            for (const float Sign : {-1.f, 1.f})
            {
                if (Delta == 0 && Sign > 0.f) continue;
                const FVector Point = Surface.Point + Forward * (Delta * Sign);
                const FSurface Ankle = Trace(Point, Top);
                const FSurface Toes = Trace(Point + Forward * (ToeReach + EdgePadding), Top);
                const FSurface Heel = Trace(Point - Forward * (HeelReach + EdgePadding), Top);
                if (Ankle.bValid && Toes.bValid && Heel.bValid && FMath::Abs(Ankle.Point.Z-Top) < .5f &&
                    Toes.Point.Z <= Top + .5f && Heel.Point.Z <= Top + .5f)
                    return Ankle;
            }
        }
        return FSurface();
    }

    void UpdateFoot(int32 Index, const FPhase& Phase, const FVector& Source, const FVector& Hip,
        const FVector& Forward, float HalfCycle, float GroundOffset, float SourceLift, float LegLength,
        float ToeReach, float HeelReach, float Rate, float Dt)
    {
        FFoot& Foot = Feet[Index];
        const FFoot& Other = Feet[1 - Index];
        const bool bWasPlanted = Foot.bPlanted;
        const FPlan PreviousPlan = Foot.Plan;
        const auto* Movement = Character->GetCharacterMovement();
        const float FloorZ = Movement->CurrentFloor.IsWalkableFloor()
            ? Movement->CurrentFloor.HitResult.ImpactPoint.Z : Source.Z;
        const FSurface UnderFoot = Trace(Source, FloorZ);
        auto CurrentTrace = [&](const FVector& Point) { return Trace(Point, FloorZ); };
        const bool ValidContact = UnderFoot.bValid && (!Settings.bAllowNarrowCross || FootprintFits(UnderFoot,Forward,Settings,CurrentTrace));
        if (!Foot.bInitialized)
        {
            Foot.bInitialized = true;
            Foot.bWasContact = Phase.bContact;
            if (Phase.bContact && ValidContact && FMath::Abs(Source.Z - UnderFoot.Point.Z - GroundOffset) < 25.0f)
                {
                FPlan Initial;
                Initial.bValid = true;
                Initial.Surface = UnderFoot;
                Initial.StepDistance = FMath::Max(0.0f, static_cast<float>(FVector::DotProduct(UnderFoot.Point - Hip, Forward)));
                Initial.StepHeight = UnderFoot.Point.Z - FloorZ;
                Initial.Terrain = Initial.StepHeight >= Settings.MinStepHeight ? ETerrain::Up : ETerrain::Flat;
                const FSurface BodyFloor = Trace(Hip, FloorZ);
                if (BodyFloor.bValid)
                {
                    auto InitialTrace = [&](const FVector& Point) { return Trace(Point, FloorZ); };
                    Initial = ConstrainUpLanding(Initial, BodyFloor.Point, Hip, Forward, LegLength, GroundOffset, 0.0f,
                        FMath::Clamp(RequestedSpeed * HalfCycle, 24.0f, 55.0f), Settings, InitialTrace);
                }
                if (Initial.bValid)
                {
                    const FSurface Landing = FitTreadFootprint(Initial.Surface, Forward, ToeReach, HeelReach);
                    if (Landing.bValid)
                    {
                        AnchorTo(Foot, Landing, GroundOffset);
                        bAscendingContact |= Initial.Terrain == ETerrain::Up;
                    }
                }
            }
            else
            {
                Foot.SwingStart = Source;
                Foot.Goal = Source;
                Foot.SwingStartPhase = Phase.Swing;
                Foot.SwingStartLift = SourceLift;
            }
        }
        if (Foot.bPlanted)
        {
            if (Foot.Base.IsValid()) Foot.Anchor = Foot.Base->GetComponentTransform().TransformPosition(Foot.LocalAnchor);
            // v06 has short gaps between its authored contact curves. Keep the
            // supporting foot down until the opposite foot has really landed.
            const bool bBodyReady = Other.Plan.Terrain == ETerrain::Up ||
                CanTransferDown(Hip, Other.Anchor, Forward, FMath::Max(Other.Plan.StepDistance, 24.0f));
            if (!Phase.bContact && !Foot.bSettling && Other.bPlanted && !Other.bSettling && bBodyReady)
            {
                Foot.bPlanted = false;
                Foot.SwingStart = Foot.Anchor;
                Foot.SwingStartPhase = Phase.Swing;
                Foot.SwingStartLift = SourceLift;
                Foot.Plan = FPlan();
                Foot.SwingElapsed = 0.f;
                Foot.RetimedSwingDuration = 0.f;
            }
            else Foot.Goal = Foot.Anchor;
        }

        if (!Foot.bPlanted)
        {
            if (!Foot.Plan.bValid && !Phase.bContact)
            {
                FVector Support = Other.bPlanted ? Other.Anchor : (UnderFoot.bValid ? UnderFoot.Point : Source);
                if (Other.bPlanted) Support.Z -= GroundOffset;
                auto SurfaceTrace = [&](const FVector& Point) { return Trace(Point, Support.Z); };
                float Stride = FMath::Clamp(RequestedSpeed * HalfCycle, 24.0f, 55.0f);
                // Carry the measured descending tread spacing onto the bottom
                // landing. Expanding to the flat gait stride before the capsule
                // has left the stairs can put the landing beyond the leg reach.
                if (Other.Plan.bValid && Other.Plan.Terrain == ETerrain::Down)
                    Stride = FMath::Min(Stride, Other.Plan.StepDistance);
                Foot.Plan = FFootPlacementPolicy::FindLanding(Support, Hip, Forward, Stride, Settings, SurfaceTrace,
                    bAscendingContact && !bDescending);
                if (Foot.Plan.bValid && Settings.bAllowNarrowCross)
                {
                    if (!PrepareCrossSwing(Foot.Plan, Foot.SwingStart-FVector(0,0,GroundOffset), Forward, Settings, SurfaceTrace))
                        Foot.Plan = FPlan();
                }
                if (Foot.Plan.bValid && Foot.Plan.Terrain == ETerrain::Up)
                {
                    const float Remaining = FMath::Min(Phase.Remaining, HalfCycle);
                    const float EntrySpeed = FMath::Max(0.0f, static_cast<float>(FVector::DotProduct(Character->GetVelocity(), Forward)));
                    const float ContactSpeed = FMath::Min(RequestedSpeed, Foot.Plan.StepDistance / HalfCycle);
                    const float Travel = Remaining * FMath::Min(ContactSpeed, EntrySpeed + Movement->GetMaxAcceleration() * Remaining * 0.5f) * 0.8f;
                    Foot.Plan = ConstrainUpLanding(Foot.Plan, Support, Hip, Forward, LegLength, GroundOffset, Travel, Stride,
                        Settings, SurfaceTrace, !bAscendingContact);
                }
                if (Foot.Plan.bValid && !HasMoveIntent() &&
                    Foot.Plan.Terrain == ETerrain::Flat && UnderFoot.bValid)
                {
                    // At rest retain the current lane/contact instead of walking
                    // the feet ahead of an unmoving capsule on each loop.
                    Foot.Plan.Surface = UnderFoot;
                }
                if (Foot.Plan.bValid && ToeReach > 0.f)
                {
                    const FSurface Landing = FitTreadFootprint(Foot.Plan.Surface, Forward, ToeReach, HeelReach);
                    Foot.Plan.bValid = Landing.bValid;
                    if (Landing.bValid)
                    {
                        Foot.Plan.StepDistance = FMath::Max(1.f, Foot.Plan.StepDistance +
                            float(FVector::DotProduct(Landing.Point-Foot.Plan.Surface.Point, Forward)));
                        Foot.Plan.Surface = Landing;
                    }
                }
                if (Foot.Plan.bValid)
                {
                    // Delayed unloading can leave only a few source frames
                    // to move a foot a full stride. Reserve enough time for
                    // the actual distance and the peak speed of SmoothStep.
                    constexpr float MaxSwingSpeedCmPerSec = 240.f;
                    const float Travel = FVector::Dist2D(Foot.SwingStart, Foot.Plan.Surface.Point);
                    const float MinDuration = 1.5f * Travel / MaxSwingSpeedCmPerSec;
                    Foot.RetimedSwingDuration = MinDuration > Phase.Remaining / Rate ? MinDuration : 0.f;
                    Foot.SwingElapsed = 0.f;
                }
            }
            // Release an existing support only once a new landing is valid.
            // An unsuccessful scan can then be retried with both contacts
            // intact instead of stopping forward motion for a missing plan.
            if (bWasPlanted && !Foot.Plan.bValid)
            {
                Foot.bPlanted = true;
                Foot.Plan = PreviousPlan;
                Foot.Goal = Foot.Anchor;
                Foot.bWasContact = Phase.bContact;
                return;
            }
            if (Foot.Plan.bValid)
            {
                const FVector Landing = Foot.Plan.Surface.Point + FVector(0, 0, GroundOffset);
                const float Progress = SwingProgress(Foot, Phase);
                const float Travel = SmoothStep(Progress);
                Foot.Goal = FMath::Lerp(Foot.SwingStart, Landing, Travel);
                // Retain v06's accepted lift/fast-descent envelope. Only the
                // landing baseline and additional riser clearance are adapted.
                const float ExtraClearance = FMath::Max(0.0f, static_cast<float>(Landing.Z - Foot.SwingStart.Z)) * 0.35f;
                const float LiftScale = 1.0f + ExtraClearance / SourceLiftRange[Index];
                if (!Phase.bContact)
                    Foot.Goal.Z += FMath::Max(0.0f, SourceLift - Foot.SwingStartLift * (1.0f - Travel)) * LiftScale;
                if (!Phase.bContact && Foot.Plan.bCrossing)
                {
                    const float Length = FVector::DotProduct(Landing-Foot.SwingStart,Forward);
                    const float Required = CrossSwingLift(Foot.Plan, Length*Travel, Length, Settings);
                    Foot.Goal.Z = FMath::Max(Foot.Goal.Z, FMath::Lerp(Foot.SwingStart.Z,Landing.Z,Travel)+Required);
                }
                Foot.bHasGoal = true;
                if (Phase.bContact && Progress >= 1.f)
                {
                    FSurface Check = Trace(Landing, Foot.Plan.Surface.Point.Z);
                    auto CheckTrace = [&](const FVector& Point) { return Trace(Point, Foot.Plan.Surface.Point.Z); };
                    if (ToeReach > 0.f) Check = FitTreadFootprint(Check, Forward, ToeReach, HeelReach);
                    const bool bFits = Check.bValid && (ToeReach > 0.f || FootprintFits(Check, Forward, Settings, CheckTrace));
                    if (bFits &&
                        FMath::Abs(Check.Point.Z - Foot.Plan.Surface.Point.Z) < Settings.HeightTolerance)
                    {
                        AnchorTo(Foot, Check, GroundOffset);
                        bAscendingContact |= Foot.Plan.Terrain == ETerrain::Up;
                        ++ContactCount[Index];
                        ContactFrame[Index] = GFrameCounter;

                    }
                    else
                    {
                        Foot.Plan = FPlan();
                        Foot.bHasGoal = false;
                    }
                }
                if (!Foot.bPlanted) Foot.SwingElapsed += Dt;
            }
            else if (Phase.bContact && ValidContact &&
                FMath::Abs(Source.Z - UnderFoot.Point.Z - GroundOffset) < 10.0f)
            {
                const FSurface Landing = FitTreadFootprint(UnderFoot, Forward, ToeReach, HeelReach);
                if (Landing.bValid) AnchorTo(Foot, Landing, GroundOffset);
            }
        }
        Foot.bWasContact = Phase.bContact;
    }

    void Apply(UAnimInstance* Anim, FLocomotionIKState& State, const FVector Sources[2], float Alpha,
        const float* GoalAlphas = nullptr, const float* PelvisOverride = nullptr,
        const FVector* GoalPositions = nullptr)
    {
        const FVector LeftGoal = GoalPositions ? GoalPositions[0] : Feet[0].bHasGoal ? Feet[0].Goal : Sources[0];
        const FVector RightGoal = GoalPositions ? GoalPositions[1] : Feet[1].bHasGoal ? Feet[1].Goal : Sources[1];
        State.LeftStairOffset = Mesh->GetComponentTransform().InverseTransformVector(LeftGoal - Sources[0]);
        State.RightStairOffset = Mesh->GetComponentTransform().InverseTransformVector(RightGoal - Sources[1]);
        State.LeftStairAlpha = GoalPositions || Feet[0].bHasGoal ? (GoalAlphas ? GoalAlphas[0] : Alpha) : 0.f;
        State.RightStairAlpha = GoalPositions || Feet[1].bHasGoal ? (GoalAlphas ? GoalAlphas[1] : Alpha) : 0.f;
        State.bLeftStairPlanted = Feet[0].bPlanted;
        State.bRightStairPlanted = Feet[1].bPlanted;
        State.LeftLockedGroundZ = Feet[0].Anchor.Z - State.StairGroundOffset;
        State.RightLockedGroundZ = Feet[1].Anchor.Z - State.StairGroundOffset;
        State.bStairReferenceReady = Reference.IsValid();
        if (auto* Terrain = Cast<UEgoTerrainAnimInstance>(Anim))
        {
            Terrain->bWorldFootTargets = true;
        }
        FString Error;
        SetAnimBoolVariable(Anim, TEXT("enableFootIK"), true, Error);
        const auto* Auto = Character->FindComponentByClass<UHumanoidLocomotionComponent>();
        const bool Automatic = Auto && Auto->Status.Enabled;
        // FootIKAlpha drives both the whole IKfoot node and the pelvis goal.
        // Fading it as well as individual goals squares the weight and removes
        // the walk pelvis baseline mid-transition. Keep the solver active.
        SetAnimFloatVariable(Anim, TEXT("footIKAlpha"), Automatic ? 1.f : Alpha, Error);
        FVector PelvisOffset = Mesh->GetComponentTransform().InverseTransformVector(PelvisPlanar + FVector(0, 0, PelvisOverride ? *PelvisOverride : Pelvis));
        if (Automatic && !PelvisOverride) PelvisOffset = FMath::Lerp(FVector(0,0,-10), PelvisOffset, Alpha);
        AppliedPelvisWorld = Mesh->GetComponentTransform().TransformVector(PelvisOffset);
        SetAnimVectorVariable(Anim, TEXT("pelvisIKOffset"), PelvisOffset, Error);
        AppliedAlpha = Alpha;
        SetAnimVectorVariable(Anim, TEXT("leftAnkleIKOffset"), LeftGoal, Error);
        SetAnimVectorVariable(Anim, TEXT("rightAnkleIKOffset"), RightGoal, Error);
        SetAnimFloatVariable(Anim, TEXT("leftFootIKAlpha"), State.LeftStairAlpha, Error);
        SetAnimFloatVariable(Anim, TEXT("rightFootIKAlpha"), State.RightStairAlpha, Error);
    }

    bool AlignExit(UAnimSequence* Walk, float& Time)
    {
        if (!bExitLandingReady || ExitSupport == INDEX_NONE || !Walk || !Reference.IsValid() ||
            !Mesh.IsValid() || Walk->GetPlayLength() <= 0.f) return false;
        const FName Ankles[2] = {Rig.Left.Ankle, Rig.Right.Ankle};
        constexpr int32 Count = 128;
        FVector SampleFeet[Count][2];
        float MinForward[2] = {BIG_NUMBER, BIG_NUMBER};
        float MaxForward[2] = {-BIG_NUMBER, -BIG_NUMBER};
        // The authored walk has ankle/heel roll throughout stance. Fore/aft
        // extrema relative to pelvis identify transfer without false lift-offs.
        const FVector Forward = Mesh->GetComponentTransform().InverseTransformVectorNoScale(Heading());
        Reference->SetAnimation(Walk);
        for (int32 S = 0; S < Count; ++S)
        {
            const float At = Walk->GetPlayLength() * S / Count;
            Reference->SetPosition(At, false);
            Reference->TickAnimation(0.f, false);
            Reference->RefreshBoneTransforms();
            const FVector Root = Reference->GetBoneLocation(Rig.Pelvis, EBoneSpaces::ComponentSpace);
            for (int32 I = 0; I < 2; ++I)
            {
                const FVector P = Reference->GetBoneLocation(Ankles[I], EBoneSpaces::ComponentSpace);
                const FVector RootWorld = Mesh->GetComponentTransform().TransformPosition(Root);
                const FVector Center = Character->GetActorLocation();
                SampleFeet[S][I] = Mesh->GetComponentTransform().TransformPosition(P) +
                    FVector(Center.X - RootWorld.X, Center.Y - RootWorld.Y, 0);
                const float Along = FVector::DotProduct(P - Root, Forward);
                if (Along < MinForward[I]) { MinForward[I] = Along; ExitLiftPhase[I] = At; }
                if (Along > MaxForward[I]) { MaxForward[I] = Along; ExitLandPhase[I] = At; }
            }
        }
        const int32 Swing = 1 - ExitSupport;
        const float Length = Walk->GetPlayLength();
        auto Ahead = [Length](float From, float To) { return FMath::Fmod(To - From + Length, Length); };
        const float OriginalTime = Time;
        float BestScore = BIG_NUMBER;
        float SampleRate = 1.f, SampleTime = 0.f;
        UAnimSequence* ActiveSequence = nullptr;
        UHumanoidLocomotionComponent::MotionSample(Mesh->GetAnimInstance(), ActiveSequence, SampleTime, SampleRate);
        const float EffectiveRate = SampleRate * Walk->RateScale * Mesh->GlobalAnimRateScale;
        for (int32 S = 0; S < Count; ++S)
        {
            const float At = Length * S / Count;
            const FVector IncomingVelocity = Character->GetVelocity() +
                (SampleFeet[(S+1)%Count][Swing] - SampleFeet[(S+Count-1)%Count][Swing]) *
                (EffectiveRate * Count / (2.f*Length));
            const float Score = EgoMotion::FTransitionPolicy::PhaseScore(ExitStartGoals, SampleFeet[S],
                ExitSupport, At, Length, ExitLiftPhase, ExitLandPhase, IncomingVelocity);
            if (Score < BestScore) { BestScore = Score; Time = At; }
        }
        UE_LOG(LogTemp, Display, TEXT("[StairExit] phase refinement from=%.3f to=%.3f score=%.3f"),
            OriginalTime, Time, BestScore);
        bExitInitialized = true;
        bExitComplete = false;
        ExitTargetSequence = Walk;
        ExitStartPelvis = AppliedPelvisWorld.Z;
        ExitStartPelvisPlanar = FVector(AppliedPelvisWorld.X, AppliedPelvisWorld.Y, 0);
        Pelvis = ExitStartPelvis;
        UE_LOG(LogTemp, Display, TEXT("[StairExit] blend-only support=%s phase=%.3f"),
            ExitSupport == 0 ? TEXT("left") : TEXT("right"), Time);
        return true;
    }

    void ApplyExit(UAnimInstance* Anim, FLocomotionIKState& State, float Dt, float StairWeight)
    {
        UAnimSequence* Walk = nullptr;
        float Time = 0.f, Rate = 1.f;
        const bool HasWalk = UHumanoidLocomotionComponent::MotionSample(Anim, Walk, Time, Rate)
            && Walk && Walk == ExitTargetSequence.Get() && Reference.IsValid();
        const FName Ankles[2] = {Rig.Left.Ankle, Rig.Right.Ankle};
        const FName Hips[2] = {Rig.Left.Hip, Rig.Right.Hip};
        const FName Knees[2] = {Rig.Left.Knee, Rig.Right.Knee};
        const FVector Sources[2] = {Mesh->GetBoneLocation(Ankles[0]), Mesh->GetBoneLocation(Ankles[1])};
        if (!HasWalk || !bExitInitialized)
        {
            Apply(Anim, State, Sources, 1.f);
            return;
        }
        const float Length = Walk->GetPlayLength();
        const float EffectiveRate = Rate * Walk->RateScale * Mesh->GlobalAnimRateScale;
        const float ActiveDt = EffectiveRate > UE_SMALL_NUMBER ? Dt : 0.f;
        const float Advance = Mesh->ShouldTickPose() ? Dt * EffectiveRate : 0.f;
        const float Phase = FMath::Fmod(Time + Advance, Length);
        PelvisPlanar = ExitStartPelvisPlanar * StairWeight;
        Reference->SetPosition(Phase, false);
        Reference->TickAnimation(0.f, false);
        Reference->RefreshBoneTransforms();
        // Warm the existing walk offset state during the handoff using its
        // unchanged ground-offset update. Switching mode must not suddenly
        // enable an uninitialized additive foot correction.
        FVector* WalkOffsets[2] = {&State.LeftWalkOffset, &State.RightWalkOffset};
        const float WalkBlend = State.WalkInterpSpeed <= 0.f ? 1.f : 1.f - FMath::Exp(-State.WalkInterpSpeed * ActiveDt);
        FVector WalkGoals[2];
        for (int32 I = 0; I < 2; ++I)
        {
            FHitResult Hit;
            FVector Offset = FVector::ZeroVector;
            if (TraceWalkGround(Character->GetWorld(), Character.Get(), Sources[I], Hit) && Hit.ImpactNormal.Z >= .7f)
                Offset = Mesh->GetComponentTransform().InverseTransformVector(
                    FVector(0, 0, Hit.ImpactPoint.Z + State.WalkGroundOffset - Sources[I].Z));
            *WalkOffsets[I] = FMath::Lerp(*WalkOffsets[I], Offset, WalkBlend);
            // Match CR_HeadControl's pelvis centering. The source walk moves
            // its pelvis through the clip; retaining that translation doubles
            // the character displacement and jumps at the loop boundary.
            const FVector Root = Reference->GetBoneLocation(Rig.Pelvis);
            const FVector Center = Character->GetActorLocation();
            WalkGoals[I] = Reference->GetBoneLocation(Ankles[I]) + FVector(Center.X - Root.X, Center.Y - Root.Y, 0)
                + Mesh->GetComponentTransform().TransformVector(*WalkOffsets[I]);
        }
        float Lower = -Settings.MaxPelvisDown;
        float Upper = Settings.MaxPelvisUp;
        const int32 ClearanceMode = SwingToeClearance.GetValueOnGameThread();
        const auto* Movement = Character->GetCharacterMovement();
        const float FloorZ = Movement->CurrentFloor.HitResult.ImpactPoint.Z;
        for (int32 I = 0; I < 2; ++I)
        {
            // Share the native animation blend exactly. Once its source
            // weight reaches zero, no stair foot target can affect walk.
            Feet[I].Goal = EgoMotion::FTransitionPolicy::BlendGoal(ExitStartGoals[I], WalkGoals[I], StairWeight);
            Feet[I].bPlanted = false;
            const bool bIncomingSupport = I == ExitSupport &&
                GroundContact(State, Walk, Rig, I, Phase);
            const FSurface Support = bIncomingSupport ? Trace(ExitStartGoals[I], FloorZ) : FSurface{};
            const bool bKeepSupport = Support.bValid && FMath::Abs(Support.Point.Z - FloorZ) <= Settings.HeightTolerance
                && FVector::DistSquared2D(Sources[I], ExitStartGoals[I]) < FMath::Square(12.f);
            if (bKeepSupport)
            {
                Feet[I].Goal.X = ExitStartGoals[I].X;
                Feet[I].Goal.Y = ExitStartGoals[I].Y;
            }
            if (ClearanceMode >= 2 && (I != ExitSupport || ClearanceMode >= 3))
            {
                LiftFootGoal(I, Feet[I].Goal, Reference->GetBoneLocation(Ankles[I]),
                    Feet[I].Goal.Z - State.StairGroundOffset, Rig.ForefootExtensionCm, ClearanceMode >= 4 ? Rig.SoleDepthCm : .6f);
            }
            if (StairWeight <= .001f)
                State.GroundFeet[I] = {Feet[I].Goal, 1.f, bKeepSupport, Feet[I].Goal};
            // Keep both the held contact and the compensated first swing in
            // reach. A pelvis timer alone cannot enforce either constraint.
            const FVector Hip = Mesh->GetBoneLocation(Hips[I]);
            const FVector Knee = Mesh->GetBoneLocation(Knees[I]);
            const float LegLength = (FVector::Distance(Hip, Knee) + FVector::Distance(Knee, Sources[I])) * .96f;
            ReachInterval(Hip - AppliedPelvisWorld + PelvisPlanar, Feet[I].Goal, LegLength, Lower, Upper);
        }
        const float Desired = FMath::Lerp(WalkPelvisOffsetCm, ExitStartPelvis, StairWeight);
        Pelvis = Desired;
        if (Lower <= Upper && StairWeight > .001f)
            Pelvis += (FMath::Clamp(Pelvis, Lower, Upper) - Pelvis) * StairWeight;
        Pelvis = FMath::Clamp(Pelvis, -Settings.MaxPelvisDown, Settings.MaxPelvisUp);
        bExitComplete = StairWeight <= .001f;
        if (ClearanceMode >= 3 && bExitComplete)
        {
            // Carry only the extra clearance into the first additive walk
            // pose. The walk state already supplies the pelvis offset.
            for (int32 I = 0; I < 2; ++I)
            {
                const double Lift = Feet[I].Goal.Z - WalkGoals[I].Z;
                *WalkOffsets[I] += Mesh->GetComponentTransform().InverseTransformVector(FVector(0, 0, Lift));
            }
        }
        const float GoalAlphas[2] = {1.f, 1.f};
        Apply(Anim, State, Sources, StairWeight, GoalAlphas, &Pelvis);
    }

    virtual void ExecuteTick(float DeltaSeconds, ELevelTick TickType, ENamedThreads::Type,
        const FGraphEventRef&) override
    {
        if (bDeactivated || !Character.IsValid() || !Mesh.IsValid() || TickType == LEVELTICK_ViewportsOnly) return;
        UAnimInstance* Anim = Mesh->GetAnimInstance();
        int64 Mode = 0;
        if (!Anim || !GetAnimIntegerVariable(Anim, TEXT("LocomotionMode"), Mode)) return;
        if (Mode != 1)
        {
            // Remove absolute targets before the first non-stair pose evaluates.
            RestoreBlueprintGoalSpaces(CharacterName);
            return;
        }
        FScopeLock Lock(&LocomotionIKStatesCS);
        FLocomotionIKState* State = LocomotionIKStates.FindByPredicate([&](const FLocomotionIKState& Entry) { return Entry.CharacterName == CharacterName; });
        if (!State) return;
        Mesh->HandleExistingParallelEvaluationTask(true, true);
        const auto* Automatic = Character->FindComponentByClass<UHumanoidLocomotionComponent>();
        const float IKBlend = Automatic && Automatic->Status.Enabled ? Automatic->Status.StairBlend : 1.f;
        if (Automatic && Automatic->Status.Enabled && Automatic->IsTurningOnStairs())
        {
            PreviousPelvisZ.Reset();
            for (FFoot& Foot : Feet) { Foot.PreviousGoalZ.Reset(); Foot.bSettling = false; }
            ApplyTurn(Anim, *State, DeltaSeconds, *Automatic);
            return;
        }
        if (bTurning)
        {
            if (TurnSwing != INDEX_NONE && TurnLanding.bValid)
            {
                // Complete the last short swing before v06 resumes.
                AnchorTo(Feet[TurnSwing], TurnLanding, CurrentGroundOffset);
            }
            bTurning = false;
            for (FFoot& Foot : Feet) { Foot.bWasContact = true; Foot.Plan = FPlan(); }
            PreviousTime = -1.f;
        }
        if (Automatic && Automatic->Status.Enabled && Automatic->IsExitingStairs())
        {
            PreviousPelvisZ.Reset();
            for (FFoot& Foot : Feet) { Foot.PreviousGoalZ.Reset(); Foot.bSettling = false; }
            ApplyExit(Anim, *State, DeltaSeconds, IKBlend);
            LastTickFrame = GFrameCounter;
            return;
        }
        FAnimNode_SequencePlayer* Player = FindPlayer(Anim);
        UAnimSequence* Sequence = Player ? Cast<UAnimSequence>(Player->GetSequence()) : nullptr;
        float SourceTime = Player ? Player->GetAccumulatedTime() : 0.f;
        float SourceRate = Player ? Player->GetPlayRate() / FMath::Max(Player->GetPlayRateBasis(), 0.001f) : 1.f;
        if (const auto* Auto = Character->FindComponentByClass<UHumanoidLocomotionComponent>(); Auto && Auto->Status.Enabled)
        {
            // The automatic AnimBP uses Motion Matching, not the legacy sequence player.
            // A blended transition can still report the previous walking asset.
            if (!UHumanoidLocomotionComponent::MotionSample(Anim, Sequence, SourceTime, SourceRate) ||
                !Auto->IsStairSequence(Sequence)) return;
        }
        // Do not change additive walk goals to world coordinates until an actual
        // stair source is available and world targets can be written this tick.
        if (!BindWorldFootGoals(CharacterName, Anim, Rig))
        {
            if (!bWarned) UE_LOG(LogTemp, Warning, TEXT("[StairIK] Could not bind both IKfoot ankle goals on %s"), *CharacterName.ToString());
            bWarned = true;
            return;
        }
        FVector Sources[2] = {FVector::ZeroVector, FVector::ZeroVector};
        if (!Sequence || !PrepareReference(Sequence, *State))
        {
            if (!bWarned) UE_LOG(LogTemp, Warning, TEXT("[StairIK] %s requires an active stair sequence."), *CharacterName.ToString());
            bWarned = true;
            ClearContacts();
            Apply(Anim, *State, Sources, 0.0f);
            return;
        }
        // A preceding turn or exit sampler may have used this hidden reference.
        Reference->SetAnimation(Sequence);
        UCharacterMovementComponent* Movement = Character->GetCharacterMovement();
        const FVector Location = Character->GetActorLocation();
        if ((!PreviousActorLocation.IsNearlyZero() && FVector::DistSquared(Location, PreviousActorLocation) > FMath::Square(150.0f)) ||
            !Movement->IsMovingOnGround()) ClearContacts();
        PreviousActorLocation = Location;
        const float Rate = SourceRate * Sequence->RateScale * Mesh->GlobalAnimRateScale;
        if (Rate <= 0.0f || !Movement->IsMovingOnGround())
        {
            const auto* Auto = Character->FindComponentByClass<UHumanoidLocomotionComponent>();
            if (Rate <= 0.f && Movement->IsMovingOnGround() && Auto && Auto->Status.Enabled &&
                Feet[0].bHasGoal && Feet[1].bHasGoal)
            {
                // Paused navigation freezes the current MM pose without dropping
                // the established world-space stair support targets.
                Apply(Anim, *State, Sources, IKBlend);
                LastTickFrame = GFrameCounter;
                return;
            }
            ClearContacts();
            Apply(Anim, *State, Sources, 0.0f);
            return;
        }
        // This tick depends on CharacterMovement and precedes the visible mesh.
        // Sample the same phase the visible player will evaluate THIS frame.
        // CharacterMovement can already have ticked the pose for root motion.
        // Advance only when the visible mesh still has a pose tick this frame.
        const float Advance = Mesh->ShouldTickPose() ? DeltaSeconds * Rate : 0.0f;
        const float Time = FMath::Fmod(SourceTime + Advance, Sequence->GetPlayLength());
        Reference->SetPosition(Time, false);
        Reference->TickAnimation(0.0f, false);
        Reference->RefreshBoneTransforms();
        const FName Ankles[2] = {Rig.Left.Ankle, Rig.Right.Ankle};
        const FName Hips[2] = {Rig.Left.Hip, Rig.Right.Hip};
        const FName Knees[2] = {Rig.Left.Knee, Rig.Right.Knee};
        // The preceding control rig centers pelvis XY on the capsule. Match
        // that actual IK input pose when computing leg reach, rather than the
        // source animation's translating pelvis. Z retains the authored pose.
        const FVector ReferencePelvis = Reference->GetBoneLocation(Rig.Pelvis);
        const FVector RigPelvisXY(Location.X - ReferencePelvis.X, Location.Y - ReferencePelvis.Y, 0);
        FVector HipPositions[2];
        float Lengths[2];
        float Lifts[2];
        FPhase Phases[2];
        for (int32 I = 0; I < 2; ++I)
        {
            Sources[I] = Reference->GetBoneLocation(Ankles[I]);
            HipPositions[I] = Reference->GetBoneLocation(Hips[I]) + RigPelvisXY;
            const FVector Knee = Reference->GetBoneLocation(Knees[I]);
            // Leave a small knee bend and room for the preceding head/control
            // rig stage; a nearly straight leg otherwise loses its contact.
            Lengths[I] = (FVector::Distance(Reference->GetBoneLocation(Hips[I]), Knee) + FVector::Distance(Knee, Sources[I])) * 0.96f;
            const float Length = Sequence->GetPlayLength();
            Phases[I] = bAuthoredContactCurve[I] ? SamplePhase(Sequence, Rig.ContactCurve(I), Time)
                : SamplePhase(Length, Time, [&](float At)
            {
                return static_cast<bool>(SampledContact[I][FMath::RoundToInt(At / Length * ContactSamples)
                    % ContactSamples]);
            });
            Lifts[I] = Phases[I].bContact ? 0.0f : FMath::Max(0.0f,
                static_cast<float>(Reference->GetBoneLocation(Ankles[I], EBoneSpaces::ComponentSpace).Z) - SourceFloorZ[I]);
        }
        if (!FMath::IsNearlyEqual(Movement->MaxWalkSpeed, LastAppliedSpeed, 0.01f)) RequestedSpeed = Movement->MaxWalkSpeed;
        const float HalfCycle = Sequence->GetPlayLength() / (Rate * 2.0f);
        const FVector Forward = Heading();
        const float GroundOffset = State->StairGroundOffset;
        Settings.bAllowNarrowCross = Automatic && Automatic->IsCrossStepping();
        CurrentGroundOffset = GroundOffset;
        const int32 ClearanceMode = SwingToeClearance.GetValueOnGameThread();
        if (Automatic && Automatic->Status.Enabled)
        {
            if (Automatic->Status.Terrain == TEXT("Down"))
            {
                bDescending = true;
                bAscendingContact = false;
                DescentRiserHeight = FMath::Clamp(-Automatic->Status.StepHeight, 0.f, Settings.MaxStepHeight);
            }
            else if (Automatic->Status.Terrain == TEXT("Up"))
            {
                bDescending = false;
                DescentRiserHeight = 0.f;
            }
        }
        // The forward corridor can already be flat while the rear foot is
        // still carrying weight on the last tread.
        const bool bDescentClearance = ClearanceMode >= 6 && bDescending;
        // The capsule may still be supported by the upper tread while the
        // leading foot needs to reach the lower one. Use the measured rise
        // for the reach bound until the stair-to-walk handoff is complete.
        Settings.MaxPelvisDown = FSettings{}.MaxPelvisDown
            + (ClearanceMode >= 9 && bDescentClearance ? DescentRiserHeight : 0.f);
        // A flexed lower leg can extend behind the foot. Place a descending
        // contact far enough from the higher riser before locking the ankle.
        const bool bReserveRearSpace = ClearanceMode >= 8 && bDescentClearance;
        const FName Toes[2] = {Rig.Left.Toe, Rig.Right.Toe};
        float ToeReach[2] = {0.f, 0.f};
        if (ClearanceMode >= 2)
        {
            for (int32 I = 0; I < 2; ++I)
                if (Reference->GetBoneIndex(Toes[I]) != INDEX_NONE)
                    ToeReach[I] = float(FVector::Distance(Reference->GetBoneLocation(Toes[I]), Sources[I])) + Rig.ForefootExtensionCm;
        }
        // Initialize/contact the supporting side first, independent of left/right.
        const int32 First = Phases[1].bContact && !Phases[0].bContact ? 1 : 0;
        for (const int32 Index : {First, 1 - First})
        {
            if (!Feet[Index].bInitialized && State->GroundFeet[Index].Alpha > .95f && Movement->CurrentFloor.IsWalkableFloor())
            {
                const auto& WalkFoot = State->GroundFeet[Index];
                const float FloorZ = Movement->CurrentFloor.HitResult.ImpactPoint.Z;
                const FSurface Surface = Trace(WalkFoot.Anchor, FloorZ);
                if (Surface.bValid && FMath::Abs(Surface.Point.Z - FloorZ) <= Settings.HeightTolerance &&
                    FVector::DistSquared2D(WalkFoot.Anchor, Mesh->GetBoneLocation(Ankles[Index])) < FMath::Square(8.f))
                {
                    AnchorTo(Feet[Index], Surface, GroundOffset);
                    Feet[Index].bInitialized = true;
                }
            }
            const FVector Shin = Reference->GetBoneLocation(Knees[Index]) - Sources[Index];
            const float RearShin = FMath::Max(0.f, static_cast<float>(-FVector::DotProduct(Shin, Forward)));
            const float RiserFraction = FMath::Clamp(DescentRiserHeight / FMath::Max(1.f, static_cast<float>(Shin.Z)), 0.f, 1.f);
            const float HeelReach = bReserveRearSpace
                ? FMath::Max(Settings.FootHalfLength, HeelExtent[Index] + RearShin * RiserFraction)
                : Settings.FootHalfLength;
            UpdateFoot(Index, Phases[Index], Sources[Index], HipPositions[Index], Forward, HalfCycle,
                GroundOffset, Lifts[Index], Lengths[Index], ToeReach[Index], HeelReach, Rate, DeltaSeconds);
        }
        if (ClearanceMode)
        {
            for (int32 I = 0; I < 2; ++I)
            {
                FFoot& Foot = Feet[I];
                if (!Foot.bHasGoal)
                {
                    Foot.bHasPreviousSoleSource = false;
                    continue;
                }
                if (ClearanceMode >= 7 && bDescentClearance && (Foot.bPlanted || Foot.Plan.bValid))
                {
                    const float RefFloor = Foot.bPlanted ? Foot.Anchor.Z - GroundOffset
                        : FMath::Max(float(Foot.SwingStart.Z) - GroundOffset, float(Foot.Plan.Surface.Point.Z));
                    const bool bPredict = ClearanceMode >= 10 && Foot.bPlanted && IKBlend >= .999f;
                    AdjustDescentSole(I, Ankles[I], RefFloor, bReserveRearSpace, bPredict, ClearanceMode >= 11);
                    continue;
                }
                if (Foot.bPlanted)
                {
                    // Preserve the local support anchor and its horizontal lock.
                    // The rendered sole can extend below the locked ankle goal as the foot pitches.
                    if (ClearanceMode >= 4)
                        LiftFootGoal(I, Foot.Goal, Sources[I], Foot.Anchor.Z - GroundOffset,
                            Rig.ForefootExtensionCm, Rig.SoleDepthCm, bDescentClearance);
                }
                else if (Foot.Plan.bValid)
                {
                    const float RefFloor = FMath::Max(float(Foot.SwingStart.Z) - GroundOffset, float(Foot.Plan.Surface.Point.Z));
                    const bool bLiftHeel = bDescentClearance && SwingProgress(Foot, Phases[I]) < .12f;
                    LiftFootGoal(I, Foot.Goal, Sources[I], RefFloor, ClearanceMode >= 2 ? Rig.ForefootExtensionCm : 0.f,
                        ClearanceMode >= 4 ? Rig.SoleDepthCm : .6f, bLiftHeel);
                    if (ClearanceMode >= 5 && Foot.Plan.Terrain == ETerrain::Up)
                    {
                        // Add lift after the sole check so the freed rear leg
                        // can increase pelvis clearance on the first swing frame.
                        const float Progress = SwingProgress(Foot, Phases[I]);
                        const float EarlyLift = SmoothStep(FMath::Clamp((Progress + .1f) / .2f, 0.f, 1.f));
                        const float LandingFade = SmoothStep(FMath::Clamp((1.f - Progress) / .65f, 0.f, 1.f));
                        Foot.Goal.Z += 6.f * EarlyLift * LandingFade;
                    }
                }
            }
        }

        // Clearance can disappear in one tick as the heel clears a riser.
        // Apply new clearance immediately, but let go of it continuously.
        // Keep the other foot loaded until the lowered contact has settled.
        constexpr double MaxFootDropSpeed = 120.0;
        for (FFoot& Foot : Feet)
        {
            Foot.bSettling = false;
            if (Foot.bHasGoal)
            {
                const double RequestedZ = Foot.Goal.Z;
                if (Foot.PreviousGoalZ)
                    Foot.Goal.Z = FMath::Max(RequestedZ, *Foot.PreviousGoalZ - MaxFootDropSpeed * DeltaSeconds);
                Foot.PreviousGoalZ = Foot.Goal.Z;
                Foot.bSettling = Foot.bPlanted && Foot.Goal.Z - RequestedZ > 0.5;
            }
            else Foot.PreviousGoalZ.Reset();
        }

        // CR_HeadControl centers pelvis XY on the capsule. During descent,
        // shift the visible pelvis toward the lower foot as it accepts weight;
        // moving only down leaves the hip behind the foot and looks seated.
        float DesiredAdvance = 0.f;
        if (Automatic && Automatic->Status.Enabled && Automatic->Status.Terrain == TEXT("Down"))
        {
            for (int32 I=0; I<2; ++I)
            {
                const float DropWeight = FMath::Clamp(float(Feet[1-I].Goal.Z-Feet[I].Goal.Z)/18.f, 0.f, 1.f);
                const float Lead = FVector::DotProduct(Feet[I].Goal-HipPositions[I], Forward);
                DesiredAdvance = FMath::Max(DesiredAdvance, FMath::Clamp(Lead-20.f,0.f,12.f)*DropWeight);
            }
        }
        const float PreviousAdvance = FMath::Max(0.f, float(FVector::DotProduct(PelvisPlanar,Forward)));
        const float ProposedAdvance = FMath::FInterpTo(PreviousAdvance,DesiredAdvance,DeltaSeconds,10.f);
        const FVector Goals[2] = {Feet[0].Goal,Feet[1].Goal};
        PelvisPlanar = Forward * ConstrainPelvisAdvance(HipPositions,Goals,Lengths,Forward,ProposedAdvance,Settings);
        for (FVector& Hip : HipPositions) Hip += PelvisPlanar;

        float Lower = -Settings.MaxPelvisDown;
        float Upper = Settings.MaxPelvisUp;
        bool bReachable = true;
        bool bForwardCanRecover = true;
        float RequiredUpper = Settings.MaxPelvisUp;
        SpeedLimit = 55.0f / HalfCycle;
        for (int32 I = 0; I < 2; ++I)
        {
            const FFoot& Foot = Feet[I];
            if (Foot.bHasGoal)
            {
                float LegLower = -Settings.MaxPelvisDown;
                float LegUpper = Settings.MaxPelvisUp;
                const bool bLegReachable = ReachInterval(HipPositions[I], Foot.Goal, Lengths[I], LegLower, LegUpper);
                RequiredUpper = FMath::Min(RequiredUpper, LegUpper);
                Lower = FMath::Max(Lower, LegLower);
                Upper = FMath::Min(Upper, LegUpper);
                bReachable &= bLegReachable && Lower <= Upper;
                if (!bLegReachable)
                    bForwardCanRecover &= Foot.Plan.Terrain != ETerrain::Up &&
                        FVector::DotProduct(Foot.Goal - HipPositions[I], Forward) > 0.0f;
            }
            if (Foot.Plan.bValid)
                SpeedLimit = FMath::Min(SpeedLimit, Foot.Plan.StepDistance / HalfCycle);
        }
        const double SourcePelvisZ = ReferencePelvis.Z;
        // Carry the visible height forward in world space. Interpolating the
        // relative offset would immediately transmit capsule motion to the hip.
        const float PriorOffset = PreviousPelvisZ ? float(*PreviousPelvisZ - SourcePelvisZ) : Pelvis;
        if (bReachable)
        {
            const float Target = FMath::Clamp(0.0f, Lower, Upper);
            const float RateOfChange = Target < PriorOffset ? State->StairInterpSpeed * 1.5f : State->StairInterpSpeed;
            const float Blend = RateOfChange <= 0 ? 1.0f : 1.0f - FMath::Exp(-RateOfChange * DeltaSeconds);
            // A released trailing foot can expose the entire offset in one
            // tick. Limit the voluntary rebound before enforcing real reach.
            constexpr float PelvisTravelSpeedCmPerSec = 90.f;
            const float MaxTravel = PelvisTravelSpeedCmPerSec * DeltaSeconds;
            const float Travel = FMath::Clamp((Target - PriorOffset) * Blend, -MaxTravel, MaxTravel);
            Pelvis = FMath::Clamp(PriorOffset + Travel, Lower, Upper);
        }
        else
        {
            // A leading lower tread can be out of reach while the capsule still
            // overlaps the upper floor. Forward motion brings it into reach;
            // stopping here deadlocks the body while the animation marches on.
            // A stretched trailing leg still blocks further forward movement.
            if (!bForwardCanRecover) SpeedLimit = 0.0f;
            Pelvis = FMath::Clamp(FMath::Min(PriorOffset, RequiredUpper), -Settings.MaxPelvisDown, Settings.MaxPelvisUp);
        }
        PreviousPelvisZ = SourcePelvisZ + Pelvis;
        const bool bMissingPlan = (!Feet[0].bPlanted && !Feet[0].Plan.bValid) ||
            (!Feet[1].bPlanted && !Feet[1].Plan.bValid);
        if (bMissingPlan)
        {
            SpeedLimit = 0.f;
            // During entry the stair clip can start before either ankle has
            // acquired a contact. Approach on the current flat support only.
            // Once at the riser, require a valid foothold to continue.
            if (Automatic && Automatic->Status.Terrain == TEXT("Up") &&
                !Feet[0].bPlanted && !Feet[1].bPlanted && Movement->CurrentFloor.IsWalkableFloor())
            {
                const float Reserve = Settings.FootHalfLength + Settings.EdgeMargin;
                const float Distance = Automatic->Status.EdgeDistance - Reserve;
                if (Distance > 0.f)
                {
                    const float FloorZ = Movement->CurrentFloor.HitResult.ImpactPoint.Z;
                    const FSurface Approach = Trace(Location + Forward * Distance, FloorZ);
                    if (Approach.bValid && FMath::Abs(Approach.Point.Z - FloorZ) < Settings.HeightTolerance)
                        SpeedLimit = FMath::Min(24.f / HalfCycle, Distance / FMath::Max(DeltaSeconds, .001f));
                }
            }
        }
        LastAppliedSpeed = FMath::Min(RequestedSpeed, SpeedLimit);
        Movement->MaxWalkSpeed = LastAppliedSpeed;
        if (Debug.GetValueOnGameThread() > 1 && GFrameCounter % 15 == 0 && SpeedLimit <= UE_SMALL_NUMBER)
        {
            const FSurface Ground = Trace(Location, Movement->CurrentFloor.HitResult.ImpactPoint.Z);
            UE_LOG(LogTemp, Display, TEXT("[StairPlan] terrain=%s edge=%.1f request=%.1f limit=%.1f missing=%d reachable=%d recover=%d floor=%d trace=%d location=%s heading=%s"),
                Automatic ? *Automatic->Status.Terrain : TEXT("manual"), Automatic ? Automatic->Status.EdgeDistance : -1.f,
                RequestedSpeed, SpeedLimit, bMissingPlan, bReachable, bForwardCanRecover,
                Movement->CurrentFloor.IsWalkableFloor(), Ground.bValid,
                *Location.ToCompactString(), *Forward.ToCompactString());
        }
        float FootAlphas[2] = {IKBlend, IKBlend};
        if (bDescentClearance && IKBlend <= UE_SMALL_NUMBER)
        {
            // Preserve the last visible horizontal foot placement on the
            // first IK tick. The authored target belongs to the incoming
            // gait and may already be on a different tread.
            for (int32 I = 0; I < 2; ++I)
            {
                FFoot& Foot = Feet[I];
                if (!Foot.bHasGoal) continue;
                Foot.Goal = Mesh->GetBoneLocation(Ankles[I]);
                const float FootFloor = float(Foot.Goal.Z) - GroundOffset;
                LiftFootGoal(I, Foot.Goal, Sources[I], FootFloor, Rig.ForefootExtensionCm, Rig.SoleDepthCm, true);
                FootAlphas[I] = 1.f;
            }
        }
        FVector EntryGoals[2];
        for (int32 I = 0; I < 2; ++I)
        {
            EntryGoals[I] = Feet[I].bHasGoal ? Feet[I].Goal : Sources[I];
            FootAlphas[I] = Feet[I].bHasGoal ? FootAlphas[I] : 0.f;
            // Fade out the actual outgoing IK correction with its pose. A
            // world-locked foot can otherwise snap as the stair weight starts
            // at zero, even if both coordinate spaces are valid.
            const FGroundFootSupport& Walk = State->GroundFeet[I];
            const float WalkWeight = FMath::SmoothStep(0.f, 1.f, Walk.Alpha) *
                (1.f - FMath::Max(IKBlend, FootAlphas[I]));
            if (WalkWeight > UE_SMALL_NUMBER)
            {
                FootAlphas[I] += WalkWeight;
                EntryGoals[I] = FMath::Lerp(EntryGoals[I], Walk.WorldGoal, WalkWeight / FootAlphas[I]);
            }
        }
        Apply(Anim, *State, Sources, IKBlend, FootAlphas, nullptr, EntryGoals);
        LastTickFrame = GFrameCounter;
        PreviousTime = Time;
        if (Debug.GetValueOnGameThread())
        {
            for (int32 I = 0; I < 2; ++I)
            {
                const FFoot& Foot = Feet[I];
                const FColor Color = Foot.bPlanted ? FColor::Green : FColor::Yellow;
                if (Foot.bHasGoal) DrawDebugSphere(Character->GetWorld(), Foot.Goal, 3.0f, 8, Color, false, 0.05f);
                if (Foot.Plan.bValid) DrawDebugBox(Character->GetWorld(), Foot.Plan.Surface.Point,
                    FVector(Settings.FootHalfLength, Settings.FootHalfWidth, 1), Forward.Rotation().Quaternion(), FColor::Cyan, false, 0.05f);
                DrawDebugLine(Character->GetWorld(), HipPositions[I] + FVector(0, 0, Pelvis), Foot.Goal, Color, false, 0.05f);
            }
        }
    }
};

static TMap<FName, TUniquePtr<FExecutor>> Executors;

// FTickFunctionTask can still inspect a disabled tick and clear its task
// information in the current frame. Never delete its target from another tick.
static TArray<TUniquePtr<FExecutor>> RetiredExecutors;

static void Reset(FName Name, bool bKeepGroundGoals = false)
{
    if (TUniquePtr<FExecutor>* Executor = Executors.Find(Name))
    {
        (*Executor)->Deactivate(bKeepGroundGoals);
        RetiredExecutors.Add(MoveTemp(*Executor));
        Executors.Remove(Name);
    }
    if (!bKeepGroundGoals)
    {
        RestoreBlueprintGoalSpaces(Name);
    }
}

static void ResetAll()
{
    TArray<FName> Names;
    Executors.GetKeys(Names);
    for (FName Name : Names) Reset(Name);
    GoalSpaceStates.GetKeys(Names);
    for (FName Name : Names) RestoreBlueprintGoalSpaces(Name);
}

static void ReleaseRetired(UWorld* World)
{
    // UWorld broadcasts OnWorldPostActorTick after TickTaskManager::EndFrame.
    // Restrict reclamation to that world: another PIE world may still be ticking.
    RetiredExecutors.RemoveAll([World](const TUniquePtr<FExecutor>& Executor)
    {
        return !Executor->TickWorld.IsValid() || Executor->TickWorld.Get() == World;
    });
}

static void OnWorldCleanup(UWorld* World, bool, bool)
{
    TArray<FName> Names;
    for (const auto& Entry : Executors)
        if (Entry.Value->TickWorld.Get() == World) Names.Add(Entry.Key);
    for (FName Name : Names) Reset(Name);
    // Teardown normally occurs outside world ticking; otherwise the post-tick
    // delegate still owns reclamation. This also handles ending a paused PIE.
    if (!World->bInTick) ReleaseRetired(World);
}

static void Ensure(ACharacter* Character, USkeletalMeshComponent* Mesh, FLocomotionIKState& State)
{
    TUniquePtr<FExecutor>* Existing = Executors.Find(State.CharacterName);
    if (Existing && (*Existing)->Character.Get() == Character && (*Existing)->Mesh.Get() == Mesh)
    {
        (*Existing)->ObservePose();
        return;
    }
    if (!Character->GetWorld()->IsGameWorld()) return;
    if (Existing) Reset(State.CharacterName);
    auto Executor = MakeUnique<FExecutor>();
    Executor->Character = Character;
    Executor->TickWorld = Character->GetWorld();
    Executor->Mesh = Mesh;
    if (const auto* Automatic = Character->FindComponentByClass<UHumanoidLocomotionComponent>())
        Executor->Rig = Automatic->GetStairSkeleton();
    Executor->CharacterName = State.CharacterName;
    Executor->RequestedSpeed = Character->GetCharacterMovement()->MaxWalkSpeed;
    Executor->bCanEverTick = true;
    Executor->bStartWithTickEnabled = true;
    Executor->bRunOnAnyThread = false;
    Executor->TickGroup = TG_PrePhysics;
    Executor->EndTickGroup = TG_PrePhysics;
    Executor->AddPrerequisite(Character, Character->GetCharacterMovement()->PrimaryComponentTick);
    Executor->RegisterTickFunction(Character->GetLevel());
    Mesh->PrimaryComponentTick.AddPrerequisite(Character, *Executor);
    Executors.Add(State.CharacterName, MoveTemp(Executor));
}

static float LimitSpeed(ACharacter* Character, float Requested)
{
    const auto* Executor = Executors.Find(Character->GetFName());
    if (!Executor || (*Executor)->Character.Get() != Character) return Requested;
    int64 Mode = 0;
    if (!GetAnimIntegerVariable(Character->GetMesh()->GetAnimInstance(), TEXT("LocomotionMode"), Mode) || Mode != 1) return Requested;
    (*Executor)->RequestedSpeed = Requested;
    (*Executor)->LastAppliedSpeed = FMath::Min(Requested, (*Executor)->SpeedLimit);
    return (*Executor)->LastAppliedSpeed;
}

static FString Describe(FName Name)
{
    const auto* Entry = Executors.Find(Name);
    if (!Entry) return TEXT("pelvis_z 0.000 planner inactive");
    const FExecutor& E = **Entry;
    return FString::Printf(TEXT("runtime native_up_entry_r5 tick_registered %d tick_enabled %d tick_frame %llu frame %llu pelvis_z %.3f speed_limit %.3f left_target %.3f %.3f %.3f right_target %.3f %.3f %.3f contacts %d %d left_terrain %d right_terrain %d max_anchor_error_cm %.3f"),
        E.IsTickFunctionRegistered(), E.IsTickFunctionEnabled(), E.LastTickFrame, GFrameCounter, E.Pelvis, E.SpeedLimit, E.Feet[0].Goal.X, E.Feet[0].Goal.Y, E.Feet[0].Goal.Z,
        E.Feet[1].Goal.X, E.Feet[1].Goal.Y, E.Feet[1].Goal.Z, E.ContactCount[0], E.ContactCount[1],
        static_cast<int32>(E.Feet[0].Plan.Terrain), static_cast<int32>(E.Feet[1].Plan.Terrain), E.MaxAnchorError);
}
}
