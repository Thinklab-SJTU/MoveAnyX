// Explicit actions use the same Motion Matching graph, but are not speed-selected navigation actions.
bool UHumanoidLocomotionComponent::RequestAction(FName Name, float Speed, float Duration, FString& Error)
{
    if (!FMath::IsFinite(Speed) || Speed < 0 || !FMath::IsFinite(Duration) || Duration < 0)
    { Error = TEXT("Speed and duration must be finite and nonnegative"); return false; }
    auto* Character = CastChecked<ACharacter>(GetOwner());
    auto* Movement = Character->GetCharacterMovement();
    const auto* AI = Cast<AAIController>(Character->GetController());
    if ((AI && AI->GetPathFollowingComponent()->GetStatus() != EPathFollowingStatus::Idle) ||
        Status.Mode != 0 || ExitingStairs || TurnAction != INDEX_NONE || Movement->IsFalling() ||
        (ActionCatalog->RequestedActions.IsValidIndex(RequestedAction) && ActionCatalog->RequestedActions[RequestedAction].bJump))
    { Error = TEXT("Finish navigation/turn/jump and stand on level ground before requesting an action"); return false; }
    if (DropActive || VaultActive || ObstacleJumpActive) { Error = TEXT("An obstacle traversal is active"); return false; }
    const bool Idle = Name == TEXT("idle_neutral");
    const int32 Index = ActionCatalog->RequestedActions.IndexOfByPredicate([&](const FEgoRequestedAction& A){ return A.Name == Name; });
    if (!Idle && Index == INDEX_NONE) { Error = TEXT("Unknown requested action"); return false; }
    if (!Idle && ActionCatalog->RequestedActions[Index].bJump)
    {
        const auto* Capsule = Character->GetCapsuleComponent();
        FHitResult Hit;
        FCollisionQueryParams Params(SCENE_QUERY_STAT(EgoJumpClearance), false, Character);
        if (GetWorld()->SweepSingleByChannel(Hit, Character->GetActorLocation(),
            Character->GetActorLocation()+FVector(0,0,ActionCatalog->RequestedActions[Index].JumpHeight+5.f),
            FQuat::Identity, Capsule->GetCollisionObjectType(),
            FCollisionShape::MakeCapsule(Capsule->GetScaledCapsuleRadius(), Capsule->GetScaledCapsuleHalfHeight()), Params))
        { Error = TEXT("Insufficient overhead clearance for jump_up"); return false; }
    }
    Character->GetMesh()->HandleExistingParallelEvaluationTask(true, true);
    FinishRequestedAction();
    Movement->StopMovementImmediately();
    Character->ConsumeMovementInputVector();
    Status.Error.Reset();
    if (Idle) { SetIdle(true); Status.Action = Name; Status.Stage = TEXT("Idle"); return true; }
    if (!Character->GetController()) Character->SpawnDefaultController();
    SetIdle(false);
    RequestedOriginalOrient = Movement->bOrientRotationToMovement;
    Movement->bOrientRotationToMovement = false;
    RequestedAction = Index;
    const auto& Action = ActionCatalog->RequestedActions[Index];
    RequestedActionSpeed = Speed > 0 ? Speed : Action.ReferenceSpeed;
    RequestedActionDuration = Duration;
    RequestedActionElapsed = 0;
    RequestedPhaseAligned = JumpLaunched = JumpWasAirborne = false;
    auto* MM = AnimNode<FAnimNode_MotionMatching>(Character->GetMesh()->GetAnimInstance());
    MM->SetDatabaseToSearch(Action.Database, EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
    MatchingFloat(MM, TEXT("SearchThrottleTime"), 0.f);
    MatchingFloat(MM, TEXT("BlendTime"), .2f);
    Status.Action = Name; Status.Stage = TEXT("StartingAction");
    return true;
}

void UHumanoidLocomotionComponent::FinishRequestedAction()
{
    if (RequestedAction == INDEX_NONE) return;
    auto* Character = CastChecked<ACharacter>(GetOwner());
    auto* Movement = Character->GetCharacterMovement();
    Movement->bOrientRotationToMovement = RequestedOriginalOrient;
    if (!Movement->IsFalling()) Movement->StopMovementImmediately();
    Character->ConsumeMovementInputVector();
    Movement->MaxWalkSpeed = Status.RequestedSpeed;
    RequestedAction = INDEX_NONE;
    SetIdle(true);
    Status.Action = TEXT("idle_neutral"); Status.Stage = TEXT("Idle");
}

bool UHumanoidLocomotionComponent::UpdateRequestedAction(float Dt)
{
    auto* Character = CastChecked<ACharacter>(GetOwner());
    auto* Movement = Character->GetCharacterMovement();
    auto* Mesh = Character->GetMesh();
    auto* MM = AnimNode<FAnimNode_MotionMatching>(Mesh->GetAnimInstance());
    const auto& Action = ActionCatalog->RequestedActions[RequestedAction];
    RequestedActionElapsed += Dt;
    const bool Ready = MM->GetAnimAsset() == Action.Animation && !MM->AnimPlayers.IsEmpty();
    if (!Ready)
    {
        if (RequestedActionElapsed > 2.f) { Status.Error = TEXT("Requested Motion Matching asset did not become ready"); FinishRequestedAction(); }
        return true;
    }
    float Time = MM->GetAccumulatedTime();
    if (!RequestedPhaseAligned)
    {
        if (Action.bJump) { MM->AnimPlayers[0].GetAssetPlayerNode()->SetAccumulatedTime(0.f); Time = 0.f; }
        RequestedPhaseAligned = true;
    }
    MatchingFloat(MM, TEXT("SearchThrottleTime"), 100000.f);
    float Rate = 1.f;
    if (Action.bJump)
    {
        // Preserve the mode-0 grounding during anticipation. Release over the
        // final takeoff frames, not when the jump database is first selected.
        if (!JumpLaunched)
            GroundIKAlpha = 1.f - FMath::SmoothStep(Action.TakeoffTime - .12f, Action.TakeoffTime, Time + Dt);
        Status.Stage = TEXT("Takeoff");
        if (!JumpLaunched && Time + Dt >= Action.TakeoffTime)
        {
            const float Gravity = FMath::Max(1.f, -Movement->GetGravityZ());
            const float V = FMath::Sqrt(2.f * Gravity * Action.JumpHeight);
            JumpFlightDuration = 2.f * V / Gravity;
            Character->LaunchCharacter(FVector(0,0,V), true, true);
            JumpLaunched = true;
        }
        JumpWasAirborne |= Movement->IsFalling();
        if (JumpLaunched && (!JumpWasAirborne || Movement->IsFalling()))
        {
            GroundIKAlpha = 0.f;
            Status.Stage = TEXT("Airborne");
            Rate = (Action.LandingTime - Action.TakeoffTime) / FMath::Max(.1f, JumpFlightDuration);
            if (Time >= Action.LandingTime) Rate = 0.f;
        }
        else if (JumpWasAirborne)
        {
            // Reacquire support as soon as the capsule lands. This also restores
            // the mode-0 pelvis baseline during the authored landing recovery,
            // so switching to idle no longer changes the IK coordinate baseline.
            GroundIKAlpha = FMath::Min(1.f, GroundIKAlpha + Dt / .18f);
            Status.Stage = TEXT("Landing");
            if (Time < Action.LandingTime) MM->AnimPlayers[0].GetAssetPlayerNode()->SetAccumulatedTime(Action.LandingTime);
        }
        if ((JumpWasAirborne && !Movement->IsFalling() && Time >= Action.Animation->GetPlayLength()-.035f) || RequestedActionElapsed > 8.f)
        { FinishRequestedAction(); return true; }
    }
    else
    {
        GroundIKAlpha = FMath::FInterpTo(GroundIKAlpha, Movement->IsFalling() ? 0.f : 1.f, Dt, 12.f);
        Status.Stage = TEXT("Backward");
        Movement->MaxWalkSpeed = RequestedActionSpeed;
        Character->AddMovementInput(-Character->GetActorForwardVector(), 1.f, true);
        Rate = FMath::Clamp(RequestedActionSpeed / Action.ReferenceSpeed, .1f, 2.f);
        if (RequestedActionDuration > 0 && RequestedActionElapsed >= RequestedActionDuration)
        { FinishRequestedAction(); return true; }
    }
    MatchingFloat(MM, TEXT("PlayRateMultiplier"), Rate);
    if (auto* History = AnimNode<FAnimNode_PoseSearchHistoryCollector>(Mesh->GetAnimInstance()))
    {
        History->TransformTrajectory.Samples.Reset();
        for (float T : {-.2f,0.f,.2f,.5f,.9f})
        {
            FTransformTrajectorySample Sample;
            Sample.TimeInSeconds = T;
            Sample.Position = Mesh->GetComponentLocation() + Movement->Velocity * T;
            Sample.Facing = Character->GetActorQuat() * Mesh->GetRelativeRotation().Quaternion();
            History->TransformTrajectory.Samples.Add(Sample);
        }
    }
    Status.Action = Action.Name;
    Status.Animation = GetPathNameSafe(MM->GetAnimAsset());
    Status.AnimationTime = MM->GetAccumulatedTime(); Status.AnimationRate = Rate;
    Status.AppliedSpeed = Movement->MaxWalkSpeed;
    LastLocation = Character->GetActorLocation();
    return true;
}
