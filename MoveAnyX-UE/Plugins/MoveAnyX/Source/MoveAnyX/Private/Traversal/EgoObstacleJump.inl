// Local traversal execution is independent of global NavMesh route selection.
bool UHumanoidLocomotionComponent::PlanObstacleJump(FVector Direction, FString& Error)
{
    const auto& Action = ActionCatalog->ObstacleJump;
    auto* Character = CastChecked<ACharacter>(GetOwner());
    auto* Movement = Character->GetCharacterMovement();
    const auto* Capsule = Character->GetCapsuleComponent();
    const FVector Start = Character->GetActorLocation();
    const float Radius = Capsule->GetScaledCapsuleRadius(), Half = Capsule->GetScaledCapsuleHalfHeight();
    const float Floor = Movement->CurrentFloor.HitResult.ImpactPoint.Z;
    const FVector Side(-Direction.Y, Direction.X, 0);
    const float MaxDistance = Action.Distance * Action.MaxDistanceScale;
    const float MaxHeight = Action.Height * Action.MaxHeightScale;
    JumpAssessment.HeightLimit = MaxHeight - Action.Clearance;
    JumpAssessment.DistanceLimit = MaxDistance;
    FCollisionQueryParams Params(SCENE_QUERY_STAT(EgoObstacleJump), false, Character);
    auto Ground = [&](FVector Point, FHitResult& Hit)
    {
        Point.Z = Floor;
        return GetWorld()->LineTraceSingleByChannel(Hit, Point + FVector(0,0,FMath::Max(150.f, MaxHeight + 50.f)), Point - FVector(0,0,60), ECC_Visibility, Params)
            && Hit.ImpactNormal.Z >= Movement->GetWalkableFloorZ();
    };
    float Near = -1.f, Far = -1.f, Height = 0.f;
    // A bounded raised strip returning to the same level is a low obstacle.
    // Stairs, ledges and broad platforms fail this shape test.
    for (float D = Radius + 5.f; D <= MaxDistance * 2.f; D += 5.f)
    {
        FHitResult Hit;
        if (!Ground(Start + Direction * D, Hit)) { JumpAssessment.ReasonCode = TEXT("UnsupportedCorridor"); Error = TEXT("No supported low-obstacle corridor"); return false; }
        const float Z = Hit.ImpactPoint.Z - Floor;
        JumpAssessment.ObstacleHeight = FMath::Max(JumpAssessment.ObstacleHeight, Z);
        if (Z > JumpAssessment.HeightLimit)
        { JumpAssessment.ReasonCode = TEXT("HeightLimit"); Error = FString::Printf(TEXT("Obstacle %.1f cm exceeds animation-derived height limit %.1f cm"), Z, JumpAssessment.HeightLimit); return false; }
        if (Z < -4.f)
        { JumpAssessment.ReasonCode = TEXT("GroundDrop"); Error = TEXT("A ground drop requires a different action"); return false; }
        if (Z > 8.f)
        {
            if (Near < 0) Near = D - 5.f;
            JumpAssessment.EdgeDistance = Near;
            Height = FMath::Max(Height, Z);
        }
        else if (Near >= 0) { Far = D; break; }
    }
    if (Near < 0)
    { JumpAssessment.ReasonCode = TEXT("NoObstacle"); Error = TEXT("No low obstacle within this clip's range"); return false; }
    JumpAssessment.ObstacleDepth = (Far >= 0 ? Far : MaxDistance * 2.f) - Near;
    if (Far < 0 || Far + Radius + 20.f + Action.Clearance > MaxDistance ||
        Far - Near + 2.f * (Radius + Action.Clearance) > MaxDistance)
    { JumpAssessment.ReasonCode = TEXT("DepthLimit"); Error = TEXT("Obstacle plus takeoff/landing footprint exceeds the jump distance budget"); return false; }
    auto* Navigation = FNavigationSystem::GetCurrent<UNavigationSystemV1>(GetWorld());
    if (!Navigation) { Error = TEXT("Navigation system unavailable for landing validation"); return false; }
    const float Gravity = -Movement->GetGravityZ();
    if (Gravity < 1.f) { Error = TEXT("jump_forward requires downward gravity"); return false; }
    // Keep distance warping bounded; place the obstacle near the flight apex.
    const float Preferred = FMath::Clamp(Near + Far, Action.Distance * Action.MinDistanceScale, MaxDistance);
    int32 RangeReject=0,FloorReject=0,SupportReject=0,NavReject=0,StandingReject=0,ArcReject=0;
    FString LastReject;
    for (int32 Attempt = 0; Attempt < 9; ++Attempt)
    {
        const float Shift = Attempt == 0 ? 0.f : ((Attempt + 1) / 2) * 10.f * (Attempt % 2 ? 1.f : -1.f);
        const float Distance = Preferred + Shift;
        if (Distance < Action.Distance * Action.MinDistanceScale || Distance > MaxDistance || Distance - Far < Radius + 20.f + Action.Clearance) {++RangeReject;continue;}
        FVector Target = Start + Direction * Distance;
        FHitResult LandingHit;
        if (!Ground(Target, LandingHit) || FMath::Abs(LandingHit.ImpactPoint.Z - Floor) > 3.f) {++FloorReject;continue;}
        bool Supported = true;
        for (int32 I = 0; I < 8 && Supported; ++I)
        {
            const float Angle = I * PI / 4.f;
            FHitResult Hit;
            Supported = Ground(Target + (Direction * FMath::Cos(Angle) + Side * FMath::Sin(Angle)) * (Radius + 8.f), Hit)
                && FMath::Abs(Hit.ImpactPoint.Z - LandingHit.ImpactPoint.Z) <= 3.f;
        }
        if (!Supported) {++SupportReject;continue;}
        FNavLocation NavLanding;
        if (!Navigation->ProjectPointToNavigation(LandingHit.ImpactPoint, NavLanding, FVector(25,25,60)) ||
            FVector::Dist2D(NavLanding.Location, Target) > 12.f || FMath::Abs(NavLanding.Location.Z - Floor) > 20.f)
        {++NavReject;LastReject=FString::Printf(TEXT("landing NavMesh at %s, floor %.1f"),*NavLanding.Location.ToString(),Floor);continue;}
        Target.Z = LandingHit.ImpactPoint.Z + Half + 2.f;
        const FCollisionShape Shape = FCollisionShape::MakeCapsule(Radius + Action.Clearance, Half);
        const FCollisionResponseParams Response(Capsule->GetCollisionResponseToChannels());
        if (GetWorld()->OverlapBlockingTestByChannel(Target, FQuat::Identity, Capsule->GetCollisionObjectType(), Shape, Params, Response)) {++StandingReject;continue;}
        for (float ArcHeight = Action.Height; ArcHeight <= MaxHeight + .1f; ArcHeight += 2.f)
        {
            const float Vz = FMath::Sqrt(2.f * Gravity * ArcHeight);
            const float Discriminant = Vz * Vz - 2.f * Gravity * (Target.Z - Start.Z);
            if (Discriminant <= 0) continue;
            const float Flight = (Vz + FMath::Sqrt(Discriminant)) / Gravity;
            const FVector Velocity = Direction * (Distance / Flight) + FVector(0,0,Vz);
            FVector Previous = Start;
            bool Clear = true;
            for (int32 I = 1; I <= 64; ++I)
            {
                const float T = Flight * I / 64.f;
                const FVector Point = Start + Velocity * T - FVector(0,0,.5f * Gravity * T * T);
                const float Progress = FVector::DotProduct(Point - Start, Direction);
                if (Progress >= Near && Progress <= Far && Point.Z - Half < Floor + Height + Action.Clearance)
                { Clear = false; break; }
                FHitResult Hit;
                if (GetWorld()->SweepSingleByChannel(Hit, Previous, Point, FQuat::Identity,
                    Capsule->GetCollisionObjectType(), Shape, Params, Response)) { Clear = false; break; }
                Previous = Point;
            }
            if (!Clear) {++ArcReject;continue;}
            ObstacleJumpLanding = Target; ObstacleJumpVelocity = Velocity; ObstacleJumpFlightTime = Flight;
            JumpAssessment.ObstacleHeight = Height;
            JumpAssessment.JumpDistance = Distance; JumpAssessment.JumpHeight = ArcHeight;
            JumpAssessment.FlightTime = Flight; JumpAssessment.Landing = Target;
            JumpAssessment.CanJump = true; JumpAssessment.Decision = TEXT("Jump");
            JumpAssessment.ReasonCode = TEXT("ClearArc");
            if (DebugDraw)
            {
                DrawDebugSphere(GetWorld(), Target, 12.f, 12, FColor::Green, false, 3.f);
                for (int32 I=0; I<24; ++I)
                {
                    const float T0=Flight*I/24.f, T1=Flight*(I+1)/24.f;
                    DrawDebugLine(GetWorld(), Start+Velocity*T0-FVector(0,0,.5f*Gravity*T0*T0),
                        Start+Velocity*T1-FVector(0,0,.5f*Gravity*T1*T1), FColor::Green, false, 3.f, 0, 1.5f);
                }
            }
            return true;
        }
    }
    JumpAssessment.ReasonCode = TEXT("NoSafeArcOrLanding");
    Error = FString::Printf(TEXT("No safe jump: range=%d floor=%d support=%d nav=%d standing=%d arc=%d; %s"),
        RangeReject,FloorReject,SupportReject,NavReject,StandingReject,ArcReject,*LastReject);
    return false;
}

FObstacleJumpAssessment UHumanoidLocomotionComponent::InspectObstacleJump(FVector Direction)
{
    JumpAssessment = FObstacleJumpAssessment();
    auto Fail = [&](FName Code, const TCHAR* Message) { JumpAssessment.ReasonCode = Code; JumpAssessment.Reason = Message; return JumpAssessment; };
    auto* Character = CastChecked<ACharacter>(GetOwner());
    auto* Movement = Character->GetCharacterMovement();
    if (!Status.Enabled || !ActionCatalog) return Fail(TEXT("Unavailable"), TEXT("Enable automatic locomotion first"));
    const auto& Action = ActionCatalog->ObstacleJump;
    if (!Action.Animation || !Action.Database || !FMath::IsFinite(Action.Height) || Action.Height < 5.f || Action.Height > 120.f ||
        !FMath::IsFinite(Action.Distance) || Action.Distance < 50.f || Action.Distance > 1000.f ||
        !FMath::IsFinite(Action.LandingTime) || Action.LandingTime <= 0 || Action.LandingTime >= Action.Animation->GetPlayLength() ||
        !FMath::IsFinite(Action.MaxHeightScale) || Action.MaxHeightScale < 1.f || Action.MaxHeightScale > 1.5f ||
        !FMath::IsFinite(Action.MinDistanceScale) || Action.MinDistanceScale < .5f || Action.MinDistanceScale > 1.f ||
        !FMath::IsFinite(Action.MaxDistanceScale) || Action.MaxDistanceScale < 1.f || Action.MaxDistanceScale > 1.5f ||
        !FMath::IsFinite(Action.Clearance) || Action.Clearance < 0.f || Action.Clearance > 10.f)
        return Fail(TEXT("Unavailable"), TEXT("Invalid or missing jump_forward capability data"));
    if (Direction.ContainsNaN() || !Direction.Normalize() || Direction.Size2D() < .9f)
        return Fail(TEXT("InvalidDirection"), TEXT("Provide a finite horizontal world direction"));
    Direction = Direction.GetSafeNormal2D();
    if (Status.Mode != 0 || ExitingStairs || RequestedAction != INDEX_NONE || TurnAction != INDEX_NONE ||
        DropActive || VaultActive || ObstacleJumpActive || !Movement->IsMovingOnGround() || !Movement->CurrentFloor.IsWalkableFloor())
        return Fail(TEXT("Busy"), TEXT("jump_forward requires supported mode-0 ground without another active action"));
    if (FVector::DotProduct(Direction, Character->GetActorForwardVector()) < .94f)
        return Fail(TEXT("Facing"), TEXT("Face the obstacle before requesting jump_forward"));
    auto* AI = Cast<AAIController>(Character->GetController());
    auto* Following = AI ? AI->GetPathFollowingComponent() : nullptr;
    if (Following && Following->GetStatus() != EPathFollowingStatus::Moving && Following->GetStatus() != EPathFollowingStatus::Idle)
        return Fail(TEXT("Busy"), TEXT("Navigation is already paused or waiting"));
    FString Error;
    PlanObstacleJump(Direction, Error);
    JumpAssessment.Reason = Error;
    return JumpAssessment;
}

bool UHumanoidLocomotionComponent::RequestObstacleJump(FVector Direction, FString& Error)
{
    const auto Assessment = InspectObstacleJump(Direction);
    if (!Assessment.CanJump) { Error = Assessment.Reason; return false; }
    Direction = Direction.GetSafeNormal2D();
    auto* Character = CastChecked<ACharacter>(GetOwner());
    auto* Movement = Character->GetCharacterMovement();
    const auto& Action = ActionCatalog->ObstacleJump;
    auto* AI = Cast<AAIController>(Character->GetController());
    auto* Following = AI ? AI->GetPathFollowingComponent() : nullptr;
    Status.StepHeight = Assessment.ObstacleHeight;
    Status.EdgeDistance = Assessment.EdgeDistance;
    Character->GetMesh()->HandleExistingParallelEvaluationTask(true, true);
    ObstacleJumpWasMoving = Movement->Velocity.Size2D() > 2.f;
    ObstacleJumpRequestID = 0;
    if (Following && Following->GetStatus() == EPathFollowingStatus::Moving)
    {
        ObstacleJumpWasMoving = true;
        ObstacleJumpRequestID = Following->GetCurrentRequestId().GetID();
        Following->PauseMove(FAIRequestID::CurrentRequest, EPathFollowingVelocityMode::Keep);
    }
    ObstacleJumpOriginalOrient = Movement->bOrientRotationToMovement;
    ObstacleJumpAirControl = Movement->AirControl;
    ObstacleJumpFriction = Movement->FallingLateralFriction;
    ObstacleJumpBraking = Movement->BrakingDecelerationFalling;
    Movement->bOrientRotationToMovement = false;
    Movement->AirControl = Movement->FallingLateralFriction = Movement->BrakingDecelerationFalling = 0.f;
    Character->ConsumeMovementInputVector();
    ObstacleJumpDirection = Direction;
    ObstacleJumpActive = true;
    ObstacleJumpLaunched = ObstacleJumpAirborne = ObstacleJumpLanded = false;
    ObstacleJumpElapsed = ObstacleJumpLandingElapsed = 0.f;
    SetIdle(false);
    auto* MM = AnimNode<FAnimNode_MotionMatching>(Character->GetMesh()->GetAnimInstance());
    MM->SetDatabaseToSearch(Action.Database, EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
    MatchingFloat(MM, TEXT("SearchThrottleTime"), 0.f);
    MatchingFloat(MM, TEXT("BlendTime"), .12f);
    MatchingFloat(MM, TEXT("PlayRateMultiplier"), 1.f);
    Status.Error.Reset(); Status.Action = TEXT("jump_forward"); Status.Stage = TEXT("JumpPreparing");
    Status.Terrain = TEXT("LowObstacle"); ++Status.ActionChanges;
    return true;
}

void UHumanoidLocomotionComponent::FinishObstacleJump(bool ResumePath)
{
    if (!ObstacleJumpActive) return;
    auto* Character = CastChecked<ACharacter>(GetOwner());
    auto* Movement = Character->GetCharacterMovement();
    Movement->bOrientRotationToMovement = ObstacleJumpOriginalOrient;
    Movement->AirControl = ObstacleJumpAirControl;
    Movement->FallingLateralFriction = ObstacleJumpFriction;
    Movement->BrakingDecelerationFalling = ObstacleJumpBraking;
    Movement->MaxWalkSpeed = Status.RequestedSpeed;
    auto* AI = Cast<AAIController>(Character->GetController());
    auto* Following = AI ? AI->GetPathFollowingComponent() : nullptr;
    const bool OwnsRequest = ObstacleJumpRequestID != 0 && Following &&
        Following->GetCurrentRequestId().GetID() == ObstacleJumpRequestID && Following->GetStatus() == EPathFollowingStatus::Paused;
    if (OwnsRequest)
    {
        if (ResumePath)
        {
            // A jump can leave the old corridor. Resume if still on it, otherwise
            // replan to the same goal; never replay an obsolete path segment.
            const auto Path = Following->GetPath();
            const FVector Goal = Path.IsValid() ? Path->GetEndLocation() : Character->GetActorLocation();
            const float Acceptance = Following->GetAcceptanceRadius();
            Following->ResumeMove();
            if (Following->GetStatus() == EPathFollowingStatus::Idle && Path.IsValid() &&
                FVector::Dist2D(Character->GetActorLocation(), Goal) > Acceptance + 10.f)
                AI->MoveToLocation(Goal, Acceptance, false, true, true, false, nullptr, false);
        }
        else AI->StopMovement();
    }
    // Never revive a canceled/replaced goal. Without a path, manual movement
    // may continue supplying input; a stationary entry returns to idle.
    const bool Moving = (Following && Following->GetStatus() == EPathFollowingStatus::Moving) ||
        (ResumePath && ObstacleJumpRequestID == 0 && ObstacleJumpWasMoving);
    if (!Movement->IsFalling())
        Movement->Velocity = Moving ? ObstacleJumpDirection * Status.RequestedSpeed : FVector::ZeroVector;
    GroundAction = ActionCatalog->Select(Status.RequestedSpeed, GroundAction);
    GroundDatabase = ActionCatalog->GroundActions[GroundAction].Database;
    IdleActive = !Moving;
    auto* MM = AnimNode<FAnimNode_MotionMatching>(Character->GetMesh()->GetAnimInstance());
    if (MM)
    {
        MM->SetDatabaseToSearch(Moving ? GroundDatabase.Get() : ActionCatalog->IdleDatabase.Get(),
            EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
        MatchingFloat(MM, TEXT("BlendTime"), .18f);
        MatchingFloat(MM, TEXT("SearchThrottleTime"), 0.f);
        MatchingFloat(MM, TEXT("PlayRateMultiplier"), Moving ? ActionCatalog->PlaybackRate(GroundAction, Status.RequestedSpeed) : 1.f);
    }
    ObstacleJumpActive = false;
    TurnCooldown = .25f;
    Status.Action = Moving ? ActionCatalog->GroundActions[GroundAction].Name : FName(TEXT("idle_neutral"));
    Status.Stage = Moving ? TEXT("Walking") : TEXT("Idle");
    ++Status.ActionChanges;
}

bool UHumanoidLocomotionComponent::UpdateObstacleJump(float Dt)
{
    auto* Character = CastChecked<ACharacter>(GetOwner());
    auto* Movement = Character->GetCharacterMovement();
    auto* Mesh = Character->GetMesh();
    auto* MM = AnimNode<FAnimNode_MotionMatching>(Mesh->GetAnimInstance());
    const auto& Action = ActionCatalog->ObstacleJump;
    ObstacleJumpElapsed += Dt;
    Character->ConsumeMovementInputVector();
    if (ObstacleJumpElapsed > 3.f)
    {
        Status.Error = TEXT("jump_forward timed out before a verified landing");
        FinishObstacleJump(false); return true;
    }
    const bool Ready = MM->GetAnimAsset() == Action.Animation && !MM->AnimPlayers.IsEmpty();
    if (!Ready) return true;
    if (!ObstacleJumpLaunched)
    {
        // The character may advance a frame while the new database becomes ready.
        // Validate from the actual launch position, never teleport to the old one.
        FString Error;
        JumpAssessment = FObstacleJumpAssessment();
        if (!PlanObstacleJump(ObstacleJumpDirection, Error))
        { Status.Error = Error; FinishObstacleJump(false); return true; }
        MM->AnimPlayers[0].GetAssetPlayerNode()->SetAccumulatedTime(0.f);
        Character->SetActorRotation(ObstacleJumpDirection.Rotation());
        Character->LaunchCharacter(ObstacleJumpVelocity, true, true);
        ObstacleJumpLaunched = true;
    }
    float Time = MM->GetAccumulatedTime();
    float Rate = Action.LandingTime / ObstacleJumpFlightTime;
    ObstacleJumpAirborne |= Movement->IsFalling();
    if (!ObstacleJumpAirborne || Movement->IsFalling())
    {
        GroundIKAlpha = 0.f;
        Status.Stage = TEXT("JumpAirborne");
        if (Time >= Action.LandingTime) Rate = 0.f;
    }
    else
    {
        if (!ObstacleJumpLanded)
        {
            ObstacleJumpLanded = true;
            const float DistanceError = FVector::Dist2D(Character->GetActorLocation(), ObstacleJumpLanding);
            const float HeightError = FMath::Abs(Character->GetActorLocation().Z - ObstacleJumpLanding.Z);
            if (DistanceError > 30.f || HeightError > 8.f)
            {
                Status.Error = FString::Printf(TEXT("Unexpected jump landing: planar %.1f cm, height %.1f cm"), DistanceError, HeightError);
                FinishObstacleJump(false); return true;
            }
            if (Time < Action.LandingTime)
                MM->AnimPlayers[0].GetAssetPlayerNode()->SetAccumulatedTime(Action.LandingTime);
        }
        Status.Stage = TEXT("JumpLanding");
        ObstacleJumpLandingElapsed += Dt;
        GroundIKAlpha = FMath::Min(1.f, ObstacleJumpLandingElapsed / .14f);
        Rate = 1.f;
        Movement->MaxWalkSpeed = ObstacleJumpWasMoving ? Status.RequestedSpeed : 0.f;
        if (ObstacleJumpWasMoving) Character->AddMovementInput(ObstacleJumpDirection, 1.f, true);
        if (ObstacleJumpLandingElapsed >= .14f)
        { FinishObstacleJump(true); return true; }
    }
    MatchingFloat(MM, TEXT("SearchThrottleTime"), 100000.f);
    MatchingFloat(MM, TEXT("PlayRateMultiplier"), Rate);
    if (auto* History = AnimNode<FAnimNode_PoseSearchHistoryCollector>(Mesh->GetAnimInstance()))
    {
        History->TransformTrajectory.Samples.Reset();
        for (float T : {-.2f,0.f,.2f,.5f,.9f})
        {
            FTransformTrajectorySample Sample;
            Sample.TimeInSeconds = T; Sample.Position = Mesh->GetComponentLocation() + Movement->Velocity * T;
            Sample.Facing = Character->GetActorQuat() * Mesh->GetRelativeRotation().Quaternion();
            History->TransformTrajectory.Samples.Add(Sample);
        }
    }
    Status.Animation = GetPathNameSafe(MM->GetAnimAsset()); Status.AnimationTime = Time; Status.AnimationRate = Rate;
    Status.AppliedSpeed = Movement->Velocity.Size2D(); LastLocation = Character->GetActorLocation();
    return true;
}

FHumanoidLocomotionStatus UHumanoidLocomotionLibrary::RequestObstacleJump(AActor* Humanoid, FVector Direction)
{
    auto Result = GetLocomotionStatus(Humanoid);
    if (!Result.Enabled) Result = EnableAutomaticLocomotion(Humanoid);
    if (!Result.Enabled) return Result;
    auto* Component = Humanoid->FindComponentByClass<UHumanoidLocomotionComponent>();
    FString Error;
    if (!Component->RequestObstacleJump(Direction, Error)) return Failure(Error);
    return Component->Status;
}

FObstacleJumpAssessment UHumanoidLocomotionLibrary::InspectObstacleJump(AActor* Humanoid, FVector Direction)
{
    if (IsValid(Humanoid))
        if (auto* Component = Humanoid->FindComponentByClass<UHumanoidLocomotionComponent>())
            return Component->InspectObstacleJump(Direction);
    FObstacleJumpAssessment Result;
    Result.ReasonCode = TEXT("Unavailable"); Result.Reason = TEXT("Enable automatic locomotion first");
    return Result;
}

FObstacleJumpAssessment UHumanoidLocomotionLibrary::NavigateWithObstacleChoice(AActor* Humanoid, FVector Destination, float Speed)
{
    FObstacleJumpAssessment Result;
    auto* Character = Cast<ACharacter>(Humanoid);
    if (!IsValid(Character) || Destination.ContainsNaN() || !FMath::IsFinite(Speed) || Speed <= 0)
    { Result.ReasonCode = TEXT("InvalidRequest"); Result.Reason = TEXT("Requires a character, finite destination and positive speed"); return Result; }
    auto Enabled = GetLocomotionStatus(Humanoid);
    if (!Enabled.Enabled) Enabled = EnableAutomaticLocomotion(Humanoid, Speed);
    if (!Enabled.Enabled) { Result.ReasonCode = TEXT("Unavailable"); Result.Reason = Enabled.Error; return Result; }
    auto* Component = Character->FindComponentByClass<UHumanoidLocomotionComponent>();
    const FVector Direction = (Destination - Character->GetActorLocation()).GetSafeNormal2D();
    Result = Component->InspectObstacleJump(Direction);
    if (Result.ReasonCode == TEXT("Busy") || Result.ReasonCode == TEXT("Unavailable") || Result.ReasonCode == TEXT("InvalidDirection")) return Result;

    auto Stop = [&](const FString& Reason)
    {
        if (auto* AI = Cast<AAIController>(Character->GetController())) AI->StopMovement();
        FString IdleError;
        Component->RequestAction(TEXT("idle_neutral"), 0.f, 0.f, IdleError);
        Result.Decision = TEXT("Blocked"); Result.CanJump = Result.CanVault = false;
        Result.ReasonCode = TEXT("NoCompleteRoute");
        Result.Reason = Result.Reason.IsEmpty() ? Reason : Result.Reason + TEXT("; ") + Reason;
        return Result;
    };
    // Keep this first policy within the existing NavMesh connectivity contract.
    // Partial routes must not walk the character to a dead end and call it success.
    auto* Navigation = FNavigationSystem::GetCurrent<UNavigationSystemV1>(Character->GetWorld());
    FNavLocation Goal;
    if (!Navigation || !Navigation->ProjectPointToNavigation(Destination, Goal, FVector(30,30,60)) ||
        FVector::Dist2D(Goal.Location, Destination) > 20.f || FMath::Abs(Goal.Location.Z - Destination.Z) > 25.f)
        return Stop(TEXT("Destination has no nearby walkable NavMesh surface"));
    FVector Start = Character->GetActorLocation(); Start.Z -= Character->GetCapsuleComponent()->GetScaledCapsuleHalfHeight();
    const auto* Route = UNavigationSystemV1::FindPathToLocationSynchronously(Character->GetWorld(), Start, Goal.Location, Character);
    if (!Route || !Route->IsValid() || Route->IsPartial() || Route->PathPoints.IsEmpty() ||
        FVector::Dist2D(Route->PathPoints.Last(), Goal.Location) > 20.f)
        return Stop(TEXT("No complete NavMesh route to the goal; stopping instead of forcing a jump"));
    // Prefer ordinary supported steps when both the existing stair executor and
    // real collision volume can follow the route. No test label selects actions.
    TArray<FVector> StepRoute = Route->PathPoints;
    StepRoute.Insert(Start, 0);
    StepRoute.Add(Goal.Location);
    Result.StepHeightLimit = FMath::Min(EgoStairs::FSettings().MaxStepHeight, Character->GetCharacterMovement()->MaxStepHeight);
    const bool UseSteps = EgoStepTraversal::Check(Character, StepRoute, Result.LargestStep, Result.StepReason);
    FVector CrossingFar;
    const bool UseCrossStep = !UseSteps && EgoStepTraversal::Check(Character, StepRoute,
        Result.LargestStep, Result.CrossStepReason, &CrossingFar);
    if (UseSteps || UseCrossStep)
    {
        Result.CanJump = false;
        Result.ReasonCode = UseCrossStep ? TEXT("SupportedCrossStep") : TEXT("SupportedSteps");
        Result.Reason = UseCrossStep ? TEXT("Narrow top: use supported far-side foot contacts and stair swing clearance") : Result.StepReason;
        Result.RoutePoints = MoveTemp(StepRoute);
        Result.JumpHeight = Result.JumpDistance = Result.FlightTime = 0.f;
        Result.Landing = FVector::ZeroVector;
    }
    if (!Result.CanJump && !UseSteps && !UseCrossStep)
    {
        const auto Vault = Component->InspectObstacleVault(Direction);
        Result.VaultReason = Vault.Reason; Result.CanVault = Vault.CanVault;
        if (Result.CanVault) { Result.Landing=Vault.Landing; Result.ObstacleHeight=Vault.Height; Result.ObstacleDepth=Vault.Depth; }
    }
    if (Result.CanJump || Result.CanVault)
    {
        const auto* ExitRoute = UNavigationSystemV1::FindPathToLocationSynchronously(Character->GetWorld(),
            Result.Landing - FVector(0,0,Character->GetCapsuleComponent()->GetScaledCapsuleHalfHeight()), Goal.Location, Character);
        if (FVector::DotProduct(Goal.Location - Result.Landing, Direction) < 20.f ||
            !ExitRoute || !ExitRoute->IsValid() || ExitRoute->IsPartial())
        { Result.CanVault = Result.CanJump = false; Result.ReasonCode = TEXT("LandingDoesNotServeGoal"); Result.Reason = TEXT("Jump would overshoot the goal or land outside its connected route"); }
        else
        {
            FHitResult Blocker;
            int32 Budget = 20000;
            if (!EgoClearanceRoute::Check(Character, ExitRoute->PathPoints, Blocker, Budget))
            { Result.CanVault = Result.CanJump = false; Result.ReasonCode = TEXT("LandingExitBlocked"); Result.Reason = TEXT("The route after landing does not have standing capsule clearance"); }
        }
    }
    auto FindWalkingRoute = [&]()
    {
        return EgoClearanceRoute::Find(Character, Start, Goal.Location, Result.RoutePoints, Result.UsedClearanceDetour);
    };
    if (!Result.CanVault && !Result.CanJump && !UseSteps && !UseCrossStep && !FindWalkingRoute())
        return Stop(TEXT("No complete capsule-clear route found within the local detour search"));
    // Navigation initializes its normal movement settings. Assessment is repeated
    // by RequestObstacleJump afterwards, and again at the actual launch frame.
    EnableAutomaticLocomotion(Humanoid, Speed);
    const FVector IncomingVelocity = Character->GetCharacterMovement()->Velocity;
    const auto NavigationStatus = NavigateMixamo(Character, Goal.Location, Speed, 12.f, false);
    if (!NavigationStatus.Error.IsEmpty()) return Stop(NavigationStatus.Error);
    const auto* AI = Cast<AAIController>(Character->GetController());
    const bool Navigating = AI && AI->GetMoveStatus() == EPathFollowingStatus::Moving;
    Component->ClearCrossStep();
    if (Result.CanVault && Navigating)
    {
        Character->GetCharacterMovement()->Velocity = IncomingVelocity;
        FString Error;
        if (Component->RequestObstacleVault(Direction, Error))
        { Result.Decision=TEXT("Vault"); Result.ReasonCode=TEXT("SupportedHandTraversal"); Result.Reason.Reset(); return Result; }
        Result.CanVault=false; Result.VaultReason=Error;
        if (!FindWalkingRoute()) return Stop(TEXT("Vault recheck failed and no walking route is available"));
    }
    if (Result.CanJump && Navigating)
    {
        Character->GetCharacterMovement()->Velocity = IncomingVelocity;
        FString Error;
        if (Component->RequestObstacleJump(Direction, Error))
        { Result.Decision = TEXT("Jump"); return Result; }
        Result.CanJump = false; Result.ReasonCode = TEXT("RecheckRejected"); Result.Reason = Error;
        if (!FindWalkingRoute()) return Stop(TEXT("Jump recheck failed and no capsule-clear walking route was found"));
    }
    if (Navigating &&
        !EgoClearanceRoute::Follow(Character, Result.RoutePoints))
        return Stop(TEXT("Could not submit the validated walking route"));
    if (UseCrossStep) Component->ArmCrossStep(CrossingFar, Direction);
    Result.Decision = UseCrossStep ? TEXT("CrossStep") : UseSteps ? TEXT("Step") :
        Result.ReasonCode == TEXT("NoObstacle") && !Result.UsedClearanceDetour ? TEXT("Walk") : TEXT("Bypass");
    return Result;
}
