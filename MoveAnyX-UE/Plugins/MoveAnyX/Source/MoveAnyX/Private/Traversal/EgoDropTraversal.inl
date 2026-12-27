// Local drop capability. Global routing may use this via a traversable route or
// an off-mesh connection; this executor never invents a path across a cliff.
const FEgoDropAction& UHumanoidLocomotionComponent::DropAction() const
{ return DropGroundSupport?ActionCatalog->DropProfile->GroundAction:ActionCatalog->DropProfile->Action; }

void UHumanoidLocomotionComponent::BeginDropBounds()
{
    auto* Mesh=CastChecked<ACharacter>(GetOwner())->GetMesh();
    DropBoundsRecovery=0;
    if(DropBoundsHandle.IsValid())return;
    DropOriginalBoundsScale=Mesh->BoundsScale;
    DropBoundsHandle=Mesh->RegisterOnBoneTransformsFinalizedDelegate(
        FOnBoneTransformsFinalizedMultiCast::FDelegate::CreateUObject(this,&UHumanoidLocomotionComponent::RefreshDropBounds));
}

void UHumanoidLocomotionComponent::RefreshDropBounds()
{
    if(!DropBoundsHandle.IsValid())return;
    auto* Mesh=CastChecked<ACharacter>(GetOwner())->GetMesh();
    // This SMPL mesh has no physics asset. UE falls back to imported T-pose
    // bounds plus root translation, which can lie wholly INSIDE the platform
    // while the crouched skin remains above it. Expand only this component's
    // render bounds from the finalized (including hand IK) pose. Collision,
    // actor scale, materials and the shared mesh asset remain untouched.
    FBox PoseBox(ForceInit);
    const auto& Pose=Mesh->GetComponentSpaceTransforms();
    for(int32 B=1;B<Pose.Num();++B)
        PoseBox+=Mesh->GetComponentTransform().TransformPosition(Pose[B].GetLocation());
    if(!PoseBox.IsValid)return;
    PoseBox=PoseBox.ExpandBy(20.f); // skin thickness/head beyond joint centres
    Mesh->BoundsScale=DropOriginalBoundsScale;
    Mesh->InvalidateCachedBounds();Mesh->UpdateBounds();
    const auto Base=Mesh->Bounds;
    float Factor=1.f;
    for(int32 Axis=0;Axis<3;++Axis)
    {
        const double Reach=FMath::Max(FMath::Abs(PoseBox.Min[Axis]-Base.Origin[Axis]),FMath::Abs(PoseBox.Max[Axis]-Base.Origin[Axis]));
        Factor=FMath::Max(Factor,float(Reach/FMath::Max(Base.BoxExtent[Axis],.01)));
    }
    Mesh->InvalidateCachedBounds();Mesh->SetBoundsScale(DropOriginalBoundsScale*Factor);
}

void UHumanoidLocomotionComponent::UpdateDropBoundsRecovery(float Dt)
{
    if(!DropActive && DropBoundsHandle.IsValid())
    {DropBoundsRecovery-=Dt;if(DropBoundsRecovery<=0)RestoreDropBounds();}
}

void UHumanoidLocomotionComponent::RestoreDropBounds()
{
    if(!DropBoundsHandle.IsValid())return;
    if(auto* C=Cast<ACharacter>(GetOwner()))if(auto* Mesh=C->GetMesh())
    {
        Mesh->UnregisterOnBoneTransformsFinalizedDelegate(DropBoundsHandle);
        Mesh->InvalidateCachedBounds();Mesh->SetBoundsScale(DropOriginalBoundsScale);
    }
    DropBoundsHandle.Reset();DropBoundsRecovery=0;
}

FVector UHumanoidLocomotionComponent::DropPosition(float T) const
{
    const auto& A=DropAction();const FQuat Basis=CastChecked<ACharacter>(GetOwner())->GetMesh()->GetComponentQuat();
    if(T<=A.ReleaseTime)return DropRootStart+Basis.RotateVector(A.Sample(T).Travel);
    const FVector End=DropAssessment.Landing+(DropRootStart-DropStart);
    if(T>=A.LandingTime)return End;
    const float Time=(T-A.ReleaseTime)/(A.LandingTime-A.ReleaseTime)*DropFlight;
    return DropRootStart+Basis.RotateVector(A.Sample(A.ReleaseTime).Travel)+DropVelocity*Time-FVector(0,0,.5f*DropGravity*Time*Time);
}

bool UHumanoidLocomotionComponent::SolveDropBody(float T,TArray<FVector>& Body,FString& Error) const
{
    const auto& A=DropAction();const auto Sample=A.Sample(T);const FQuat Basis=CastChecked<ACharacter>(GetOwner())->GetMesh()->GetComponentQuat();
    const FVector Origin=DropPosition(T)+DropMeshOffset;Body.Reset();for(const auto& P:Sample.Body)Body.Add(Origin+Basis.RotateVector(P));
    const float Weight=A.SupportHand.Weight(T);if(Weight<=0)return true;
    // The clip owns the approach/release arc. Apply only the difference
    // between its nominal support and the surface selected in this scene.
    const FVector Nominal=DropRootStart+DropMeshOffset+Basis.RotateVector(A.SupportHand.Wrist);
    const FVector S=Body[11],E=Body[12],W=Body[9],Goal=W+(DropHandGoal.GetLocation()-Nominal)*Weight;
    const float Length=FVector::Dist(S,E)+FVector::Dist(E,W);
    if((Weight>=.99f && FVector::Dist(S,Goal)>Length-.15f) || FVector::Dist(W,Goal)>A.MaxHandCorrection)
    {Error=FString::Printf(TEXT("Drop support unreachable at %.3f reach=%.2f length=%.2f correction=%.2f"),T,FVector::Dist(S,Goal),Length,FVector::Dist(W,Goal));return false;}
    const FVector Pole=E+(E-(S+W)*.5f).GetSafeNormal()*30;
    AnimationCore::SolveTwoBoneIK(S,E,W,Pole,Goal,Body[12],Body[9],false,1.,1.);
    const FQuat Delta=(DropHandGoal.GetRotation()*(Basis*A.SupportHand.Rotation).Inverse()).GetNormalized();
    const FQuat Before=Basis*A.WristRotation(T),After=(FQuat::Slerp(FQuat::Identity,Delta,Weight)*Before).GetNormalized();
    for(int32 I=17;I<Body.Num();++I)Body[I]=Body[9]+After.RotateVector(Before.UnrotateVector(Body[I]-W));
    return true;
}

bool UHumanoidLocomotionComponent::CheckDropSegment(float From,float To,FString& Error) const
{
    const auto& A=DropAction();auto* C=CastChecked<ACharacter>(GetOwner());auto* Cap=C->GetCapsuleComponent();
    FCollisionQueryParams Q(SCENE_QUERY_STAT(EgoDrop),false,C);FCollisionResponseParams R(Cap->GetCollisionResponseToChannels());FHitResult Hit;
    const FVector P=DropPosition(From),N=DropPosition(To);
    if(To<=A.ReleaseTime && (!DropSupport.IsValid() || !DropSupport->GetComponentTransform().Equals(DropSupportTransform,.01f) || DropSupport->GetCollisionEnabled()==ECollisionEnabled::NoCollision))
    {Error=TEXT("Drop support moved or disappeared");return false;}
    if(To<=A.ReleaseTime && A.SupportHand.Weight(To)>.01f)
    {
        if(!GetWorld()->LineTraceSingleByChannel(Hit,DropPalmGoal+DropSupportNormal*5,DropPalmGoal-DropSupportNormal*5,ECC_Visibility,Q) || Hit.GetComponent()!=DropSupport.Get() || FVector::Dist(Hit.ImpactPoint,DropPalmGoal-DropSupportNormal)>1)
        {Error=TEXT("Drop contact surface is no longer solid");return false;}
    }
    if(To<A.TakeoffTime || To>=A.LandingTime)
    {
        const float Floor=To<A.TakeoffTime?DropFloor:DropFloor-DropAssessment.Height;
        if(!GetWorld()->LineTraceSingleByChannel(Hit,FVector(N.X,N.Y,Floor+10),FVector(N.X,N.Y,Floor-15),ECC_Visibility,Q) || Hit.ImpactNormal.Z<.9f || FMath::Abs(Hit.ImpactPoint.Z-Floor)>3)
        {Error=TEXT("Drop ground support changed or disappeared");return false;}
    }
    if(GetWorld()->SweepSingleByChannel(Hit,P,N,FQuat::Identity,Cap->GetCollisionObjectType(),FCollisionShape::MakeCapsule(18,38),Q,R))
    {Error=FString::Printf(TEXT("Drop torso blocked at %.3f by %s"),To,*GetNameSafe(Hit.GetActor()));return false;}
    TArray<FVector> Before,After;if(!SolveDropBody(From,Before,Error) || !SolveDropBody(To,After,Error))return false;
    for(int32 I=0;I<A.Bones.Num();++I)
    {
        if(!GetWorld()->SweepSingleByChannel(Hit,Before[I],After[I],FQuat::Identity,Cap->GetCollisionObjectType(),FCollisionShape::MakeSphere(A.Radii[I]),Q,R))continue;
        const float Lower=DropFloor-DropAssessment.Height;
        if(I>=5 && I<=8 && Hit.ImpactNormal.Z>.9f && After[I].Z-A.Radii[I]>=Hit.ImpactPoint.Z-1.f && (FMath::Abs(Hit.ImpactPoint.Z-DropFloor)<3 || FMath::Abs(Hit.ImpactPoint.Z-Lower)<3))continue;
        // Only shallow contact on the chosen surface is allowed. Finger/body
        // penetration into its sides or an unrelated collider still rejects.
        if((I==9 || I>=17) && A.SupportHand.Weight(To)>.01f && Hit.GetComponent()==DropSupport.Get() && Hit.ImpactNormal.Z>.9f &&
            After[I].Z-A.Radii[I]>=DropPalmGoal.Z-1.5f)continue;
        Error=FString::Printf(TEXT("Drop %s blocked at %.3f by %s (z %.2f hit %.2f)"),*A.Bones[I].ToString(),To,*GetNameSafe(Hit.GetActor()),After[I].Z,Hit.ImpactPoint.Z);return false;
    }
    for(const FIntPoint Pair:{FIntPoint(15,3),FIntPoint(3,5),FIntPoint(16,4),FIntPoint(4,6),FIntPoint(0,1),FIntPoint(1,2),FIntPoint(11,12),FIntPoint(12,9),FIntPoint(13,14),FIntPoint(14,10)})
        if(GetWorld()->SweepSingleByChannel(Hit,After[Pair.X],After[Pair.Y],FQuat::Identity,Cap->GetCollisionObjectType(),FCollisionShape::MakeSphere(2.f),Q,R))
        {Error=FString::Printf(TEXT("Drop limb %d-%d blocked at %.3f by %s"),Pair.X,Pair.Y,To,*GetNameSafe(Hit.GetActor()));return false;}
    return true;
}

bool UHumanoidLocomotionComponent::FitDropHand(FString& Error)
{
    const auto& A=DropAction();auto* C=CastChecked<ACharacter>(GetOwner());const FQuat Basis=C->GetMesh()->GetComponentQuat();
    const auto& H=A.SupportHand;const float T=(H.Plant+H.Release)*.5f;
    const FVector Nominal=DropRootStart+DropMeshOffset+Basis.RotateVector(H.Wrist+H.Rotation.RotateVector(H.PalmOffset));
    FCollisionQueryParams Q(SCENE_QUERY_STAT(EgoDropHand),false,C);
    Error=TEXT("No reachable support patch for drop");
    for(float Forward:{0.f,-4.f,4.f,-8.f,8.f,-12.f,12.f})
    {
        const FVector Probe=Nominal+DropDirection*Forward;FHitResult Hit;
        if(!GetWorld()->LineTraceSingleByChannel(Hit,FVector(Probe.X,Probe.Y,DropFloor+80),FVector(Probe.X,Probe.Y,DropFloor-3),ECC_Visibility,Q) || Hit.ImpactNormal.Z<.97f || !Hit.GetComponent() || Hit.GetComponent()->Mobility!=EComponentMobility::Static)continue;
        const float Height=Hit.ImpactPoint.Z-DropFloor;
        if(A.GroundSupport?FMath::Abs(Height)>3:FMath::Abs(Height-A.SupportHeight)>12)continue;
        bool Patch=true;const FVector Side(DropDirection.Y,-DropDirection.X,0);
        for(FVector Offset:{DropDirection*3,-DropDirection*3,Side*3,-Side*3})
        {FHitResult Ht;const FVector P=Hit.ImpactPoint+Offset;Patch &= GetWorld()->LineTraceSingleByChannel(Ht,P+FVector(0,0,5),P-FVector(0,0,5),ECC_Visibility,Q) && Ht.GetComponent()==Hit.GetComponent() && Ht.ImpactNormal.Z>.97f && FMath::Abs(Ht.ImpactPoint.Z-Hit.ImpactPoint.Z)<1;}
        if(!Patch)continue;
        DropSupport=Hit.GetComponent();DropSupportTransform=DropSupport->GetComponentTransform();DropSupportNormal=Hit.ImpactNormal;
        DropPalmGoal=Hit.ImpactPoint+Hit.ImpactNormal;
        const FQuat Rotation=FQuat::FindBetweenNormals(Basis*H.Rotation*A.PalmNormal,-Hit.ImpactNormal)*(Basis*H.Rotation);
        DropHandGoal=FTransform(Rotation,DropPalmGoal-Rotation.RotateVector(H.PalmOffset));
        Error.Reset();const int32 Steps=FMath::CeilToInt(A.Duration*240);
        for(int32 I=1;I<=Steps && Error.IsEmpty();++I)CheckDropSegment(A.Duration*(I-1)/Steps,A.Duration*I/Steps,Error);
        if(Error.IsEmpty()){DropAssessment.SupportPoint=DropPalmGoal;DropAssessment.SupportKind=A.GroundSupport?TEXT("Ground"):TEXT("Rail");return true;}
    }
    return false;
}

FDropAssessment UHumanoidLocomotionComponent::InspectDrop(FVector Direction)
{
    if(DropActive){FDropAssessment Busy;Busy.Reason=TEXT("Drop already active");return Busy;}
    DropAssessment=FDropAssessment();
    auto Fail=[&](FString E){DropAssessment.Reason=E;return DropAssessment;};
    auto* C=CastChecked<ACharacter>(GetOwner());auto* M=C->GetCharacterMovement();auto* Cap=C->GetCapsuleComponent();
    if(!Status.Enabled || !ActionCatalog || !ActionCatalog->DropProfile || (!ActionCatalog->DropProfile->Action.IsValid() || !ActionCatalog->DropProfile->GroundAction.IsValid()))return Fail(TEXT("Install jump_down_rail profile first"));
    if(VaultActive || ObstacleJumpActive || RequestedAction!=INDEX_NONE || TurnAction!=INDEX_NONE || Status.Mode!=0 || ExitingStairs || !M->IsMovingOnGround() || !M->CurrentFloor.IsWalkableFloor())return Fail(TEXT("Drop requires supported mode-0 ground and no other action"));
    if(Direction.ContainsNaN() || FMath::Abs(Direction.Z)>.01f || !Direction.Normalize() || FVector::DotProduct(Direction,C->GetActorForwardVector())<.98f)return Fail(TEXT("Face a finite horizontal drop direction"));
    if(!C->GetActorScale3D().Equals(FVector::OneVector,.001f) || !C->GetMesh()->GetComponentScale().Equals(FVector::OneVector,.001f))return Fail(TEXT("Drop profile requires the unscaled SMPL character"));
    const auto& A=ActionCatalog->DropProfile->Action;
    DropStart=C->GetActorLocation();DropFloor=M->CurrentFloor.HitResult.ImpactPoint.Z;DropDirection=Direction;DropGravity=-M->GetGravityZ();
    if(DropGravity<1)return Fail(TEXT("Drop needs downward gravity"));
    const float MaxDrop=A.ReferenceDrop*A.MaxDropScale,MinDrop=A.ReferenceDrop*A.MinDropScale;
    const float Radius=Cap->GetScaledCapsuleRadius(),Half=Cap->GetScaledCapsuleHalfHeight();const FVector Side(-Direction.Y,Direction.X,0);
    FCollisionQueryParams Q(SCENE_QUERY_STAT(EgoDropProbe),false,C);
    auto Ground=[&](FVector P,FHitResult& H)
    {return GetWorld()->LineTraceSingleByChannel(H,FVector(P.X,P.Y,DropFloor+30),FVector(P.X,P.Y,DropFloor-MaxDrop-30),ECC_Visibility,Q) && H.ImpactNormal.Z>=M->GetWalkableFloorZ();};
    float Edge=-1;
    for(float D=5;D<=A.PreparationDistance+A.FlightDistance*1.15f;D+=2.f)
    {
        FHitResult H;if(!Ground(DropStart+Direction*D,H))return Fail(TEXT("No landing within the drop height limit"));
        const float Delta=DropFloor-H.ImpactPoint.Z;
        if(Delta< -80)return Fail(TEXT("Obstacle exceeds drop support height"));
        if(Delta>8){Edge=D-2;break;}
    }
    DropAssessment.EdgeDistance=Edge;
    if(Edge<0)return Fail(TEXT("No downward edge ahead"));
    // Keep preparation and takeoff above the platform, with room for the
    // trailing foot; land with a complete standing footprint beyond the edge.
    if(Edge<A.PreparationDistance+12 || Edge>A.PreparationDistance+Radius+18)return Fail(TEXT("Outside the clip's takeoff window"));
    FHitResult LaunchSupport;
    if(!Ground(DropStart+Direction*A.PreparationDistance,LaunchSupport) || FMath::Abs(LaunchSupport.ImpactPoint.Z-DropFloor)>3)return Fail(TEXT("Takeoff support is missing"));
    auto* Nav=FNavigationSystem::GetCurrent<UNavigationSystemV1>(GetWorld());
    if(!Nav)return Fail(TEXT("Landing NavMesh unavailable"));
    FString LastError=TEXT("No supported, clear drop landing");
    for(float Scale:{1.f,1.075f,1.15f,.925f,.85f})
    {
        FVector Landing=DropStart+Direction*(A.PreparationDistance+A.FlightDistance*Scale);FHitResult Hit;
        if(FVector::DotProduct(Landing-DropStart,Direction)-Edge<Radius+10 || !Ground(Landing,Hit))continue;
        const float Height=DropFloor-Hit.ImpactPoint.Z;
        if(Height<MinDrop || Height>MaxDrop){LastError=FString::Printf(TEXT("Drop %.1f outside profile %.1f..%.1f cm"),Height,MinDrop,MaxDrop);continue;}
        bool Support=true;
        for(int32 I=0;I<8 && Support;++I)
        {const float Angle=I*PI/4;FHitResult H;Support=Ground(Landing+(Direction*FMath::Cos(Angle)+Side*FMath::Sin(Angle))*(Radius+8),H) && FMath::Abs(H.ImpactPoint.Z-Hit.ImpactPoint.Z)<3;}
        if(!Support)continue;
        FNavLocation NavPoint;
        if(!Nav->ProjectPointToNavigation(Hit.ImpactPoint,NavPoint,FVector(20,20,25)) || FVector::Dist2D(NavPoint.Location,Landing)>12 || FMath::Abs(NavPoint.Location.Z-Hit.ImpactPoint.Z)>15){LastError=TEXT("Landing is not on nearby lower NavMesh");continue;}
        Landing.Z=Hit.ImpactPoint.Z+Half+2.f;
        if(GetWorld()->OverlapBlockingTestByChannel(Landing,FQuat::Identity,Cap->GetCollisionObjectType(),FCollisionShape::MakeCapsule(Radius,Half),Q,FCollisionResponseParams(Cap->GetCollisionResponseToChannels())))
        {LastError=TEXT("Standing drop landing is obstructed");continue;}
        DropAssessment.Height=Height;DropAssessment.Landing=Landing;
        FString RailError;for(bool GroundSupport:{false,true})
        {
            DropGroundSupport=GroundSupport;const auto& Variant=DropAction();
            DropRootStart=FVector(DropStart.X,DropStart.Y,DropFloor+Variant.PelvisHeight+20);
            DropMeshOffset=FVector(0,0,-Variant.PelvisHeight-20);
            const FVector Release=DropRootStart+C->GetMesh()->GetComponentQuat().RotateVector(Variant.Sample(Variant.ReleaseTime).Travel);
            const FVector End=Landing+(DropRootStart-DropStart);const float Vz=Variant.ReleaseVelocityZ;
            if(Release.Z<=End.Z)continue;
            DropFlight=(Vz+FMath::Sqrt(Vz*Vz+2*DropGravity*(Release.Z-End.Z)))/DropGravity;
            DropVelocity=(End-Release)/DropFlight;DropVelocity.Z=Vz;DropAssessment.FlightTime=DropFlight;
            if(FitDropHand(LastError)){DropAssessment.CanDrop=true;return DropAssessment;}
            if(!GroundSupport)RailError=LastError;else LastError=TEXT("Rail: ")+RailError+TEXT(" | Ground: ")+LastError;
        }
    }
    return Fail(LastError);
}

bool UHumanoidLocomotionComponent::RequestDrop(FVector Direction,FString& Error)
{
    if(!InspectDrop(Direction).CanDrop){Error=DropAssessment.Reason;return false;}
    auto* C=CastChecked<ACharacter>(GetOwner());auto* M=C->GetCharacterMovement();auto* AI=Cast<AAIController>(C->GetController());auto* F=AI?AI->GetPathFollowingComponent():nullptr;
    if(F && F->GetStatus()!=EPathFollowingStatus::Moving && F->GetStatus()!=EPathFollowingStatus::Idle){Error=TEXT("Navigation already paused");return false;}
    C->GetMesh()->HandleExistingParallelEvaluationTask(true,true);
    DropRequestID=0;
    if(F && F->GetStatus()==EPathFollowingStatus::Moving){DropRequestID=F->GetCurrentRequestId().GetID();F->PauseMove(FAIRequestID::CurrentRequest,EPathFollowingVelocityMode::Reset);}
    M->StopMovementKeepPathing();C->ConsumeMovementInputVector();DropOriginalOrient=M->bOrientRotationToMovement;M->bOrientRotationToMovement=false;
    DropOriginalRadius=C->GetCapsuleComponent()->GetUnscaledCapsuleRadius();DropOriginalHalf=C->GetCapsuleComponent()->GetUnscaledCapsuleHalfHeight();DropOriginalMesh=C->GetMesh()->GetRelativeLocation();
    DropHands[0]=DropHands[1]=FEgoHandIKTarget();DropActive=true;DropStarted=false;DropClock=DropWait=0;ClearCrossStep();SetIdle(false);
    BeginDropBounds();
    auto* MM=AnimNode<FAnimNode_MotionMatching>(C->GetMesh()->GetAnimInstance());
    MM->SetDatabaseToSearch(DropAction().Database,EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
    MatchingFloat(MM,TEXT("SearchThrottleTime"),0);MatchingFloat(MM,TEXT("BlendTime"),.15f);MatchingFloat(MM,TEXT("PlayRateMultiplier"),0);
    Status.Action=TEXT("jump_down_rail");Status.Stage=TEXT("DropPreparing");Status.Terrain=TEXT("DownwardLedge");Status.Error.Reset();++Status.ActionChanges;return true;
}

void UHumanoidLocomotionComponent::FinishDrop(bool Success,bool Falling)
{
    if(!DropActive)return;auto* C=CastChecked<ACharacter>(GetOwner());auto* M=C->GetCharacterMovement();
    DropHands[0]=DropHands[1]=FEgoHandIKTarget();Status.LeftHandWeight=Status.RightHandWeight=0;
    if(DropStarted)
    {
        const FVector Target=Success?DropAssessment.Landing:C->GetActorLocation()+(DropStart-DropRootStart);
        C->GetCapsuleComponent()->SetCapsuleSize(DropOriginalRadius,DropOriginalHalf,false);
        C->SetActorLocation(Target,false);C->GetMesh()->SetRelativeLocation(DropOriginalMesh);
    }
    M->bOrientRotationToMovement=DropOriginalOrient;M->MaxWalkSpeed=Status.RequestedSpeed;
    M->SetMovementMode(Falling?MOVE_Falling:MOVE_Walking);M->bForceNextFloorCheck=true;
    auto* AI=Cast<AAIController>(C->GetController());auto* F=AI?AI->GetPathFollowingComponent():nullptr;
    if(DropRequestID && F && F->GetCurrentRequestId().GetID()==DropRequestID && F->GetStatus()==EPathFollowingStatus::Paused)
    {
        if(Success){const auto Path=F->GetPath();const FVector Goal=Path.IsValid()?Path->GetEndLocation():C->GetActorLocation();const float Acceptance=F->GetAcceptanceRadius();F->ResumeMove();
            if(F->GetStatus()==EPathFollowingStatus::Idle && Path.IsValid() && FVector::Dist2D(Goal,C->GetActorLocation())>Acceptance+10)AI->MoveToLocation(Goal,Acceptance,false,true,true,false,nullptr,false);}
        else AI->StopMovement();
    }
    const bool Moving=Success && F && F->GetStatus()==EPathFollowingStatus::Moving;
    GroundAction=ActionCatalog->Select(Status.RequestedSpeed,GroundAction);GroundDatabase=ActionCatalog->GroundActions[GroundAction].Database;IdleActive=!Moving;
    if(auto* MM=AnimNode<FAnimNode_MotionMatching>(C->GetMesh()->GetAnimInstance()))
    {MM->SetDatabaseToSearch(Moving?GroundDatabase.Get():ActionCatalog->IdleDatabase.Get(),EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
        MatchingFloat(MM,TEXT("SearchThrottleTime"),0);MatchingFloat(MM,TEXT("BlendTime"),.2f);MatchingFloat(MM,TEXT("PlayRateMultiplier"),Moving?ActionCatalog->PlaybackRate(GroundAction,Status.RequestedSpeed):1);}
    DropActive=false;GroundIKAlpha=Falling?0:1;TurnCooldown=.25f;
    DropBoundsRecovery=.25f; // keep bounds valid through the .2 s exit blend
    Status.Action=Moving?ActionCatalog->GroundActions[GroundAction].Name:FName(TEXT("idle_neutral"));Status.Stage=Success?(Moving?TEXT("Walking"):TEXT("Idle")):TEXT("DropFailed");++Status.ActionChanges;
    if(DropDisablePending){DropDisablePending=false;Disable();}
}

bool UHumanoidLocomotionComponent::UpdateDrop(float Dt)
{
    auto* C=CastChecked<ACharacter>(GetOwner());auto* M=C->GetCharacterMovement();auto* MM=AnimNode<FAnimNode_MotionMatching>(C->GetMesh()->GetAnimInstance());const auto& A=DropAction();
    DropWait+=Dt;M->StopMovementKeepPathing();C->ConsumeMovementInputVector();
    if(!DropStarted)
    {
        if(MM->GetAnimAsset()!=A.Animation || MM->AnimPlayers.IsEmpty()){if(DropWait>2){Status.Error=TEXT("Drop animation database not ready");FinishDrop(false);}return true;}
        if(FVector::Dist(C->GetActorLocation(),DropStart)>2){Status.Error=TEXT("Drop entry moved while preparing");FinishDrop(false);return true;}
        M->SetMovementMode(MOVE_Custom);C->GetCapsuleComponent()->SetCapsuleSize(18,38,false);
        C->SetActorLocation(DropRootStart,false);
        C->GetMesh()->SetRelativeLocation(C->GetActorTransform().InverseTransformVectorNoScale(DropMeshOffset));
        DropStarted=true;
    }
    M->SetMovementMode(MOVE_Custom);
    // Advance preparation/recovery at authored speed and map only the flight to
    // the measured gravity trajectory. Split at phase boundaries for large Dt.
    float Remaining=Dt,Next=DropClock;
    while(Remaining>SMALL_NUMBER && Next<A.Duration)
    {const bool Air=Next>=A.ReleaseTime && Next<A.LandingTime;const float Rate=Air?(A.LandingTime-A.ReleaseTime)/DropFlight:1.f;
        const float End=Next<A.ReleaseTime?A.ReleaseTime:Air?A.LandingTime:A.Duration;const float Step=FMath::Min(Remaining,(End-Next)/Rate);
        Next=FMath::Min(End,Next+Step*Rate);Remaining-=Step;if(End-Next<1.e-5f)Next=End;}
    FString Error;const int32 Steps=FMath::Max(1,FMath::CeilToInt((Next-DropClock)*120));
    for(int32 I=1;I<=Steps && Error.IsEmpty();++I)CheckDropSegment(FMath::Lerp(DropClock,Next,float(I-1)/Steps),FMath::Lerp(DropClock,Next,float(I)/Steps),Error);
    if(Error.IsEmpty() && Next>=A.Duration)
    {
        auto* Cap=C->GetCapsuleComponent();FCollisionQueryParams Q(SCENE_QUERY_STAT(EgoDropRestore),false,C);
        if(GetWorld()->OverlapBlockingTestByChannel(DropAssessment.Landing,FQuat::Identity,Cap->GetCollisionObjectType(),FCollisionShape::MakeCapsule(DropOriginalRadius,DropOriginalHalf),Q,FCollisionResponseParams(Cap->GetCollisionResponseToChannels())))Error=TEXT("Drop standing landing became obstructed");
    }
    if(!Error.IsEmpty()){Status.Error=Error;const bool Air=DropClock>A.TakeoffTime && DropClock<A.LandingTime;FinishDrop(false,Air);return true;}
    // Move along the same checked subsegments. A single frame-sized chord can
    // cut the ledge corner even when the sampled curved flight is clear.
    const float FromClock=DropClock;
    for(int32 I=1;I<=Steps;++I)
    {
        const float T=FMath::Lerp(FromClock,Next,float(I)/Steps);FHitResult Hit;
        M->SafeMoveUpdatedComponent(DropPosition(T)-C->GetActorLocation(),C->GetActorQuat(),true,Hit);
        if(Hit.IsValidBlockingHit()){Status.Error=TEXT("Drop movement blocked after recheck");FinishDrop(false,T>A.TakeoffTime && T<A.LandingTime);return true;}
        DropClock=T;
    }
    DropClock=Next;MM->AnimPlayers[0].GetAssetPlayerNode()->SetAccumulatedTime(Next);MatchingFloat(MM,TEXT("SearchThrottleTime"),100000);MatchingFloat(MM,TEXT("PlayRateMultiplier"),0);
    const FQuat Basis=C->GetMesh()->GetComponentQuat();
    const FVector Nominal=DropRootStart+DropMeshOffset+Basis.RotateVector(A.SupportHand.Wrist);
    const FVector AuthoredWrist=DropPosition(Next)+DropMeshOffset+Basis.RotateVector(A.Sample(Next).Body[9]);
    const FQuat ContactDelta=(DropHandGoal.GetRotation()*(Basis*A.SupportHand.Rotation).Inverse()).GetNormalized();
    DropHands[0].Wrist=FTransform((ContactDelta*Basis*A.WristRotation(Next)).GetNormalized(),
        AuthoredWrist+DropHandGoal.GetLocation()-Nominal);
    DropHands[0].Weight=A.SupportHand.Weight(Next);
    Status.LeftHandWeight=DropHands[0].Weight;Status.RightHandWeight=0;Status.LeftHandGoal=DropHandGoal.GetLocation();
    // Do not let ground IK reach up to the old ledge during flight/recovery.
    GroundIKAlpha=Next<A.LandingTime?0.f:FMath::Clamp((Next-A.LandingTime)/.2f,0.f,1.f);
    Status.Stage=Next<A.TakeoffTime?TEXT("DropTakeoff"):Next<A.LandingTime?TEXT("DropAirborne"):TEXT("DropLanding");
    Status.Animation=GetPathNameSafe(A.Animation);Status.AnimationTime=Next;Status.AnimationRate=1;Status.AppliedSpeed=FVector::Dist2D(C->GetActorLocation(),LastLocation)/Dt;LastLocation=C->GetActorLocation();
    if(Next>=A.Duration)FinishDrop(true);return true;
}

FDropAssessment UHumanoidLocomotionLibrary::InspectDrop(AActor* Humanoid,FVector Direction)
{if(IsValid(Humanoid))if(auto* C=Humanoid->FindComponentByClass<UHumanoidLocomotionComponent>())return C->InspectDrop(Direction);FDropAssessment R;R.Reason=TEXT("Enable automatic locomotion first");return R;}
FHumanoidLocomotionStatus UHumanoidLocomotionLibrary::RequestDrop(AActor* Humanoid,FVector Direction)
{auto S=GetLocomotionStatus(Humanoid);if(!S.Enabled)return Failure(TEXT("Enable automatic locomotion first"));auto* C=Humanoid->FindComponentByClass<UHumanoidLocomotionComponent>();FString Error;if(!C->RequestDrop(Direction,Error))return Failure(Error);return C->Status;}
