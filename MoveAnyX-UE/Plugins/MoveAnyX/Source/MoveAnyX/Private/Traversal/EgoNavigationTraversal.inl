// Opt-in reactive execution along the LIVE UE path. No scene labels, fixture
// coordinates, user-authored approach nodes or test-script action requests.
namespace EgoNavigationTraversal
{
bool LandingFits(const TArray<FVector>& Route,FVector Landing,float Edge,float Radius)
{
    float Best=MAX_flt,Progress=0,Length=0;
    for(int32 I=1;I<Route.Num();++I)
    {
        FVector A=Route[I-1],B=Route[I];A.Z=B.Z=Landing.Z=0;
        const FVector Delta=B-A;const float Segment=Delta.Size();if(Segment<.1f)continue;
        const float T=FMath::Clamp(float(FVector::DotProduct(Landing-A,Delta)/Delta.SizeSquared()),0.f,1.f);
        const float Distance=FVector::Dist2D(Landing,A+Delta*T);
        if(Distance<Best){Best=Distance;Progress=Length+Segment*T;}
        Length+=Segment;
    }
    return Best<=FMath::Max(20.f,Radius) && Progress>Edge+Radius+8.f && Progress<Length-20.f;
}
}

void UHumanoidLocomotionComponent::SetAutomaticNavigationTraversal(bool Enabled,float MaxHeight)
{
    Status.AutomaticNavigationTraversal=Enabled;
    NavigationMaxObstacleHeight=MaxHeight;NavigationProbeWait=0;NavigationProbeRequest=0;
    NavigationVaultApproachSurface.Reset();NavigationVaultApproachActive=false;
    Status.NavigationDecision=Enabled?TEXT("Scanning"):TEXT("Disabled");
    Status.NavigationDecisionReason.Reset();
}

FHumanoidLocomotionStatus UHumanoidLocomotionLibrary::SetAutomaticNavigationTraversal(AActor* Humanoid,bool Enabled,float MaxObstacleHeight)
{
    auto Result=GetLocomotionStatus(Humanoid);
    if(!Result.Enabled || !FMath::IsFinite(MaxObstacleHeight) || MaxObstacleHeight<8.f || MaxObstacleHeight>120.f)
    {Result.Error=TEXT("Enable automatic locomotion first and supply an obstacle limit in 8..120 cm");return Result;}
    auto* Component=Humanoid->FindComponentByClass<UHumanoidLocomotionComponent>();
    Component->SetAutomaticNavigationTraversal(Enabled,MaxObstacleHeight);return Component->Status;
}

bool UHumanoidLocomotionComponent::PlanVaultApproach(FVector Incoming,float Height,FVector Goal,FString& Reason)
{
    auto* C=CastChecked<ACharacter>(GetOwner());auto* M=C->GetCharacterMovement();auto* Capsule=C->GetCapsuleComponent();
    auto* Nav=FNavigationSystem::GetCurrent<UNavigationSystemV1>(GetWorld());if(!Nav)return false;
    if (!PrepareVaultGeometry(*C->GetMesh())) return false;
    const auto& A=VaultGeometry();
    const float Floor=M->CurrentFloor.HitResult.ImpactPoint.Z;
    const float MeshFloor=C->GetMesh()->GetComponentLocation().Z-Floor;
    if(Height-(A.bGroundReferencedSamples ? 0.f : MeshFloor)<A.ReferenceHeight-A.MaxLowerHeightAdjustment || Height>NavigationMaxObstacleHeight)return false;
    Incoming=Incoming.GetSafeNormal2D();if(Incoming.IsNearlyZero())return false;
    const FVector Start(C->GetActorLocation().X,C->GetActorLocation().Y,Floor+2.f);
    FCollisionQueryParams Q(SCENE_QUERY_STAT(EgoVaultApproach),false,C);
    FHitResult Face;const FVector Probe=Start+FVector(0,0,Height*.5f);
    if(!GetWorld()->LineTraceSingleByChannel(Face,Probe,Probe+Incoming*450.f,ECC_Visibility,Q)
        || !Face.GetComponent() || Face.GetComponent()->Mobility!=EComponentMobility::Static)return false;
    if(NavigationVaultApproachSurface==Face.GetComponent() && FVector::DistSquared2D(Goal,NavigationVaultApproachGoal)<25.f*25.f)return false;
    // Commit to at most one local approach per encountered surface/destination.
    // A late approach is allowed to fail; never walk backwards to manufacture a launch.
    NavigationVaultApproachSurface=Face.GetComponent();NavigationVaultApproachGoal=Goal;
    struct FCandidate { FVector Entry,Direction; TArray<FVector> Walk; float Cost,Added,Angle; };
    TArray<FCandidate> Candidates;TArray<FVector> CheckedNormals;
    auto AddFace=[&](const FHitResult& Hit)
    {
        const FVector Normal=-Hit.ImpactNormal.GetSafeNormal2D();
        if(Normal.IsNearlyZero() || FVector::DotProduct(Normal,Incoming)<.35f
            || FVector::DotProduct(Goal-Hit.ImpactPoint,Normal)<Capsule->GetScaledCapsuleRadius()+20)return;
        for(const FVector& Checked:CheckedNormals)if(FVector::DotProduct(Checked,Normal)>.99f)return;
        CheckedNormals.Add(Normal);
        float Depth=0;
        for(float D=2*VaultBodyScale;D<=200*VaultBodyScale;D+=4*VaultBodyScale)
        {
            const FVector P=Hit.ImpactPoint+Normal*D;FHitResult Top;
            if(!GetWorld()->LineTraceSingleByChannel(Top,FVector(P.X,P.Y,Floor+180*VaultBodyScale),FVector(P.X,P.Y,Floor-30*VaultBodyScale),ECC_Visibility,Q)
                || Top.GetComponent()!=Face.GetComponent() || Top.ImpactNormal.Z<.98f)break;
            Depth=D;
        }
        if(Depth<24*VaultBodyScale || Depth>=198*VaultBodyScale)return;
        float Nominal=0;for(const auto& H:A.Hands)Nominal+=(H.Wrist+H.Rotation.RotateVector(H.PalmOffset)).Y*.5f;
        const FVector Side(Normal.Y,-Normal.X,0);
        const float Delta=FMath::FindDeltaAngleDegrees(Incoming.Rotation().Yaw,Normal.Rotation().Yaw);
        // Prefer keeping the incoming angle; only bend as far as needed. Face-normal
        // alignment is a candidate, not a mandatory detour and turn animation.
        TArray<float> Angles{0.f};
        for(float Angle:{10.f,20.f,30.f})Angles.AddUnique(FMath::Sign(Delta)*FMath::Min(Angle,FMath::Abs(Delta)));
        for(float Angle:Angles)for(float Lateral:{0.f,-12.f,12.f,-24.f,24.f,-48.f,48.f,-72.f,72.f,-96.f,96.f,-120.f,120.f})for(float Scale:{1.f,1.08f,.92f})
        {
            const FVector Direction=Incoming.RotateAngleAxis(Angle,FVector::UpVector);
            const float Dot=FVector::DotProduct(Direction,Normal);if(Dot<.5f)continue;
            FVector Entry=Hit.ImpactPoint+Direction*(Depth*.5f/Dot-Nominal*Scale)+Side*Lateral;Entry.Z=Floor+2;
            const float Forward=FVector::DotProduct(Entry-Start,Incoming);
            const float LateralDistance=FMath::Abs((Entry-Start).X*Incoming.Y-(Entry-Start).Y*Incoming.X);
            const float RunIn=FMath::Clamp(Status.RequestedSpeed*.15f,35.f,60.f);
            if(Forward<RunIn+30.f || LateralDistance>55.f)continue;
            FNavLocation Projected;
            if(!Nav->ProjectPointToNavigation(Entry,Projected,FVector(12,12,25)) || FVector::Dist2D(Entry,Projected.Location)>3)continue;
            Entry=Projected.Location;
            // A tangent-continuous bend followed by a speed-aware straight run-in.
            // No corner graph, retreating staging point, or stop-and-turn is permitted.
            const FVector Align=Entry-Direction*RunIn;
            const float Length=FVector::Dist2D(Start,Align);
            if(Length<30.f)continue;
            TArray<FVector> Walk{Start};float Travel=0;bool Natural=true;FVector PreviousDirection=Incoming;
            for(int32 I=1;I<=6;++I)
            {
                const float T=float(I)/6.f,T2=T*T,T3=T2*T;
                FVector P=(2*T3-3*T2+1)*Start+(T3-2*T2+T)*Incoming*Length
                    +(-2*T3+3*T2)*Align+(T3-T2)*Direction*Length;
                P.Z=Floor+2;
                const FVector Segment=P-Walk.Last();const FVector D=Segment.GetSafeNormal2D();
                if(FVector::DotProduct(D,Incoming)<.8660254f || FVector::DotProduct(D,PreviousDirection)<.9781476f)
                {Natural=false;break;} // <=30deg from incoming; <=12deg between samples
                Travel+=Segment.Size2D();Walk.Add(P);PreviousDirection=D;
            }
            if(!Natural || FVector::DotProduct(PreviousDirection,Direction)<.99f)continue;
            Travel+=FVector::Dist2D(Walk.Last(),Entry);Walk.Add(Entry);
            const float Added=Travel-Forward;
            if(Added>30.f || Travel>Forward*1.15f)continue;
            Candidates.Add({Entry,Direction,MoveTemp(Walk),Added+FMath::Abs(Angle)*.4f+LateralDistance*.25f,Added,Angle});
        }
    };
    AddFace(Face);
    for(float Angle:{-15.f,15.f,-30.f,30.f})
    {
        FHitResult Adjacent;
        if(GetWorld()->LineTraceSingleByChannel(Adjacent,Probe,Probe+Incoming.RotateAngleAxis(Angle,FVector::UpVector)*450.f,ECC_Visibility,Q)
            && Adjacent.GetComponent()==Face.GetComponent())AddFace(Adjacent);
    }
    Candidates.Sort([](const FCandidate& A,const FCandidate& B){return A.Cost<B.Cost;});
    // Distribute expensive full-animation checks across headings so small
    // position variants of the first heading cannot starve the other angles.
    TMap<int32,int32> EvaluationsByAngle;
    for(auto& Candidate:Candidates)
    {
        int32& Evaluated=EvaluationsByAngle.FindOrAdd(FMath::RoundToInt(Candidate.Angle));
        if(Evaluated>=10)continue;
        FHitResult Hit;int32 Budget=4000;FVector NavHit;bool OnNav=true;
        for(int32 I=1;I<Candidate.Walk.Num();++I)
            if(UNavigationSystemV1::NavigationRaycast(GetWorld(),Candidate.Walk[I-1],Candidate.Walk[I],NavHit,{},C->GetController())){OnNav=false;break;}
        if(!OnNav || !EgoClearanceRoute::Check(C,Candidate.Walk,Hit,Budget))continue;
        ++Evaluated;
        const auto Assessment=InspectObstacleVault(Candidate.Direction,&Candidate.Entry);
        if(!Assessment.CanVault)continue;
        const FVector Landing=Assessment.Landing-FVector(0,0,Capsule->GetScaledCapsuleHalfHeight());
        if(UNavigationSystemV1::NavigationRaycast(GetWorld(),Candidate.Entry,Landing,NavHit,{},C->GetController()))continue;
        const auto* Exit=UNavigationSystemV1::FindPathToLocationSynchronously(GetWorld(),Landing,Goal,C);
        if(!Exit || !Exit->IsValid() || Exit->IsPartial() || Exit->PathPoints.Num()<2 || FVector::Dist2D(Exit->PathPoints.Last(),Goal)>20)continue;
        if(FVector::DotProduct((Exit->PathPoints[1]-Landing).GetSafeNormal2D(),Incoming)<.5f)continue;
        // A proven launch already on the live route needs no path replacement.
        const FVector Offset=Candidate.Entry-Start;
        if(FMath::Abs(Candidate.Angle)<.1f && FMath::Abs(Offset.X*Incoming.Y-Offset.Y*Incoming.X)<3.f)
        {Reason=TEXT("Validated direct launch ahead; retain current navigation");return false;}
        TArray<FVector> Route=MoveTemp(Candidate.Walk);
        // Keep the path tangent through the launch window; otherwise look-ahead
        // starts steering toward the clip's lateral landing before takeoff.
        Route.Last()=Candidate.Entry+Candidate.Direction*45.f;
        Route.Add(Landing);
        for(int32 I=1;I<Exit->PathPoints.Num();++I)Route.Add(Exit->PathPoints[I]);
        if(!EgoClearanceRoute::Follow(C,Route,true))continue;
        NavigationVaultApproachActive=true;NavigationVaultApproachEntry=Candidate.Entry;
        NavigationVaultApproachDirection=Candidate.Direction;
        Reason=FString::Printf(TEXT("Single forward approach: heading %.1f deg, extra %.1f cm; support, body clearance and landing verified"),Candidate.Angle,Candidate.Added);
        return true;
    }
    Reason=TEXT("No short forward approach; preserve current route until direct launch or one safe bypass");
    return false;
}

bool UHumanoidLocomotionComponent::UpdateAutomaticNavigationTraversal(float Dt)
{
    if(!Status.AutomaticNavigationTraversal || !Status.Enabled || !ActionCatalog)return false;
    auto* C=CastChecked<ACharacter>(GetOwner());auto* M=C->GetCharacterMovement();
    auto* AI=Cast<AAIController>(C->GetController());auto* Following=AI?AI->GetPathFollowingComponent():nullptr;
    if(!Following || Following->GetStatus()!=EPathFollowingStatus::Moving || !Following->GetPath().IsValid())return false;
    if(DropActive || VaultActive || ObstacleJumpActive || RequestedAction!=INDEX_NONE || TurnAction!=INDEX_NONE ||
       Status.Mode!=0 || ExitingStairs || CrossStepActive || !M->IsMovingOnGround())return false;
    const uint32 Request=Following->GetCurrentRequestId().GetID();
    if(Request!=NavigationProbeRequest){NavigationProbeRequest=Request;NavigationProbeWait=0;NavigationVaultApproachSurface.Reset();NavigationVaultApproachActive=false;}
    auto Commit=[&](FName Decision,const FString& Reason)
    {
        if(Decision!=TEXT("VaultApproach"))NavigationVaultApproachActive=false;
        Status.NavigationDecision=Decision;Status.NavigationDecisionReason=Reason;++Status.NavigationDecisions;
        Status.NavigationRoute.Reset();
        if(Following->GetPath().IsValid())for(const auto& P:Following->GetPath()->GetPathPoints())Status.NavigationRoute.Add(P.Location);
    };
    if(NavigationVaultApproachActive && NavigationVaultApproachSurface.IsValid())
    {
        const FVector Direction=NavigationVaultApproachDirection;
        FVector Delta=NavigationVaultApproachEntry-C->GetActorLocation();Delta.Z=0;
        const float Ahead=FVector::DotProduct(Delta,Direction);
        const float Side=FMath::Abs(Delta.X*Direction.Y-Delta.Y*Direction.X);
        const float FrameTravel=M->Velocity.Size2D()*Dt;
        const float Yaw=FMath::Abs(FMath::FindDeltaAngleDegrees(C->GetActorRotation().Yaw,Direction.Rotation().Yaw));
        if(Ahead<-.1f)NavigationVaultApproachActive=false;
        else if(Side<=3.f && Delta.Size2D()<=FrameTravel+.01f && Yaw<=FMath::Min(1.f,FMath::Abs(M->RotationRate.Yaw)*Dt))
        {
            // Ordinary path following may step over a narrow launch interval.
            // Consume only this frame's forward travel to the already verified
            // entry, with a full capsule sweep, then hand movement to the vault.
            // No retreat, teleport, speed ramp, or extra alignment action.
            const auto Preview=InspectObstacleVault(Direction,&NavigationVaultApproachEntry);
            if(Preview.CanVault)
            {
                FHitResult Hit;
                M->SafeMoveUpdatedComponent(Delta,Direction.Rotation().Quaternion(),true,Hit);
                FString Error;
                if(!Hit.IsValidBlockingHit() && FVector::Dist2D(C->GetActorLocation(),NavigationVaultApproachEntry)<.1f
                    && RequestObstacleVault(Direction,Error))
                {Commit(TEXT("Vault"),TEXT("Reached the planned forward entry within one collision-checked movement frame"));return true;}
                // A dynamic change may still invalidate contact. Keep the moved
                // distance inside this frame's budget and re-evaluate safely.
                NavigationVaultApproachActive=false;M->StopMovementKeepPathing();
                return true;
            }
        }
    }
    NavigationProbeWait-=Dt;if(NavigationProbeWait>0)return false;
    // A runner can cross the entire valid launch interval between 50 ms
    // probes. Once an approach is planned, evaluate every movement frame;
    // retain the caller's speed and the ordinary scanning interval elsewhere.
    NavigationProbeWait=Status.NavigationDecision==TEXT("VaultApproach")?0.f:.05f;
    const FVector Start=C->GetActorLocation();
    const FVector Direction=(PathPoint(40.f)-Start).GetSafeNormal2D();
    if(Direction.IsNearlyZero() || FVector::DotProduct(Direction,C->GetActorForwardVector())<.98f)return false;
    const float Floor=M->CurrentFloor.HitResult.ImpactPoint.Z;
    const float Radius=C->GetCapsuleComponent()->GetScaledCapsuleRadius();
    FCollisionQueryParams Q(SCENE_QUERY_STAT(EgoNavigationTraversal),false,C);
    TArray<FVector> LocalRoute{FVector(Start.X,Start.Y,Floor)};
    float Edge=-1,Height=0,PreviousZ=Floor;
    for(float D=5;D<=450.f;D+=5.f)
    {
        const FVector P=PathPoint(D);const FVector Flat=P-Start;
        // Do not anticipate across a corner before the ordinary turn completes.
        if(FMath::Abs(Flat.X*Direction.Y-Flat.Y*Direction.X)>15.f || FVector::Dist2D(P,LocalRoute.Last())<1.f)break;
        FHitResult Hit;
        if(!GetWorld()->LineTraceSingleByChannel(Hit,FVector(P.X,P.Y,Floor+180),FVector(P.X,P.Y,Floor-80),ECC_Visibility,Q) || Hit.ImpactNormal.Z<.7f)break;
        if(Edge<0 && Hit.ImpactPoint.Z-PreviousZ>=6.f){Edge=D-5.f;Height=Hit.ImpactPoint.Z-Floor;}
        PreviousZ=Hit.ImpactPoint.Z;LocalRoute.Add(Hit.ImpactPoint);
    }
    if(Edge<0 || Edge>400.f)return false;
    FString StepReason,CrossReason;float Rise=0;FVector Crossing=FVector::ZeroVector;
    if(EgoStepTraversal::Check(C,LocalRoute,Rise,StepReason))
    {
        if(Status.NavigationDecision!=TEXT("Step"))Commit(TEXT("Step"),StepReason);
        NavigationProbeWait=.3f;return false;
    }
    if(EgoStepTraversal::Check(C,LocalRoute,Rise,CrossReason,&Crossing))
    {
        ArmCrossStep(Crossing,Direction);Commit(TEXT("CrossStep"),CrossReason);return false;
    }
    TArray<FVector> Remaining{FVector(Start.X,Start.Y,Floor)};
    const auto& Points=Following->GetPath()->GetPathPoints();
    for(int32 I=Following->GetNextPathIndex();I<Points.Num();++I)Remaining.Add(Points[I].Location);
    const FVector Goal=Following->GetPath()->GetEndLocation();
    FString JumpReason,VaultReason;
    if(Height<=NavigationMaxObstacleHeight)
    {
        const auto Jump=InspectObstacleJump(Direction);JumpReason=Jump.Reason;
        if(Jump.CanJump && !EgoNavigationTraversal::LandingFits(Remaining,Jump.Landing,Edge,Radius))JumpReason=TEXT("Jump landing does not advance within the remaining route");
        if(Jump.CanJump && EgoNavigationTraversal::LandingFits(Remaining,Jump.Landing,Edge,Radius))
        {
            FString Error;
            if(RequestObstacleJump(Direction,Error)){Commit(TEXT("Jump"),TEXT("Measured launch and landing fit the active UE path"));return true;}
            JumpReason=Error;
        }
        const auto Vault=InspectObstacleVault(Direction);VaultReason=Vault.Reason;
        if(Vault.CanVault && !EgoNavigationTraversal::LandingFits(Remaining,Vault.Landing,Edge,Radius))VaultReason=TEXT("Vault landing does not advance within the remaining route");
        if(Vault.CanVault && EgoNavigationTraversal::LandingFits(Remaining,Vault.Landing,Edge,Radius))
        {
            FString Error;
            if(RequestObstacleVault(Direction,Error)){Commit(TEXT("Vault"),TEXT("Reachable hand support and landing fit the active UE path"));return true;}
            VaultReason=Error;
        }
        FString ApproachReason;
        // Evaluate while there is still forward room for a gentle bend. Late
        // failures never send the character back to a manufactured staging point.
        if(PlanVaultApproach(Direction,Height,Goal,ApproachReason))
        {
            Commit(TEXT("VaultApproach"),ApproachReason);
            NavigationProbeRequest=Following->GetCurrentRequestId().GetID();NavigationProbeWait=0.f;
            return true;
        }
    }
    else VaultReason=FString::Printf(TEXT("Obstacle %.1f exceeds automatic navigation limit %.1f"),Height,NavigationMaxObstacleHeight);
    // A distant rejection can simply mean the launch window has not been reached.
    // Keep approaching, but decide a safe detour before the capsule hits the wall.
    if(Edge>Radius+65.f)return false;
    TArray<FVector> Detour;bool UsedDetour=false;
    const FString Reason=FString::Printf(TEXT("Step: %s; Jump: %s; Vault: %s"),*StepReason,*JumpReason,*VaultReason);
    if(EgoClearanceRoute::Find(C,Remaining[0],Goal,Detour,UsedDetour) && EgoClearanceRoute::Follow(C,Detour))
    {Commit(TEXT("Bypass"),Reason);NavigationProbeRequest=Following->GetCurrentRequestId().GetID();NavigationProbeWait=.5f;return true;}
    UHumanoidNavigationLibrary::CancelNavigation(C);
    Commit(TEXT("Blocked"),Reason+TEXT("; no capsule-clear route to the original goal"));
    // Cancellation clears its message. Preserve the actual policy failure for
    // callers polling navigation, instead of reporting an empty failed target.
    if (auto* State=C->FindComponentByClass<UHumanoidNavigationStateComponent>())
    {
        State->Status.State=EHumanoidNavigationState::Failed;
        State->Status.Error=Status.NavigationDecisionReason;
    }
    SetIdle(true);return true;
}
