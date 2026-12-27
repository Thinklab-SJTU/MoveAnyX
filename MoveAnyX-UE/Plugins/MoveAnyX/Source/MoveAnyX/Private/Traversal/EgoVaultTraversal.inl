// The navigation policy chooses an action from measured geometry; the executor
// owns one bounded traversal. No fixture labels or test destinations are read.
namespace EgoVault
{
constexpr float Radius=18.f, Half=38.f, TorsoOffset=20.f;
FVector WorldVector(const FVector& P, const FVector& Direction)
{ return Direction*P.Y + FVector(Direction.Y,-Direction.X,0)*P.X + FVector(0,0,P.Z); }
FQuat WorldRotation(const FVector& Direction)
{ return FQuat(FVector::UpVector, FMath::Atan2(Direction.Y, Direction.X) - HALF_PI); }
double HandCorrectionLimit(const FEgoVaultAction& Action, double Length)
{
    return Action.Legs.IsEmpty() ? Action.MaxHandCorrection
        : FMath::Max(double(Action.MaxHandCorrection), Length);
}
}

bool UHumanoidLocomotionComponent::PrepareVaultGeometry(const USkeletalMeshComponent& Mesh)
{
    const FVector Scale = Mesh.GetComponentScale();
    if (Scale.ContainsNaN() || Scale.GetMin() <= UE_SMALL_NUMBER ||
        Scale.GetMax() - Scale.GetMin() > KINDA_SMALL_NUMBER * Scale.GetMax())
        return false;
    VaultBodyScale = Scale.X;
    WorldVaultGeometry.Reset();
    if (VaultBodyScale != 1.f)
        WorldVaultGeometry.Emplace(ActionCatalog->ActiveVault().ToWorldScale(VaultBodyScale));
    return true;
}

const FEgoVaultAction& UHumanoidLocomotionComponent::VaultGeometry() const
{
    return WorldVaultGeometry.IsSet() ? WorldVaultGeometry.GetValue() : ActionCatalog->ActiveVault();
}

FVector UHumanoidLocomotionComponent::VaultPoint(FVector P, float T, bool IsTravel) const
{
    const auto& A=VaultGeometry();
    const auto Pose=A.Sample(T);
    const float SupportWeight=FMath::Max(A.Hands[0].Weight(T),A.Hands[1].Weight(T));
    const float Release = FMath::Max(A.Hands[0].Release, A.Hands[1].Release);
    const float AdvanceWeight = T <= Release ? SupportWeight
        : 1.f - FMath::SmoothStep(Release, FMath::Min(Release+.45f,A.Duration), T);
    P.Y+=(VaultAssessment.DistanceScale-1.f)*Pose.Travel.Y + VaultSupportAdvance*AdvanceWeight;
    float Offset=(VaultAssessment.Height-A.ReferenceHeight)*A.HeightWeight(T)
        -VaultSupportLowering*SupportWeight;
    // Lower obstacles must not push a recovering foot below the physical floor.
    // Apply the same bounded body translation in planning and execution; never
    // move the collision samples independently of the rendered animation.
    if (A.Legs.IsEmpty())
    {
        float FootClearance=MAX_flt;
        for(int32 B : A.SoleSamples)
            FootClearance=FMath::Min(FootClearance,float(VaultOrigin.Z+Pose.Body[B].Z-A.BodyRadii[B]-VaultFloorZ));
        Offset=FMath::Max(Offset,-FMath::Max(0.f,FootClearance));
    }
    P.Z+=Offset;
    if(IsTravel)P.Z+=VaultBaseHeight;
    return VaultOrigin+EgoVault::WorldVector(P,VaultDirection);
}

bool UHumanoidLocomotionComponent::GetVaultFootTargets(FEgoVaultFootTarget (&Targets)[2]) const
{
    if (!VaultActive || !VaultStarted || VaultGeometry().Legs.Num() != 2) return false;
    Targets[0] = VaultFeet[0];
    Targets[1] = VaultFeet[1];
    return true;
}

void UHumanoidLocomotionComponent::BindVaultTorso(const USkeletalMeshComponent& Mesh)
{
    VaultTorsoSample = INDEX_NONE;
    VaultUpperSamples.Reset();
    const auto& A = VaultGeometry();
    if (A.Legs.IsEmpty()) return;
    const FReferenceSkeleton& Ref = Mesh.GetSkeletalMeshAsset()->GetRefSkeleton();
    const int32 Left = Ref.FindBoneIndex(A.BodyBones[A.ArmChains[0].X]);
    const int32 Right = Ref.FindBoneIndex(A.BodyBones[A.ArmChains[1].X]);
    if (Left == INDEX_NONE || Right == INDEX_NONE) return;
    int32 Pivot = Ref.GetParentIndex(Left);
    while (Pivot != INDEX_NONE && !Ref.BoneIsChildOf(Right, Pivot)) Pivot = Ref.GetParentIndex(Pivot);
    // Rotate only an upper-body branch. Some hierarchies share the pelvis as
    // the first arm ancestor, in which case the clip has no separate torso.
    const int32 Pelvis = Ref.FindBoneIndex(ActionCatalog->StairSkeleton.Pelvis);
    if (Pivot == INDEX_NONE || !Ref.BoneIsChildOf(Pivot, Pelvis)) return;
    VaultTorsoSample = A.BodyBones.Find(Ref.GetBoneName(Pivot));
    if (VaultTorsoSample == INDEX_NONE) return;
    for (int32 I = 0; I < A.BodyBones.Num(); ++I)
    {
        const int32 Bone = Ref.FindBoneIndex(A.BodyBones[I]);
        if (Bone != INDEX_NONE && Ref.BoneIsChildOf(Bone, Pivot)) VaultUpperSamples.Add(I);
    }
}

FQuat UHumanoidLocomotionComponent::VaultLeanRotation(float T) const
{
    const auto& A = VaultGeometry();
    const float Support = FMath::Max(A.Hands[0].Weight(T), A.Hands[1].Weight(T));
    return FQuat(FVector(-VaultDirection.Y, VaultDirection.X, 0.), FMath::DegreesToRadians(VaultSupportLean * Support));
}

bool UHumanoidLocomotionComponent::GetVaultTorsoLean(FName& Bone, FQuat& Rotation) const
{
    if (!VaultActive || !VaultStarted || VaultTorsoSample == INDEX_NONE || VaultSupportLean <= 0.f) return false;
    Bone = VaultGeometry().BodyBones[VaultTorsoSample];
    Rotation = VaultLeanRotation(VaultClock);
    return !Rotation.IsIdentity();
}

FQuat UHumanoidLocomotionComponent::VaultBodyPose(float T, const FEgoVaultPose& Sample, TArray<FVector>& Body) const
{
    const FVector Offset = VaultPoint(FVector::ZeroVector, T, false);
    Body.Reset();
    for (const FVector& Point : Sample.Body) Body.Add(Offset + EgoVault::WorldVector(Point, VaultDirection));
    const FQuat Lean = VaultLeanRotation(T);
    if (VaultTorsoSample != INDEX_NONE && !Lean.IsIdentity())
    {
        const FVector Pivot = Body[VaultTorsoSample];
        for (int32 I : VaultUpperSamples) Body[I] = Pivot + Lean.RotateVector(Body[I] - Pivot);
    }
    return Lean;
}

bool UHumanoidLocomotionComponent::SolveVaultBody(float T,TArray<FVector>& Body,FString& Error,float ReachReserve,
    FEgoVaultFootTarget* FootTargets) const
{
    const auto& A=VaultGeometry();const auto Sample=A.Sample(T);
    const FQuat Lean = VaultBodyPose(T, Sample, Body);
    const FVector Right(-VaultDirection.Y, VaultDirection.X, 0.);
    const double Top = VaultOrigin.Z + VaultAssessment.Height;
    for (int32 Side = 0; Side < A.Legs.Num(); ++Side)
    {
        const auto& Leg = A.Legs[Side];
        const auto& Chain = Leg.Chain;
        const FVector Hip = Body[Chain.X], Knee = Body[Chain.Y], Ankle = Body[Chain.Z];
        const double Thigh = FVector::Distance(Hip, Knee), Shin = FVector::Distance(Knee, Ankle);
        const double Length = Thigh + Shin;
        const double AnkleAlong = FVector::DotProduct(Ankle - VaultOrigin, VaultDirection);
        const double AnkleRadius = A.BodyRadii[Chain.Z];
        double Near = AnkleAlong - AnkleRadius, Far = AnkleAlong + AnkleRadius, Bottom = Ankle.Z - AnkleRadius;
        for (int32 Foot : Leg.FootSamples)
        {
            const double Along = FVector::DotProduct(Body[Foot] - VaultOrigin, VaultDirection);
            const double Radius = A.BodyRadii[Foot];
            Near = FMath::Min(Near, Along - Radius);
            Far = FMath::Max(Far, Along + Radius);
            Bottom = FMath::Min(Bottom, Body[Foot].Z - Radius);
        }
        // Raise the whole shoe around the measured front and back edges. The
        // approach ramp leaves the takeoff and landing poses unmodified.
        const double HipAlong = FVector::DotProduct(Hip - VaultOrigin, VaultDirection);
        const double HipClear = FMath::SmoothStep(Top, Top + .28 * Length, Hip.Z);
        const double Approaching = 1.0 - FMath::SmoothStep(double(VaultNear), double(VaultFar), HipAlong);
        // A high toe alone can still put the shin through the leading edge.
        // Keep the foot behind it until the hip has risen enough to tuck the
        // whole leg. Fade this correction once the hip passes the obstacle.
        const double Hold = Approaching * (1.0 - HipClear);
        const double Retreat = Hold * FMath::Max(0.0, Far - (VaultNear - .28 * Length));
        Near -= Retreat;
        Far -= Retreat;
        const double Gap = FMath::Max3(VaultNear - Far, Near - VaultFar, 0.0);
        const double Blend = (1.0 - FMath::SmoothStep(0.0, .75 * Length, Gap))
            * (1.0 - .65 * Hold * FMath::SmoothStep(0.0, .28 * Length, Gap));
        const double Lift = FMath::Max(VaultFloorZ - Bottom, Blend * FMath::Max(0.0, Top + 2.0 - Bottom));
        const FVector Goal = Ankle - VaultDirection * Retreat + FVector(0., 0., Lift);
        const FVector Displacement = Goal - Hip;
        // Preserve the required elevation when the requested point is too
        // close or too far. Radial clamping can send the shoe back into the box.
        const double Z = FMath::Clamp(Displacement.Z, -Length, Length);
        const double MinPlanar = FMath::Sqrt(FMath::Max(0., FMath::Square(EgoLegIK::MinReach(Thigh, Shin)) - Z*Z));
        const double MaxPlanar = FMath::Sqrt(FMath::Max(0., Length*Length - Z*Z));
        const FVector Flat(Displacement.X, Displacement.Y, 0.);
        const double Planar = FMath::Clamp(Flat.Size(), MinPlanar, MaxPlanar);
        const FVector End = Hip + (Flat.IsNearlyZero() ? -VaultDirection : Flat.GetSafeNormal()) * Planar
            + FVector(0., 0., Z);
        const FVector Aim = (End - Hip).GetSafeNormal();
        const FVector Bend = EgoLegIK::BendDirection(Hip, Knee, Ankle, Aim, Right, Length);
        if (Aim.IsNearlyZero() || Bend.IsNearlyZero()) continue;
        const bool bMovesShoe = Lift > UE_KINDA_SMALL_NUMBER || Retreat > UE_KINDA_SMALL_NUMBER;
        const double KneeRadius = A.BodyRadii[Chain.Y];
        const double KneeMargin = KneeRadius + 1.0;
        const double KneeLimit = VaultNear - KneeMargin;
        const auto ReachesWall = [&](const FVector& Point)
        {
            return HipAlong < VaultNear && Point.Z < Top + KneeMargin &&
                FVector::DotProduct(Point - VaultOrigin, VaultDirection) > KneeLimit;
        };
        if (!bMovesShoe && !ReachesWall(Knee)) continue;
        const auto SolveLeg = [&](FVector Pole)
        {
            AnimationCore::SolveTwoBoneIK(Hip, Knee, Ankle, Hip + Pole * Length, End,
                Body[Chain.Y], Body[Chain.Z], false, 1., 1.);
        };
        SolveLeg(Bend);
        if (ReachesWall(Body[Chain.Y]))
        {
            // Move the knee around its fixed-length IK circle toward the
            // outside, with a forward component to keep its flexion sign.
            const FVector Forward = (Aim ^ Right).GetSafeNormal();
            const FVector Outward = FVector::VectorPlaneProject(Side == 0 ? -Right : Right, Aim).GetSafeNormal();
            const FVector Tuck = (Outward + .1 * Forward).GetSafeNormal();
            double Low = 0., High = 1.;
            for (int32 Step = 0; Step < 8; ++Step)
            {
                const double BlendToTuck = (Low + High) * .5;
                SolveLeg(FMath::Lerp(Bend, Tuck, BlendToTuck).GetSafeNormal());
                if (ReachesWall(Body[Chain.Y])) Low = BlendToTuck;
                else High = BlendToTuck;
            }
            SolveLeg(FMath::Lerp(Bend, Tuck, High).GetSafeNormal());
        }
        const FVector Delta = Body[Chain.Z] - Ankle;
        for (int32 Foot : Leg.FootSamples) Body[Foot] += Delta;
        if (FootTargets) FootTargets[Side] = {Body[Chain.Y], Body[Chain.Z], true};
    }
    if(Sample.HandRotations.Num()!=2)return true;
    const FQuat Basis = EgoVault::WorldRotation(VaultDirection);
    for(int32 H=0;H<2;++H)
    {
        const float Weight=A.Hands[H].Weight(T);if(Weight<=0)continue;
        const auto& Arm = A.ArmChains[H];
        const int32 Shoulder=Arm.X,Elbow=Arm.Y,Wrist=Arm.Z;
        const FVector S=Body[Shoulder],E=Body[Elbow],W=Body[Wrist];
        FEgoHandIKTarget Target;Target.Wrist=VaultHandGoals[H];Target.Weight=Weight;Target.ConstrainSupportPlane=true;Target.UnplantedClearance=A.UnplantedHandClearance;
        const FVector Goal=Target.ResolvePosition(W);
        const float Length=FVector::Dist(S,E)+FVector::Dist(E,W);
        const double Correction = FVector::Dist(W, Goal);
        const double Reach = FVector::Dist(S, Goal);
        if (Weight>=.99f && Reach>Length-ReachReserve)
        {Error=FString::Printf(TEXT("Vault hand %d unreachable at %.3f (reach %.2f, arm length %.2f)"),H,T,Reach,Length);return false;}
        if (Correction>EgoVault::HandCorrectionLimit(A, Length))
        {Error=FString::Printf(TEXT("Vault hand %d exceeds wrist adaptation at %.3f (correction %.2f, limit %.2f)"),
            H,T,Correction,EgoVault::HandCorrectionLimit(A, Length));return false;}
        const FVector Pole=E+(E-(S+W)*.5f).GetSafeNormal()*30;
        AnimationCore::SolveTwoBoneIK(S,E,W,Pole,Goal,Body[Elbow],Body[Wrist],false,1.,1.);
        const FQuat Before=Lean*Basis*Sample.HandRotations[H],After=FQuat::Slerp(Before,VaultHandGoals[H].GetRotation(),Weight);
        for(int32 B=0;B<Body.Num();++B)if(B!=Wrist && A.HandForSample(B)==H)
            Body[B]=Body[Wrist]+After.RotateVector(Before.UnrotateVector(Body[B]-W));
    }
    return true;
}

bool UHumanoidLocomotionComponent::CheckVaultSegment(float From, float To, FString& Error, float ReachReserve,
    FEgoVaultFootTarget* FootTargets) const
{
    auto* C=CastChecked<ACharacter>(GetOwner()); auto* Capsule=C->GetCapsuleComponent();
    const auto& A=VaultGeometry();
    FCollisionQueryParams Q(SCENE_QUERY_STAT(EgoVault),false,C);
    FCollisionResponseParams Response(Capsule->GetCollisionResponseToChannels());
    const auto P=A.Sample(From), N=A.Sample(To);
    FHitResult Hit;
    if(GetWorld()->SweepSingleByChannel(Hit,VaultPoint(P.Travel,From,true),VaultPoint(N.Travel,To,true),
        FQuat::Identity,Capsule->GetCollisionObjectType(),FCollisionShape::MakeCapsule(EgoVault::Radius*VaultBodyScale,EgoVault::Half*VaultBodyScale),Q,Response))
    {Error=FString::Printf(TEXT("Vault torso clearance blocked at %.3f by %s"),To,*GetNameSafe(Hit.GetActor()));return false;}
    TArray<FVector> Before,After;
    if(!SolveVaultBody(From,Before,Error,ReachReserve) || !SolveVaultBody(To,After,Error,ReachReserve,FootTargets))return false;
    for(int32 H=0;H<2;++H)if(A.Hands[H].Weight(To)>.01f)
    {
        const FVector Palm=VaultHandGoals[H].TransformPosition(A.Hands[H].PalmOffset);
        if(!VaultSurface.IsValid() || VaultSurface->GetCollisionEnabled()==ECollisionEnabled::NoCollision ||
            !GetWorld()->LineTraceSingleByChannel(Hit,Palm+FVector(0,0,5),Palm-FVector(0,0,5),ECC_Visibility,Q) || Hit.GetComponent()!=VaultSurface.Get() ||
            Hit.ImpactNormal.Z<.98f || FMath::Abs(Palm.Z-Hit.ImpactPoint.Z-A.PalmClearance)>.2f)
        {Error=TEXT("Vault palm support is no longer solid");return false;}
    }
    for(int32 B=0;B<N.Body.Num();++B)
    {
        const FVector Start=Before[B], End=After[B];
        if(GetWorld()->SweepSingleByChannel(Hit,Start,End,FQuat::Identity,Capsule->GetCollisionObjectType(),FCollisionShape::MakeSphere(A.BodyRadii[B]),Q,Response))
        {
            // Ground contacts of a source foot are permitted, obstacle contacts
            // are not. Wrists are corrected separately onto the support plane.
            const bool GroundContact=A.SoleSamples.Contains(B) && Hit.ImpactNormal.Z>.9f &&
                FMath::Abs(Hit.ImpactPoint.Z-VaultFloorZ)<3.f;
            const int32 HandIndex=A.HandForSample(B);
            const bool HandContact=HandIndex!=INDEX_NONE && Hit.GetComponent()==VaultSurface.Get() &&
                A.Hands[HandIndex].Weight(To)>0.f && Hit.ImpactNormal.Z>.9f &&
                FMath::Abs(Hit.ImpactPoint.Z-(VaultOrigin.Z+VaultAssessment.Height))<2.f &&
                (N.HandRotations.Num()!=2 || End.Z-A.BodyRadii[B]>=Hit.ImpactPoint.Z-.3f);
            if(!GroundContact && !HandContact)
            {Error=FString::Printf(TEXT("Vault %s clearance blocked at %.3f by %s (sample %d, z %.1f, hit %.1f)"),*A.BodyBones[B].ToString(),To,*GetNameSafe(Hit.GetActor()),B,End.Z,Hit.ImpactPoint.Z);return false;}
        }
    }
    // A distal finger joint is not the end of the visible finger. Cover its
    // terminal pad as well, especially while withdrawing past a diagonal edge.
    // Joint spheres alone can miss this skin even when support IK is correct.
    for (int32 Hand = 0; Hand < A.Hands.Num(); ++Hand)
    for (const FIntPoint& Digit : A.HandTipSweeps(Hand))
    {
        const int32 B = Digit.Y;
        const FVector Tip=After[B]+(After[B]-After[Digit.X]).GetSafeNormal()*(2.f*VaultBodyScale);
        if(GetWorld()->SweepSingleByChannel(Hit,After[B],Tip,FQuat::Identity,Capsule->GetCollisionObjectType(),FCollisionShape::MakeSphere(.8f*VaultBodyScale),Q,Response))
        {
            const bool Contact=Hit.GetComponent()==VaultSurface.Get() && Hit.ImpactNormal.Z>.9f &&
                A.Hands[Hand].Weight(To)>0 && FMath::Min(After[B].Z,Tip.Z)-.8f*VaultBodyScale>=Hit.ImpactPoint.Z-.3f;
            if(!Contact){Error=FString::Printf(TEXT("Vault %s fingertip clearance blocked at %.3f"),*A.BodyBones[B].ToString(),To);return false;}
        }
    }
    // Check the shafts as well as their joints (thin rails between joints).
    for(const FIntPoint Pair : A.BodySweeps)
    {
        const FVector B=After[Pair.X], E=After[Pair.Y];
        if(GetWorld()->SweepSingleByChannel(Hit,B,E,FQuat::Identity,Capsule->GetCollisionObjectType(),FCollisionShape::MakeSphere(4.f*VaultBodyScale),Q,Response))
        {Error=FString::Printf(TEXT("Vault body segment %d-%d blocked at %.3f by %s (z %.2f..%.2f, hit %.2f)"),Pair.X,Pair.Y,To,*GetNameSafe(Hit.GetActor()),B.Z,E.Z,Hit.ImpactPoint.Z);return false;}
    }
    if(N.HandRotations.Num()==2)
    {
        for (const FIntVector& Arm : A.ArmChains)
        for (const FIntPoint Pair : {FIntPoint(Arm.X, Arm.Y), FIntPoint(Arm.Y, Arm.Z)})
            if(GetWorld()->SweepSingleByChannel(Hit,After[Pair.X],After[Pair.Y],FQuat::Identity,Capsule->GetCollisionObjectType(),FCollisionShape::MakeSphere(2.f*VaultBodyScale),Q,Response))
                        {
                // A forearm's rounded wrist end may touch its support plane;
                // retain a 3 mm tolerance for sampled skin/IK poses.
                const float Top=VaultOrigin.Z+VaultAssessment.Height;
                const bool Contact=Hit.GetComponent()==VaultSurface.Get() && Hit.ImpactNormal.Z>.9f &&
                    FMath::Abs(Hit.ImpactPoint.Z-Top)<.3f && FMath::Min(After[Pair.X].Z,After[Pair.Y].Z)-2.f*VaultBodyScale>=Top-.3f;
                if(!Contact){Error=FString::Printf(TEXT("Vault corrected arm %d-%d blocked at %.3f z %.2f..%.2f top %.2f"),Pair.X,Pair.Y,To,After[Pair.X].Z,After[Pair.Y].Z,Top);return false;}
            }
        return true;
    }
    for(int32 H=0;H<2;++H)
    {
        const float Weight=A.Hands[H].Weight(To); if(Weight<.001f)continue;
        const auto& Arm = A.ArmChains[H];
        const int32 Shoulder=Arm.X, Elbow=Arm.Y, Wrist=Arm.Z;
        const FVector W=VaultPoint(N.Body[Wrist],To,false), S=VaultPoint(N.Body[Shoulder],To,false);
        const FVector E=VaultPoint(N.Body[Elbow],To,false);
        const FVector Target=VaultHandGoals[H].GetLocation();
        const float Length=FVector::Dist(S,E)+FVector::Dist(E,W);
        if(FVector::Dist(W,Target)*Weight>A.MaxHandCorrection || (Weight>=.99f && FVector::Dist(S,Target)>Length-ReachReserve))
        {Error=FString::Printf(TEXT("Vault hand %d would overreach at %.3f (weight %.2f, reach %.2f, length %.2f, correction %.2f)"),
            H,To,Weight,FVector::Dist(S,Target),Length,FVector::Dist(W,Target)*Weight);return false;}
    }
    return true;
}

bool UHumanoidLocomotionComponent::FitVaultContacts(FString& Error)
{
    const auto& A=VaultGeometry();
    // Fixed clip subdivisions skipped short planted-contact extrema (e.g. the
    // box right-hand release). Include authored boundaries and pose keys, plus
    // a grid finer than execution's 120 Hz collision substeps. Planning keeps
    // extra reach reserve for frame times between these samples; runtime retains
    // its original no-stretch limit. The same body offset drives mesh and sweeps.
    TArray<float> Times;
    const int32 Steps=FMath::Max(1,FMath::CeilToInt(A.Duration*240.f));
    for(int32 I=0;I<=Steps;++I)Times.Add(A.Duration*I/Steps);
    for(int32 I=0;I<A.Poses.Num();++I)Times.Add(A.Duration*I/FMath::Max(1,A.Poses.Num()-1));
    for(const auto& H:A.Hands)
        for(float T:{H.Enter,H.Plant,H.Release,H.Exit})Times.Add(FMath::Clamp(T,0.f,A.Duration));
    Times.Sort();
    // Lower only during hand support, retaining takeoff and landing. Select the
    // least compensation that satisfies both hands and whole-body clearance.
    const FTransform Seeds[2]={VaultHandGoals[0],VaultHandGoals[1]};
    const FVector Side(VaultDirection.Y,-VaultDirection.X,0);
    const float Top=VaultOrigin.Z+VaultAssessment.Height;
    auto* Character=CastChecked<ACharacter>(GetOwner());
    FCollisionQueryParams Query(SCENE_QUERY_STAT(EgoVaultContactSearch),false,Character);
    auto PatchFits=[&](FVector Palm)
    {
        for(float X:{-6.f,0.f,6.f})for(float Y:{-6.f,0.f,6.f})
        {
            const FVector P=Palm+(VaultDirection*X+Side*Y)*VaultBodyScale;
            FHitResult Hit;
            if(!GetWorld()->LineTraceSingleByChannel(Hit,P+FVector(0,0,3*VaultBodyScale),P-FVector(0,0,3*VaultBodyScale),ECC_Visibility,Query)
                || Hit.GetComponent()!=VaultSurface.Get() || Hit.ImpactNormal.Z<.98f || FMath::Abs(Hit.ImpactPoint.Z-Top)>.2f)return false;
        }
        return true;
    };
    const bool SeedSupported=PatchFits(Seeds[0].TransformPosition(A.Hands[0].PalmOffset)) && PatchFits(Seeds[1].TransformPosition(A.Hands[1].PalmOffset));
    TArray<FVector> Offsets;
    for (float Lower=0.f; Lower<=A.MaxSupportLowering; Lower+=VaultBodyScale)
        Offsets.Emplace(0., Lower, 0.);
    if (!A.Legs.IsEmpty())
    {
        const FEgoVaultPose Mid = A.Sample((A.Hands[0].Plant+A.Hands[0].Release)*.5f);
        double ArmLength = TNumericLimits<double>::Max();
        for (const FIntVector& Arm : A.ArmChains)
            ArmLength = FMath::Min(ArmLength, FVector::Distance(Mid.Body[Arm.X], Mid.Body[Arm.Y])
                + FVector::Distance(Mid.Body[Arm.Y], Mid.Body[Arm.Z]));
        for (double Forward : {0., .2, .4, .6, .8})
            for (double Lower : {0., .15, .3, .45, .6})
            {
                const FVector Candidate(Forward*ArmLength, Lower*ArmLength, 0.);
                if (Candidate.X > 0. || Candidate.Y > A.MaxSupportLowering) Offsets.Add(Candidate);
            }
        if (VaultTorsoSample != INDEX_NONE)
            for (double Pitch : {15., 30.})
                for (double Forward : {0., .2, .4, .5, .6, .7, .8})
                    for (double Lower : {-.2, -.1, 0., .1, .2, .3, .45})
                        Offsets.Emplace(Forward*ArmLength, Lower*ArmLength, Pitch);
        const auto Cost = [](const FVector& V) { return FMath::Square(V.X) + FMath::Square(V.Y) + FMath::Square(.4*V.Z); };
        Offsets.StableSort([&](const FVector& X, const FVector& Y) { return Cost(X) < Cost(Y); });
    }
    auto Validate=[&]()
    {
        Error.Reset();
        // Reject impossible poses cheaply before the dense continuous sweep.
        // These are stationary pose checks, not coarse chords across an arc.
        const int32 Coarse=FMath::CeilToInt(A.Duration*30.f);
        for(int32 I=0;I<=Coarse && Error.IsEmpty();++I)
            CheckVaultSegment(A.Duration*I/Coarse,A.Duration*I/Coarse,Error,.5f);
        for(int32 I=1;I<Times.Num() && Error.IsEmpty();++I)
            if(Times[I]>Times[I-1])CheckVaultSegment(Times[I-1],Times[I],Error,.5f);
        return Error.IsEmpty();
    };
    FString FirstFailure;
    bool ContactFailure=!SeedSupported;
    for(const FVector& Offset : Offsets)
    {
        if(!SeedSupported)break;
        VaultSupportAdvance=Offset.X;
        VaultSupportLowering=Offset.Y;
        VaultSupportLean=Offset.Z;
        if(Validate())return true;
        ContactFailure |= Error.Contains(TEXT("hand")) || Error.Contains(TEXT("arm")) || Error.Contains(TEXT("wrist"))
            || Error.Contains(TEXT("thumb")) || Error.Contains(TEXT("index")) || Error.Contains(TEXT("middle")) || Error.Contains(TEXT("pinky"));
        if(FirstFailure.IsEmpty())FirstFailure=Error;
    }
    // Preserve already valid contacts. If a hand fails, search both palms on
    // actual support patches and rank them over the entire contact phase,
    // rather than independently clamping two midpoint poses to an edge.
    if(ContactFailure && A.Poses[0].HandRotations.Num()==2)
    {
        TArray<FTransform> Candidates[2];
        for(int32 H=0;H<2;++H)
        {
            const FVector Palm=Seeds[H].TransformPosition(A.Hands[H].PalmOffset);
            const float Spacing = (A.Legs.IsEmpty() ? 3.f : 2.f)*VaultBodyScale;
            const int32 PatchSteps = FMath::CeilToInt(A.MaxHandCorrection / Spacing);
            for(int32 X=-PatchSteps;X<=PatchSteps;++X)for(int32 Y=-PatchSteps;Y<=PatchSteps;++Y)
            {
                const FVector Delta=VaultDirection*(X*Spacing)+Side*(Y*Spacing);
                if(Delta.SizeSquared()>FMath::Square(A.MaxHandCorrection) || !PatchFits(Palm+Delta))continue;
                FTransform Goal=Seeds[H];Goal.AddToTranslation(Delta);Candidates[H].Add(Goal);
            }
        }
        struct FCandidate { FTransform Goal; float Cost; };
        int32 FullChecks=0;
        for(const FVector& Offset : Offsets)
        {
            if (FullChecks>=24) break;
            VaultSupportAdvance=Offset.X;
            VaultSupportLowering=Offset.Y;
            VaultSupportLean=Offset.Z;
            TArray<FCandidate> Ranked[2];
            struct FContactFrame { FVector Shoulder,Wrist; float Length,Weight; };
            TArray<FContactFrame> Frames[2];
            for(int32 H=0;H<2;++H)for(int32 I=0;I<=32;++I)
            {
                const float T=FMath::Lerp(A.Hands[H].Enter,A.Hands[H].Exit,float(I)/32);
                const float Weight=A.Hands[H].Weight(T);if(Weight<=0)continue;
                const auto Pose=A.Sample(T);
                const auto& Arm = A.ArmChains[H];
                const int32 S=Arm.X,E=Arm.Y,W=Arm.Z;
                TArray<FVector> Body;
                VaultBodyPose(T, Pose, Body);
                const FVector Shoulder=Body[S],Elbow=Body[E],Wrist=Body[W];
                Frames[H].Add({Shoulder,Wrist,float(FVector::Dist(Shoulder,Elbow)+FVector::Dist(Elbow,Wrist)),Weight});
            }
            for(int32 H=0;H<2;++H)for(const FTransform& Goal:Candidates[H])
            {
                float Cost=0;bool Reachable=true;
                for(const auto& Frame:Frames[H])
                {
                    const float Weight=Frame.Weight,Length=Frame.Length;
                    const FVector Wrist=Frame.Wrist,Shoulder=Frame.Shoulder;
                    FEgoHandIKTarget Target;Target.Wrist=Goal;Target.Weight=Weight;Target.ConstrainSupportPlane=true;Target.UnplantedClearance=A.UnplantedHandClearance;
                    const FVector Resolved=Target.ResolvePosition(Wrist);
                    const float Correction=FVector::Dist(Wrist,Resolved),Reach=FVector::Dist(Shoulder,Resolved);
                    if(Correction>EgoVault::HandCorrectionLimit(A,Length) || (Weight>=.99f && Reach>Length-.5f)){Reachable=false;break;}
                    Cost=FMath::Max(Cost,Correction*Correction+4.f*FMath::Square(FMath::Max(0.f,Reach-(Length-4.f))));
                }
                if(Reachable)Ranked[H].Add({Goal,Cost+.01f*float(FVector::DistSquared(Goal.GetLocation(),Seeds[H].GetLocation()))});
            }
            for(auto& List:Ranked)List.Sort([](const FCandidate& X,const FCandidate& Y){return X.Cost<Y.Cost;});
            for(int32 L=0;L<FMath::Min(2,Ranked[0].Num()) && FullChecks<24;++L)
                for(int32 R=0;R<FMath::Min(2,Ranked[1].Num()) && FullChecks<24;++R)
                {
                    VaultHandGoals[0]=Ranked[0][L].Goal;VaultHandGoals[1]=Ranked[1][R].Goal;++FullChecks;
                    if(Validate())return true;
                }
        }
    }
    VaultHandGoals[0]=Seeds[0];VaultHandGoals[1]=Seeds[1];
    if(FirstFailure.IsEmpty())FirstFailure=TEXT("No reachable paired palm patches on the support surface");
    Error=FirstFailure+TEXT("; lowered: ")+Error;
    return false;
}

FObstacleVaultAssessment UHumanoidLocomotionComponent::InspectObstacleVault(FVector Direction,const FVector* PreviewFoot)
{
    if(VaultActive){FObstacleVaultAssessment Busy;Busy.Reason=TEXT("A vault is already active");return Busy;}
    VaultAssessment=FObstacleVaultAssessment();
    VaultSupportLowering=0.f;
    VaultSupportAdvance=0.f;
    VaultSupportLean=0.f;
    auto Fail=[&](const FString& E){VaultAssessment.Reason=E;return VaultAssessment;};
    auto* C=CastChecked<ACharacter>(GetOwner()); auto* M=C->GetCharacterMovement();auto* Capsule=C->GetCapsuleComponent();
    if(!Status.Enabled || !ActionCatalog || !ActionCatalog->ActiveVault().IsValid())return Fail(TEXT("Install vault assets first"));
    if(DropActive || VaultActive || ObstacleJumpActive || RequestedAction!=INDEX_NONE || TurnAction!=INDEX_NONE || Status.Mode!=0 || ExitingStairs || !M->IsMovingOnGround())
        return Fail(TEXT("Vault requires supported mode-0 ground and no other active action"));
    if(Direction.ContainsNaN() || FMath::Abs(Direction.Z)>.01f || !Direction.Normalize())return Fail(TEXT("Invalid horizontal vault direction"));
    if(!PreviewFoot && FVector::DotProduct(Direction,C->GetActorForwardVector())<.98f)return Fail(TEXT("Face the obstacle before vaulting"));
    // The capsule path may bend slightly ahead of the actor. Evaluate the
    // frozen body's actual heading, matching the mesh throughout execution;
    // a path tangent must not rotate collision samples away from visible skin.
    if(!PreviewFoot)Direction=C->GetActorForwardVector().GetSafeNormal2D();
    if (!PrepareVaultGeometry(*C->GetMesh()))
        return Fail(TEXT("Vault contact geometry requires a finite positive uniform skeletal mesh scale"));
    if(!AnimNode<FAnimNode_EgoHandContact>(C->GetMesh()->GetAnimInstance()))return Fail(TEXT("Automatic AnimBP has no hand-contact solver"));
    const auto& A=VaultGeometry();
    BindVaultTorso(*C->GetMesh());
    VaultDirection=Direction; VaultOrigin=C->GetActorLocation(); VaultOrigin.Z=M->CurrentFloor.HitResult.ImpactPoint.Z;
    // Preserve the mesh's actual standing floor offset in the sampled geometry.
    const float MeshFloor=C->GetMesh()->GetComponentLocation().Z-VaultOrigin.Z;
    float Floor=M->CurrentFloor.HitResult.ImpactPoint.Z;
    if(PreviewFoot)
    {
        FHitResult Ground;FCollisionQueryParams Query(SCENE_QUERY_STAT(VaultEntryPreview),false,C);
        if(!GetWorld()->LineTraceSingleByChannel(Ground,*PreviewFoot+FVector(0,0,30),*PreviewFoot-FVector(0,0,45),ECC_Visibility,Query)
            || !M->IsWalkable(Ground))return Fail(TEXT("Prospective vault entry has no walkable floor"));
        Floor=Ground.ImpactPoint.Z;VaultOrigin=FVector(PreviewFoot->X,PreviewFoot->Y,Floor);
    }
    if (!A.bGroundReferencedSamples) VaultOrigin.Z += MeshFloor;
    VaultBaseHeight=A.PelvisHeight+EgoVault::TorsoOffset*VaultBodyScale;
    VaultFloorZ=Floor;
    FCollisionQueryParams Q(SCENE_QUERY_STAT(EgoVaultProbe),false,C);
    FCollisionResponseParams Response(Capsule->GetCollisionResponseToChannels());
    auto Ground=[&](FVector P,FHitResult& Hit)
    {P.Z=Floor;return GetWorld()->LineTraceSingleByChannel(Hit,P+FVector(0,0,180*VaultBodyScale),P-FVector(0,0,35*VaultBodyScale),ECC_Visibility,Q) && Hit.ImpactNormal.Z>.98f;};
    float Near=-1,Far=-1,Top=Floor; FHitResult Support;
    for(float D=Capsule->GetScaledCapsuleRadius()+5.f*VaultBodyScale;D<430.f*VaultBodyScale;D+=2.f*VaultBodyScale)
    {
        FHitResult H;if(!Ground(VaultOrigin+Direction*D,H))return Fail(TEXT("Unsupported vault approach or landing"));
        const float Height=H.ImpactPoint.Z-Floor;
        if(Height>8.f*VaultBodyScale)
        {
            if(Near<0){Near=D-2.f*VaultBodyScale;Top=H.ImpactPoint.Z;Support=H;}
            if(H.GetComponent()!=Support.GetComponent() || FMath::Abs(H.ImpactPoint.Z-Top)>1.f)return Fail(TEXT("Vault requires a single level support top"));
        }
        else if(Near>=0){Far=D;break;}
    }
    if(Near<0 || Far<0)return Fail(TEXT("No bounded obstacle in the vault search corridor"));
    VaultNear = Near;
    VaultFar = Far;
    VaultAssessment.Height=Top-VaultOrigin.Z;VaultAssessment.Depth=Far-Near;
    if(VaultAssessment.Height<A.ReferenceHeight-A.MaxLowerHeightAdjustment || VaultAssessment.Height>A.ReferenceHeight+A.MaxHeightAdjustment)
        return Fail(FString::Printf(TEXT("Vault height %.1f is outside clip contact range %.1f..%.1f"),VaultAssessment.Height,A.ReferenceHeight-A.MaxLowerHeightAdjustment,A.ReferenceHeight+A.MaxHeightAdjustment));
    if(!Support.GetComponent() || Support.GetComponent()->Mobility!=EComponentMobility::Static)
        return Fail(TEXT("First vault capability requires a static obstacle"));
    VaultSurface=Support.GetComponent(); VaultSurfaceTransform=VaultSurface->GetComponentTransform();
    const FVector Side(Direction.Y,-Direction.X,0);
    float Nominal=0;
    for(const auto& H:A.Hands)Nominal+=(H.Wrist+H.Rotation.RotateVector(H.PalmOffset)).Y*.5f;
    const float DesiredScale=(Near+Far)*.5f/Nominal;
    VaultAssessment.DistanceScale=FMath::Clamp(DesiredScale,A.MinDistanceScale,A.MaxDistanceScale);
    // Keep the authored approach range: reaching the support early can leave
    // the recovering fingertips over its far edge after their IK has released.
    // Navigation can instead move to a validated entry inside this range.
    if(DesiredScale<A.MinDistanceScale || DesiredScale>A.MaxDistanceScale)
        return Fail(TEXT("Obstacle is outside the bounded vault entry distance"));
    if(Far-Near<24.f*VaultBodyScale)return Fail(TEXT("Obstacle top is too narrow for two hand contacts"));
    auto TryScale=[&](float Scale)
    {
        VaultAssessment.DistanceScale=Scale;VaultSupportLowering=0.f;VaultSupportAdvance=0.f;VaultSupportLean=0.f;VaultAssessment.Reason.Reset();
        const FQuat Basis = PreviewFoot || A.bGroundReferencedSamples
            ? EgoVault::WorldRotation(Direction) : C->GetMesh()->GetComponentQuat();
        for(int32 I=0;I<2;++I)
        {
            const auto& H=A.Hands[I];const float T=(H.Plant+H.Release)*.5f;
            const FVector Palm=H.Wrist+H.Rotation.RotateVector(H.PalmOffset);
            FVector Target=VaultPoint(Palm,T,false);
            const float Along=FMath::Clamp(float(FVector::DotProduct(Target-VaultOrigin,Direction)),Near+8.f*VaultBodyScale,Far-8.f*VaultBodyScale);
            Target=VaultOrigin+Direction*Along+Side*Palm.X; Target.Z=Top+A.PalmClearance;
            auto PatchFits=[&](const FVector& PalmCenter)
            {
                for(FVector Offset:{FVector::ZeroVector,Direction*6.f,-Direction*6.f,Side*6.f,-Side*6.f})
                {
                    FHitResult Ht;
                    if(!Ground(PalmCenter+Offset*VaultBodyScale,Ht) || Ht.GetComponent()!=VaultSurface.Get() || FMath::Abs(Ht.ImpactPoint.Z-Top)>1.f)
                        return false;
                }
                return true;
            };
            if(!PatchFits(Target))
            {
                // A diagonal approach displaces the left/right palm toward opposite
                // edges. Find the nearest real support patch, bounded to 12 cm;
                // the subsequent whole-body solve still checks reach and collisions.
                FVector Best=Target;float Cost=MAX_flt;
                if(A.Poses[0].HandRotations.Num()==2)
                    for(int32 X=-6;X<=6;++X)for(int32 Y=-6;Y<=6;++Y)
                    {
                        const float D=4.f*(X*X+Y*Y);if(D>144.f || D>=Cost)continue;
                        const FVector Candidate=Target+(Direction*X+Side*Y)*(2.f*VaultBodyScale);
                        if(PatchFits(Candidate)){Best=Candidate;Cost=D;}
                    }
                if(Cost!=MAX_flt)Target=Best;
            }
            const FQuat Rotation=Basis*H.Rotation;
            VaultHandGoals[I]=FTransform(Rotation,Target-Rotation.RotateVector(H.PalmOffset));
            if(I==0)VaultAssessment.LeftPalm=Target;else VaultAssessment.RightPalm=Target;
        }
        const FVector End=VaultPoint(A.Sample(A.Duration).Travel,A.Duration,true);
        FVector Standing=End;Standing.Z=Floor+Capsule->GetScaledCapsuleHalfHeight()+2.f;
        for(int32 I=0;I<8;++I)
        {
            const float Angle=I*PI/4;FHitResult H;
            if(!Ground(Standing+(Direction*FMath::Cos(Angle)+Side*FMath::Sin(Angle))*(Capsule->GetScaledCapsuleRadius()+6.f),H) || FMath::Abs(H.ImpactPoint.Z-Floor)>2.f)
                return Fail(TEXT("Vault has no fully supported standing landing"));
        }
        if(GetWorld()->OverlapBlockingTestByChannel(Standing,FQuat::Identity,Capsule->GetCollisionObjectType(),
            FCollisionShape::MakeCapsule(Capsule->GetScaledCapsuleRadius(),Capsule->GetScaledCapsuleHalfHeight()),Q,Response))
            return Fail(TEXT("Standing capsule is blocked at the vault landing"));
        auto* Nav=FNavigationSystem::GetCurrent<UNavigationSystemV1>(GetWorld());FNavLocation NavPoint;
        if(!Nav || !Nav->ProjectPointToNavigation(Standing-FVector(0,0,Capsule->GetScaledCapsuleHalfHeight()),NavPoint,FVector(20,20,40)) ||
            FVector::Dist2D(NavPoint.Location,Standing)>12.f || FMath::Abs(NavPoint.Location.Z-Floor)>20.f)return Fail(TEXT("Vault landing is not on the nearby NavMesh"));
        FString Error;
        if(!FitVaultContacts(Error))return Fail(Error);
        if (DebugDraw)
            UE_LOG(LogTemp, Display, TEXT("Vault fit: forward=%.1f height=%.1f lean=%.1f"),
                VaultSupportAdvance, -VaultSupportLowering, VaultSupportLean);
        VaultAssessment.LeftPalm=VaultHandGoals[0].TransformPosition(A.Hands[0].PalmOffset);
        VaultAssessment.RightPalm=VaultHandGoals[1].TransformPosition(A.Hands[1].PalmOffset);
        VaultAssessment.Landing=Standing;VaultAssessment.CanVault=true;return VaultAssessment;
    };
    // The nearest midpoint fit is not necessarily the safest landing, notably
    // when the clip exits sideways during its turn. Search only the clip's
    // existing distance interval and revalidate contacts AND landing together.
    TArray<float> Scales;
    for(float Scale:{VaultAssessment.DistanceScale,A.MinDistanceScale,A.MaxDistanceScale,
        FMath::Clamp(DesiredScale-.06f,A.MinDistanceScale,A.MaxDistanceScale),
        FMath::Clamp(DesiredScale+.06f,A.MinDistanceScale,A.MaxDistanceScale)})
        if(FMath::Abs(Scale-DesiredScale)*Nominal<=A.MaxHandCorrection)Scales.AddUnique(Scale);
    Scales.Sort([&](float X,float Y){return FMath::Abs(X-DesiredScale)<FMath::Abs(Y-DesiredScale);});
    FString FirstFailure;
    for(float Scale:Scales)
    {
        const auto Result=TryScale(Scale);if(Result.CanVault)return Result;
        if(FirstFailure.IsEmpty())FirstFailure=Result.Reason;
    }
    return Fail(FirstFailure);
}

void UHumanoidLocomotionComponent::HoldVaultMovement()
{
    auto* C=CastChecked<ACharacter>(GetOwner());
    // StopMovementImmediately also aborts paused AI requests. The vault owns
    // displacement temporarily, while the navigation request must remain alive.
    C->GetCharacterMovement()->StopMovementKeepPathing();
    C->ConsumeMovementInputVector();
}

bool UHumanoidLocomotionComponent::RequestObstacleVault(FVector Direction,FString& Error)
{
    if(!InspectObstacleVault(Direction).CanVault){Error=VaultAssessment.Reason;return false;}
    auto* C=CastChecked<ACharacter>(GetOwner());auto* M=C->GetCharacterMovement();
    auto* AI=Cast<AAIController>(C->GetController());auto* F=AI?AI->GetPathFollowingComponent():nullptr;
    if(F && F->GetStatus()!=EPathFollowingStatus::Moving && F->GetStatus()!=EPathFollowingStatus::Idle)
    {Error=TEXT("Navigation is already paused or waiting");return false;}
    C->GetMesh()->HandleExistingParallelEvaluationTask(true,true);
    VaultRequestID=0;VaultWasMoving=M->Velocity.Size2D()>2.f;
    if(F && F->GetStatus()==EPathFollowingStatus::Moving)
    {VaultRequestID=F->GetCurrentRequestId().GetID();VaultWasMoving=true;F->PauseMove(FAIRequestID::CurrentRequest,EPathFollowingVelocityMode::Reset);}
    VaultOriginalOrient=M->bOrientRotationToMovement;
    VaultOriginalRadius=C->GetCapsuleComponent()->GetUnscaledCapsuleRadius();
    VaultOriginalHalf=C->GetCapsuleComponent()->GetUnscaledCapsuleHalfHeight();
    VaultOriginalMesh=C->GetMesh()->GetRelativeLocation(); VaultStartLocation=C->GetActorLocation();
    HoldVaultMovement();M->bOrientRotationToMovement=false;
    VaultActive=true;VaultStarted=false;VaultReversing=false;VaultClock=VaultWait=0.f;ClearCrossStep();SetIdle(false);
    auto* MM=AnimNode<FAnimNode_MotionMatching>(C->GetMesh()->GetAnimInstance());
    MM->SetDatabaseToSearch(VaultGeometry().Database,EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
    MatchingFloat(MM,TEXT("SearchThrottleTime"),0.f);MatchingFloat(MM,TEXT("BlendTime"),.12f);MatchingFloat(MM,TEXT("PlayRateMultiplier"),0.f);
    Status.Action=VaultGeometry().Name;Status.Stage=TEXT("VaultPreparing");Status.Terrain=TEXT("VaultObstacle");Status.Error.Reset();++Status.ActionChanges;
    return true;
}

void UHumanoidLocomotionComponent::FinishVault(bool Resume)
{
    if(!VaultActive)return;
    auto* C=CastChecked<ACharacter>(GetOwner());auto* M=C->GetCharacterMovement();auto* Mesh=C->GetMesh();
    VaultHands[0]=VaultHands[1]=FEgoHandIKTarget();
    VaultFeet[0]=VaultFeet[1]=FEgoVaultFootTarget();
    if(VaultStarted)
    {
        // This runs only at a verified ground endpoint (or editor teardown).
        const FVector Target=VaultReversing?VaultStartLocation:VaultAssessment.Landing;
        const FVector Before=C->GetActorLocation();
        C->GetCapsuleComponent()->SetCapsuleSize(VaultOriginalRadius,VaultOriginalHalf,false);
        C->SetActorLocation(Target,false);Mesh->SetRelativeLocation(VaultOriginalMesh);
        M->SetMovementMode(MOVE_Walking);M->bForceNextFloorCheck=true;
    }
    M->bOrientRotationToMovement=VaultOriginalOrient;M->MaxWalkSpeed=Status.RequestedSpeed;
    auto* AI=Cast<AAIController>(C->GetController());auto* F=AI?AI->GetPathFollowingComponent():nullptr;
    const bool Owns=VaultRequestID && F && F->GetCurrentRequestId().GetID()==VaultRequestID && F->GetStatus()==EPathFollowingStatus::Paused;
    if(Owns)
    {
        if(Resume)
        {
            const auto Path=F->GetPath(); const FVector Goal=Path.IsValid()?Path->GetEndLocation():C->GetActorLocation();
            const float Acceptance=F->GetAcceptanceRadius();F->ResumeMove();
            if(F->GetStatus()==EPathFollowingStatus::Idle && Path.IsValid() && FVector::Dist2D(Goal,C->GetActorLocation())>Acceptance+10.f)
                AI->MoveToLocation(Goal,Acceptance,false,true,true,false,nullptr,false);
        }
        else AI->StopMovement();
    }
    const bool Moving=Resume && ((F && F->GetStatus()==EPathFollowingStatus::Moving) || (!VaultRequestID && VaultWasMoving));
    M->Velocity=Moving?VaultDirection*Status.RequestedSpeed:FVector::ZeroVector;
    GroundAction=ActionCatalog->Select(Status.RequestedSpeed,GroundAction);GroundDatabase=ActionCatalog->GroundActions[GroundAction].Database;IdleActive=!Moving;
    if(auto* MM=AnimNode<FAnimNode_MotionMatching>(Mesh->GetAnimInstance()))
    {
        MM->SetDatabaseToSearch(Moving?GroundDatabase.Get():ActionCatalog->IdleDatabase.Get(),EPoseSearchInterruptMode::InterruptOnDatabaseChangeAndInvalidateContinuingPose);
        MatchingFloat(MM,TEXT("SearchThrottleTime"),0.f);MatchingFloat(MM,TEXT("BlendTime"),.18f);
        MatchingFloat(MM,TEXT("PlayRateMultiplier"),Moving?ActionCatalog->PlaybackRate(GroundAction,Status.RequestedSpeed):1.f);
    }
    VaultActive=false;GroundIKAlpha=1.f;TurnCooldown=.25f;
    Status.LeftHandWeight=Status.RightHandWeight=0.f;
    Status.Action=Moving?ActionCatalog->GroundActions[GroundAction].Name:FName(TEXT("idle_neutral"));Status.Stage=Moving?TEXT("Walking"):TEXT("Idle");++Status.ActionChanges;
    if(VaultDisablePending){VaultDisablePending=false;Disable();}
}

bool UHumanoidLocomotionComponent::UpdateVault(float Dt)
{
    auto* C=CastChecked<ACharacter>(GetOwner());auto* M=C->GetCharacterMovement();auto* Mesh=C->GetMesh();
    auto* MM=AnimNode<FAnimNode_MotionMatching>(Mesh->GetAnimInstance()); const auto& A=VaultGeometry();
    HoldVaultMovement();VaultWait+=Dt;
    M->bOrientRotationToMovement=false;
    if(VaultStarted)M->SetMovementMode(MOVE_Custom);
    if(!VaultStarted)
    {
        if(MM->GetAnimAsset()!=A.Animation || MM->AnimPlayers.IsEmpty())
        {if(VaultWait>2.f){Status.Error=TEXT("Vault database did not become ready");FinishVault(false);}return true;}
        // No displacement is allowed while waiting for the selected action.
        if(FVector::Dist(C->GetActorLocation(),VaultStartLocation)>2.f)
        {Status.Error=TEXT("Vault entry moved before playback became ready");FinishVault(false);return true;}
        M->SetMovementMode(MOVE_Custom);
        auto* Capsule = C->GetCapsuleComponent();
        const float ShapeRatio = VaultBodyScale / Capsule->GetShapeScale();
        Capsule->SetCapsuleSize(EgoVault::Radius*ShapeRatio,EgoVault::Half*ShapeRatio,false);
        const FVector Center=VaultPoint(A.Sample(0).Travel,0,true);
        const FVector Delta=Center-C->GetActorLocation();
        C->SetActorLocation(Center,false);
        const FTransform Parent = Mesh->GetAttachParent()->GetSocketTransform(Mesh->GetAttachSocketName());
        Mesh->SetRelativeLocation(VaultOriginalMesh-Parent.InverseTransformVector(Delta));
        VaultStarted=true;
    }
    float Next=FMath::Clamp(VaultClock+(VaultReversing?-Dt:Dt),0.f,A.Duration);
    FString Error;
    if(!VaultReversing && (!VaultSurface.IsValid() || !VaultSurface->GetComponentTransform().Equals(VaultSurfaceTransform,.01f)))Error=TEXT("Vault support moved or disappeared");
    const int32 Substeps=FMath::Max(1,FMath::CeilToInt(FMath::Abs(Next-VaultClock)*120.f));
    FEgoVaultFootTarget NextFeet[2];
    for(int32 I=1;I<=Substeps && Error.IsEmpty();++I)
        CheckVaultSegment(FMath::Lerp(VaultClock,Next,float(I-1)/Substeps),FMath::Lerp(VaultClock,Next,float(I)/Substeps),
            Error,.1f,I==Substeps?NextFeet:nullptr);
    if(Error.IsEmpty() && (Next>=A.Duration || (VaultReversing && Next<=0.f)))
    {
        // The landing may have changed since planning. Never expand a capsule
        // through a newly arrived blocker at the final ground endpoint.
        FCollisionQueryParams Q(SCENE_QUERY_STAT(EgoVaultRestore),false,C);
        FCollisionResponseParams Response(C->GetCapsuleComponent()->GetCollisionResponseToChannels());
        if(GetWorld()->OverlapBlockingTestByChannel(VaultReversing?VaultStartLocation:VaultAssessment.Landing,
            FQuat::Identity,C->GetCapsuleComponent()->GetCollisionObjectType(),
            FCollisionShape::MakeCapsule(VaultOriginalRadius*C->GetCapsuleComponent()->GetShapeScale(),VaultOriginalHalf*C->GetCapsuleComponent()->GetShapeScale()),Q,Response))
            Error=TEXT("Vault standing endpoint became obstructed");
    }
    if(!Error.IsEmpty())
    {
        Status.Error=Error;Status.Stage=TEXT("VaultBlocked");
        VaultHands[0]=VaultHands[1]=FEgoHandIKTarget();
        VaultReversing=true;return true;
    }
    const FVector Target=VaultPoint(A.Sample(Next).Travel,Next,true);
    FHitResult Hit;M->SafeMoveUpdatedComponent(Target-C->GetActorLocation(),C->GetActorQuat(),true,Hit);
    if(Hit.IsValidBlockingHit())
    {Status.Error=TEXT("Vault movement blocked after collision recheck");VaultReversing=true;return true;}
    VaultClock=Next;
    VaultFeet[0]=NextFeet[0];
    VaultFeet[1]=NextFeet[1];
    MM->AnimPlayers[0].GetAssetPlayerNode()->SetAccumulatedTime(VaultClock);
    MatchingFloat(MM,TEXT("PlayRateMultiplier"),0.f);MatchingFloat(MM,TEXT("SearchThrottleTime"),100000.f);
    GroundIKAlpha=VaultReversing?0.f:FMath::Clamp((VaultClock-(A.Duration-.12f))/.12f,0.f,1.f);
    for(int32 I=0;I<2;++I)
    {
        VaultHands[I].Wrist=VaultHandGoals[I];VaultHands[I].Weight=VaultReversing?0.f:A.Hands[I].Weight(VaultClock);
        VaultHands[I].ConstrainSupportPlane=A.Poses[0].HandRotations.Num()==2;
        VaultHands[I].UnplantedClearance=A.UnplantedHandClearance;
    }
    Status.LeftHandWeight=VaultHands[0].Weight;Status.RightHandWeight=VaultHands[1].Weight;
    Status.LeftHandGoal=VaultHandGoals[0].GetLocation();Status.RightHandGoal=VaultHandGoals[1].GetLocation();
    Status.Stage=VaultReversing?TEXT("VaultReturning"):VaultClock<A.Hands[0].Enter?TEXT("VaultTakeoff"):
        VaultClock<A.Hands[1].Exit?TEXT("VaultHandSupport"):TEXT("VaultLanding");
    Status.Animation=GetPathNameSafe(A.Animation);Status.AnimationTime=VaultClock;Status.AnimationRate=1.f;
    Status.AppliedSpeed=FVector::Dist2D(C->GetActorLocation(),LastLocation)/Dt;LastLocation=C->GetActorLocation();
    if(DebugDraw)for(int32 I=0;I<2;++I)if(VaultHands[I].Weight>.01f)DrawDebugSphere(GetWorld(),VaultHandGoals[I].GetLocation(),3.f,8,FColor::Cyan,false,0.f);
    if((VaultReversing && VaultClock<=0.f) || VaultClock>=A.Duration)FinishVault(!VaultReversing);
    return true;
}

FObstacleVaultAssessment UHumanoidLocomotionLibrary::InspectObstacleVault(AActor* Humanoid,FVector Direction)
{
    if(IsValid(Humanoid))if(auto* C=Humanoid->FindComponentByClass<UHumanoidLocomotionComponent>())return C->InspectObstacleVault(Direction);
    FObstacleVaultAssessment R;R.Reason=TEXT("Enable automatic locomotion first");return R;
}
FHumanoidLocomotionStatus UHumanoidLocomotionLibrary::RequestObstacleVault(AActor* Humanoid,FVector Direction)
{
    auto S=GetLocomotionStatus(Humanoid);if(!S.Enabled)S=EnableAutomaticLocomotion(Humanoid);if(!S.Enabled)return S;
    auto* C=Humanoid->FindComponentByClass<UHumanoidLocomotionComponent>();FString Error;
    if(!C->RequestObstacleVault(Direction,Error))return Failure(Error);return C->Status;
}
