namespace EgoStepTraversal
{
bool Check(ACharacter* Character, const TArray<FVector>& Route, float& LargestRise, FString& Reason,
    FVector* CrossingFar = nullptr)
{
    const EgoStairs::FSettings Settings;
    const auto* Movement = Character->GetCharacterMovement();
    const auto* Capsule = Character->GetCapsuleComponent();
    const float Limit = FMath::Min(Settings.MaxStepHeight, Movement->MaxStepHeight);
    const float Radius = Capsule->GetScaledCapsuleRadius(), Half = Capsule->GetScaledCapsuleHalfHeight();
    const float Tread = 2.f * (Settings.FootHalfLength + Settings.EdgeMargin) + Settings.SampleSpacing;
    FCollisionQueryParams Params(SCENE_QUERY_STAT(EgoStepTraversal), false, Character);
    const FCollisionResponseParams Responses(Capsule->GetCollisionResponseToChannels());
    const ECollisionChannel Channel = Capsule->GetCollisionObjectType();
    auto* World = Character->GetWorld();
    auto Reject = [&](const TCHAR* Message) { Reason = Message; return false; };
    TArray<FVector> Positions;
    TArray<EgoTerrain::FSample> Profiles[3];
    float Distance = 0.f;
    // All three lanes include the outer edges of both existing stair footprints.
    const float LaneWidth = 12.f + Settings.FootHalfWidth + Settings.EdgeMargin;
    for (int32 Segment = 1; Segment < Route.Num(); ++Segment)
    {
        const FVector A = Route[Segment-1], B = Route[Segment];
        const float Length = FVector::Dist2D(A, B);
        if (Length < .1f) continue;
        const FVector Forward = (B-A).GetSafeNormal2D(), Side(-Forward.Y, Forward.X, 0);
        const int32 Count = FMath::Max(1, FMath::CeilToInt(Length / Settings.SampleSpacing));
        for (int32 Sample = Positions.IsEmpty() ? 0 : 1; Sample <= Count; ++Sample)
        {
            if (Positions.Num() >= 1500) return Reject(TEXT("Step corridor exceeds local validation budget"));
            const FVector Point = FMath::Lerp(A, B, float(Sample)/Count);
            float Heights[3];
            for (int32 Lane = 0; Lane < 3; ++Lane)
            {
                const FVector Probe = Point + Side * (Lane-1) * LaneWidth;
                FHitResult Hit;
                if (!World->LineTraceSingleByChannel(Hit, Probe + FVector(0,0,Movement->MaxStepHeight + 5.f),
                    Probe - FVector(0,0,Movement->MaxStepHeight + 30.f), Channel, Params, Responses) ||
                    !Movement->IsWalkable(Hit) || !Movement->CanStepUp(Hit))
                {
                    Reason=FString::Printf(TEXT("Missing walkable support or surface disallows stepping at %s (step %.1f, hit %s)"),
                        *Probe.ToCompactString(),Movement->MaxStepHeight,*GetNameSafe(Hit.GetComponent()));
                    return false;
                }
                Heights[Lane] = Hit.ImpactPoint.Z;
                Profiles[Lane].Add({true, Distance + Length * Sample/Count, Heights[Lane], float(Hit.ImpactNormal.Z)});
            }
            if (FMath::Abs(Heights[0]-Heights[1]) > Settings.HeightTolerance ||
                FMath::Abs(Heights[2]-Heights[1]) > Settings.HeightTolerance)
                return Reject(TEXT("Insufficient support width for both foot lanes"));
            Positions.Add(FVector(Point.X, Point.Y, Heights[1]));
        }
        Distance += Length;
    }
    // A path can end in the middle of a perfectly usable stair tread. Measure
    // the rest of that SAME supporting surface; do not treat the truncated
    // route as the physical end of the tread, or extend movement past the goal.
    if (Positions.Num()>1)
    {
        const FVector End=Positions.Last();
        const FVector Forward=(End-Positions[Positions.Num()-2]).GetSafeNormal2D();
        const FVector Side(-Forward.Y,Forward.X,0);
        const float EndDistance=Profiles[1].Last().Distance;
        for(float Extra=Settings.SampleSpacing;Extra<=Tread+Settings.SampleSpacing;Extra+=Settings.SampleSpacing)
        {
            FHitResult Hits[3];bool Supported=true;
            for(int32 Lane=0;Lane<3;++Lane)
            {
                const FVector P=End+Forward*Extra+Side*(Lane-1)*LaneWidth;
                Supported &= World->LineTraceSingleByChannel(Hits[Lane],P+FVector(0,0,Limit+5),P-FVector(0,0,Limit+30),Channel,Params,Responses)
                    && Movement->IsWalkable(Hits[Lane]) && Movement->CanStepUp(Hits[Lane])
                    && FMath::Abs(Hits[Lane].ImpactPoint.Z-End.Z)<=Settings.HeightTolerance;
            }
            if(!Supported)break;
            for(int32 Lane=0;Lane<3;++Lane)
                Profiles[Lane].Add({true,EndDistance+Extra,float(Hits[Lane].ImpactPoint.Z),float(Hits[Lane].ImpactNormal.Z)});
        }
    }
    LargestRise = 0.f;
    for (const auto& Profile : Profiles)
    {
        bool HasSteps = false;
        float Rise = 0.f;
        if (!EgoTerrain::CanStepRoute(Profile, Limit, Tread, HasSteps, Rise, CrossingFar != nullptr))
            return Reject(TEXT("Riser exceeds stair capability or tread is too short for a supported footstep"));
        if (!HasSteps) return Reject(TEXT("No step on the navigation corridor"));
        LargestRise = FMath::Max(LargestRise, Rise);
    }
    if (CrossingFar)
    {
        int32 Crossings = 0;
        const auto& Samples = Profiles[1];
        for (int32 I = 1; I < Samples.Num(); ++I)
        {
            if (Samples[I].Height-Samples[I-1].Height < Settings.MinStepHeight) continue;
            int32 Last = I;
            while (Last+1 < Samples.Num() && FMath::Abs(Samples[Last+1].Height-Samples[I].Height) <= Settings.HeightTolerance) ++Last;
            if (Samples[Last].Distance-Samples[I].Distance >= Tread) continue;
            if (++Crossings > 1 || Last+1 >= Samples.Num() ||
                Samples[Last+1].Distance-Samples[I-1].Distance + 2.f*(Settings.FootHalfLength+Settings.EdgeMargin) > Settings.MaxCrossStride)
                return Reject(TEXT("Narrow crossing exceeds one supported stride"));
            *CrossingFar = Positions[Last+1];
        }
        if (Crossings != 1) return Reject(TEXT("No single narrow raised strip to cross"));
    }
    // Predict the standing body envelope over risers, including the capsule's
    // forward/backward extent. This is read-only: CharacterMovement executes
    // real StepUp and floor following, while the existing stair IK places feet.
    const auto Shape = FCollisionShape::MakeCapsule(Radius, Half);
    // The body extends past the final centre point even though movement stops
    // there. Include nearby stair surfaces in the clearance envelope, without
    // extending the navigation path or its required footstep sequence.
    TArray<FVector> Envelope=Positions;
    if(Positions.Num()>1)
    {
        const FVector End=Positions.Last();
        const FVector Forward=(End-Positions[Positions.Num()-2]).GetSafeNormal2D();
        float Z=End.Z;
        for(float D=Settings.SampleSpacing;D<=Radius+Settings.SampleSpacing;D+=Settings.SampleSpacing)
        {
            const FVector P=End+Forward*D;
            FHitResult Hit;
            if(!World->LineTraceSingleByChannel(Hit,FVector(P.X,P.Y,Z+Limit+5),FVector(P.X,P.Y,Z-Limit-5),Channel,Params,Responses)
                || !Movement->IsWalkable(Hit) || !Movement->CanStepUp(Hit) || FMath::Abs(Hit.ImpactPoint.Z-Z)>Limit)break;
            Z=Hit.ImpactPoint.Z;Envelope.Add(FVector(P.X,P.Y,Z));
        }
    }
    FVector Previous = Character->GetActorLocation();
    for (int32 I = 0; I < Positions.Num(); ++I)
    {
        float FloorZ = Positions[I].Z;
        for (int32 J = I-1; J >= 0 && Profiles[1][I].Distance-Profiles[1][J].Distance <= Radius; --J)
            FloorZ = FMath::Max(FloorZ, float(Positions[J].Z));
        for (int32 J = I+1; J < Envelope.Num() && FVector::Dist2D(Envelope[J],Positions[I]) <= Radius; ++J)
            FloorZ = FMath::Max(FloorZ, float(Envelope[J].Z));
        const FVector Center(Positions[I].X, Positions[I].Y, FloorZ + Half + 2.15f);
        const FVector Corner = Center.Z > Previous.Z
            ? FVector(Previous.X, Previous.Y, Center.Z) : FVector(Center.X, Center.Y, Previous.Z);
        FHitResult Hit;
        if (World->SweepSingleByChannel(Hit, Previous, Corner, FQuat::Identity, Channel, Shape, Params, Responses) ||
            World->SweepSingleByChannel(Hit, Corner, Center, FQuat::Identity, Channel, Shape, Params, Responses))
            return Reject(TEXT("Stepping body envelope has insufficient collision/head clearance"));
        Previous = Center;
    }
    Reason = TEXT("All risers, foot supports and standing capsule clearance fit the existing stair executor");
    return true;
}
}
