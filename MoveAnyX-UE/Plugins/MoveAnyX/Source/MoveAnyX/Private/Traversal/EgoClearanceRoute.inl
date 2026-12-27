// A NavMesh corridor can fit its configured agent but not the live character.
// Validate local obstacle-policy routes with the live capsule before following.
namespace EgoClearanceRoute
{
struct FEdge
{
    bool Tested = false;
    bool Clear = false;
    float Length = 0.f;
    TArray<FVector> Points;
};

bool Check(ACharacter* Character, const TArray<FVector>& Points, FHitResult& Blocker, int32& Budget)
{
    const auto* Capsule = Character->GetCapsuleComponent();
    const auto* Movement = Character->GetCharacterMovement();
    const float Half = Capsule->GetScaledCapsuleHalfHeight();
    const float Radius = Capsule->GetScaledCapsuleRadius();
    const auto Shape = FCollisionShape::MakeCapsule(Radius, Half);
    const FCollisionResponseParams Responses(Capsule->GetCollisionResponseToChannels());
    FCollisionQueryParams Params(SCENE_QUERY_STAT(EgoRouteClearance), false, Character);
    auto* World = Character->GetWorld();
    FVector Previous = FVector::ZeroVector;
    bool HavePrevious = false;
    for (int32 Segment = 0; Segment < Points.Num(); ++Segment)
    {
        const FVector A = Points[FMath::Max(0, Segment - 1)], B = Points[Segment];
        const int32 Steps = FMath::Max(1, FMath::CeilToInt(FVector::Dist(A, B) / 10.f));
        for (int32 Sample = (Segment == 0 ? 0 : 1); Sample <= Steps; ++Sample)
        {
            if (--Budget < 0) return false;
            const FVector Foot = FMath::Lerp(A, B, float(Sample) / Steps);
            FHitResult Floor;
            if (!World->LineTraceSingleByChannel(Floor,
                Foot + FVector(0,0,Movement->MaxStepHeight + 5.f),
                Foot - FVector(0,0,Movement->MaxStepHeight + 30.f),
                Capsule->GetCollisionObjectType(), Params, Responses) || !Movement->IsWalkable(Floor))
            {
                // A permissive path may already run inside a tall obstacle.
                // A short floor trace starting inside it can miss its top;
                // still return the obstructing component for detour discovery.
                Blocker = Floor;
                if (!Blocker.GetComponent())
                {
                    const FVector Expected = Foot + FVector(0,0,Half+2.15f);
                    World->SweepSingleByChannel(Blocker, HavePrevious ? Previous : Expected,
                        Expected, FQuat::Identity, Capsule->GetCollisionObjectType(), Shape, Params, Responses);
                    if (!Blocker.GetComponent())
                        World->LineTraceSingleByChannel(Blocker, Foot+FVector(0,0,250), Foot-FVector(0,0,5),
                            Capsule->GetCollisionObjectType(), Params, Responses);
                }
                return false;
            }
            // Match CharacterMovement's small standing floor gap, retaining full
            // capsule height; lifting the capsule must never hide low headroom.
            const FVector Center(Foot.X, Foot.Y, Floor.ImpactPoint.Z + Half + 2.15f);
            if (World->SweepSingleByChannel(Blocker, HavePrevious ? Previous : Center,
                Center, FQuat::Identity, Capsule->GetCollisionObjectType(), Shape, Params, Responses)) return false;
            Previous = Center;
            HavePrevious = true;
        }
    }
    return HavePrevious;
}

bool Find(ACharacter* Character, FVector Start, FVector Goal, TArray<FVector>& Out, bool& Detoured)
{
    // Bounded local visibility graph. Nodes are discovered from colliding
    // components, never actor names, scene coordinates, or prescribed actions.
    constexpr int32 MaxNodes = 96;
    TArray<FVector> Nodes{Start, Goal};
    TArray<FEdge> Edges;
    Edges.SetNum(MaxNodes * MaxNodes);
    float Distances[MaxNodes];
    bool Closed[MaxNodes] = {};
    TArray<FVector> Routes[MaxNodes];
    for (float& Distance : Distances) Distance = TNumericLimits<float>::Max();
    Distances[0] = 0.f; Routes[0].Add(Start);
    TSet<const UPrimitiveComponent*> Seen;
    int32 Budget = 60000;
    auto* Navigation = FNavigationSystem::GetCurrent<UNavigationSystemV1>(Character->GetWorld());
    if (!Navigation) return false;
    auto Discover = [&](const FHitResult& Hit)
    {
        const auto* Object = Hit.GetComponent();
        if (!Object || Seen.Contains(Object) || Nodes.Num() >= MaxNodes) return;
        Seen.Add(Object);
        // Extra corner margin also accommodates path following's turn tolerance.
        const float Margin = Character->GetCapsuleComponent()->GetScaledCapsuleRadius() * 2.f + 20.f;
        const FBox Bounds = Object->Bounds.GetBox().ExpandBy(FVector(Margin, Margin, 0));
        for (const FVector2D& Corner : {FVector2D(Bounds.Min.X, Bounds.Min.Y), FVector2D(Bounds.Min.X, Bounds.Max.Y),
            FVector2D(Bounds.Max.X, Bounds.Min.Y), FVector2D(Bounds.Max.X, Bounds.Max.Y)})
        {
            if (Nodes.Num() >= MaxNodes) break;
            FNavLocation Projected;
            // Collision hits are capsule-centre sweeps; rejected floor hits
            // are surface traces. Use the requested route's support layer,
            // rather than subtracting capsule height from both kinds of hit.
            const FVector Candidate(Corner.X, Corner.Y, Start.Z);
            if (!Navigation->ProjectPointToNavigation(Candidate, Projected, FVector(20,20,60))) continue;
            if (FVector::Dist2D(Candidate, Projected.Location) > 20.f) continue;
            bool Duplicate = false;
            for (const FVector& Existing : Nodes) Duplicate |= FVector::Dist(Existing, Projected.Location) < 10.f;
            if (!Duplicate) Nodes.Add(Projected.Location);
        }
        // Earlier reachable nodes must also be connected to newly found corners.
        for (bool& Done : Closed) Done = false;
    };
    while (Budget > 0)
    {
        int32 From = INDEX_NONE;
        for (int32 I = 0; I < Nodes.Num(); ++I)
            if (!Closed[I] && Distances[I] < TNumericLimits<float>::Max() &&
                (From == INDEX_NONE || Distances[I]+FVector::Dist(Nodes[I],Goal) < Distances[From]+FVector::Dist(Nodes[From],Goal))) From = I;
        if (From == INDEX_NONE)
        {
            UE_LOG(LogTemp,Display,TEXT("Clearance replan exhausted connections: nodes=%d blockers=%d budget=%d"),Nodes.Num(),Seen.Num(),Budget);
            return false;
        }
        if (From == 1)
        { Out = MoveTemp(Routes[1]); Detoured = Seen.Num() > 0; return true; }
        Closed[From] = true;
        for (int32 To = 1; To < Nodes.Num(); ++To)
        {
            if (To == From) continue;
            FEdge& Edge = Edges[From * MaxNodes + To];
            if (!Edge.Tested)
            {
                Edge.Tested = true;
                // First try the actual connection between discovered corners.
                // Asking permissive Recast for a shortest path every time can
                // fold ALL detour edges back through the rejected stair wall.
                FVector NavHit;
                FHitResult Hit;
                const TArray<FVector> Direct{Nodes[From], Nodes[To]};
                if (!UNavigationSystemV1::NavigationRaycast(Character->GetWorld(), Nodes[From], Nodes[To], NavHit, {}, Character->GetController()))
                {
                    Edge.Clear = Check(Character, Direct, Hit, Budget);
                    if (Edge.Clear) Edge.Points = Direct;
                    else Discover(Hit);
                }
                if (!Edge.Clear)
                {
                    const auto* Path = UNavigationSystemV1::FindPathToLocationSynchronously(
                        Character->GetWorld(), Nodes[From], Nodes[To], Character);
                    if (!Path || !Path->IsValid() || Path->IsPartial() || Path->PathPoints.Num() < 2 ||
                        FVector::Dist2D(Path->PathPoints.Last(), Nodes[To]) > 20.f) continue;
                    Edge.Points = Path->PathPoints;
                    // Include connectors: projection must not conceal an unchecked
                    // gap between the character/waypoint and the NavMesh corridor.
                    Edge.Points.Insert(Nodes[From], 0);
                    Edge.Points.Add(Nodes[To]);
                    Edge.Clear = Check(Character, Edge.Points, Hit, Budget);
                    if (!Edge.Clear) { Discover(Hit); continue; }
                }
                for (int32 P = 1; P < Edge.Points.Num(); ++P)
                    Edge.Length += FVector::Dist(Edge.Points[P-1], Edge.Points[P]);
            }
            if (Edge.Clear && Distances[From] + Edge.Length < Distances[To])
            {
                Distances[To] = Distances[From] + Edge.Length;
                Routes[To] = Routes[From];
                for (const FVector& Point : Edge.Points)
                    if (!Point.Equals(Routes[To].Last(), 1.f)) Routes[To].Add(Point);
                Closed[To] = false;
            }
        }
    }
    UE_LOG(LogTemp,Display,TEXT("Clearance replan exhausted budget: nodes=%d blockers=%d"),Nodes.Num(),Seen.Num());
    return false; // No proven route within the local search budget.
}

bool Follow(ACharacter* Character, const TArray<FVector>& Points, bool KeepVelocity)
{
    auto* Controller = Cast<AAIController>(Character->GetController());
    if (!Controller || Points.Num() < 2) return false;
    FAIMoveRequest Request;
    Request.SetGoalLocation(Points.Last());
    Request.SetAcceptanceRadius(12.f);
    Request.SetReachTestIncludesAgentRadius(false);
    Request.SetAllowPartialPath(false);
    Request.SetUsePathfinding(false);
    const FNavPathSharedPtr Path = MakeShared<FNavigationPath, ESPMode::ThreadSafe>(Points);
    // RequestMove replaces an active path without resetting velocity. Keep the
    // explicit stop for ordinary bypasses; gentle approach edits stay continuous.
    if (!KeepVelocity) Controller->StopMovement();
    if (!Controller->RequestMove(Request, Path).IsValid()) return false;
    if (auto* Locomotion = Character->FindComponentByClass<UHumanoidLocomotionComponent>())
        Locomotion->Status.NavigationRoute = Points;
    return true;
}

bool Follow(ACharacter* Character, const TArray<FVector>& Points)
{
    return Follow(Character, Points, false);
}
}
