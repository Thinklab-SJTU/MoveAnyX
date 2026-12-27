#if WITH_DEV_AUTOMATION_TESTS
#include "Misc/AutomationTest.h"
#include "Engine/StaticMeshActor.h"
#include "EgoTerrainProfile.h"
#include "PoseSearch/PoseSearchDatabase.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FEgoGroundTurnAnchorTest, "Ego.Locomotion.GroundTurnAnchor",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FEgoGroundTurnAnchorTest::RunTest(const FString&)
{
    FGroundFootSupport Foot;
    const FVector Observed(30, 12, 7), Ball(11, 2, -4), RotatedBall(6, 9, -3);
    Foot.UpdateContact(true, false, Observed - FVector(7, 0, 0), FVector::ZeroVector);
    Foot.UpdateContact(true, true, Observed, Ball);
    TestTrue(TEXT("Entering a turn plants the observed forefoot instead of an unachieved gait target"),
        Foot.WorldGoal.Equals(Observed) && Foot.Anchor.Equals(Observed + Ball));
    Foot.UpdateContact(true, true, Observed + FVector(4, 0, 0), RotatedBall);
    TestTrue(TEXT("A held forefoot lets the ankle roll around the same world point"),
        (Foot.WorldGoal + RotatedBall).Equals(Observed + Ball));
    const FVector Next(46, 26, 8);
    Foot.UpdateContact(false, true, Next, RotatedBall);
    Foot.UpdateContact(true, true, Next, RotatedBall);
    TestTrue(TEXT("After a swing the forefoot acquires the new landing"),
        Foot.Anchor.Equals(Next + RotatedBall));
    Foot.UpdateContact(true, false, Next, FVector::ZeroVector);
    TestTrue(TEXT("Returning to gait takes the evaluated ankle"), Foot.Anchor.Equals(Next));
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FEgoStairGoalBindingTest, "Ego.Stair.SemanticGoalBinding",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FEgoStairGoalBindingTest::RunTest(const FString&)
{
    using namespace EgoStairs;
    UClass* Class = LoadClass<UAnimInstance>(nullptr, TEXT("/Game/SMPL_UTILS/SMPL_walk_ABP.SMPL_walk_ABP_C"));
    if (!TestNotNull(TEXT("Project stair animation blueprint"), Class)) return false;
    auto* Mesh = NewObject<USkeletalMeshComponent>();
    auto* Anim = NewObject<UAnimInstance>(Mesh, Class);
    FEgoStairSkeleton Rig;
    const FName Owner = MakeUniqueObjectName(Mesh, Class);
    FIKRigGoal* Feet[2] = {};
    VisitRigNodes(Anim, [&](FName, FAnimNode_IKRig& Node)
    {
        if (!Node.RigDefinitionAsset) return;
        Node.RigDefinitionAsset = DuplicateObject(Node.RigDefinitionAsset.Get(), Mesh,
            MakeUniqueObjectName(Mesh, UIKRigDefinition::StaticClass()));
        for (auto* Effector : Node.RigDefinitionAsset->GetGoalArray())
        {
            if (!Effector || !Effector->IsIn(Node.RigDefinitionAsset.Get())) continue;
            for (int32 I = 0; I < 2; ++I)
            {
                if (Effector->BoneName != Rig.Leg(I).Ankle) continue;
                for (auto& Goal : Node.Goals)
                {
                    if (Goal.Name != Effector->GoalName) continue;
                    Goal.Name = Effector->GoalName = I == 0 ? TEXT("SupportA") : TEXT("SupportB");
                    Feet[I] = &Goal;
                    break;
                }
            }
        }
    });
    if (!TestTrue(TEXT("Both effectors exist in the project graph"), Feet[0] && Feet[1])) return false;
    Feet[0]->PositionSpace = EIKRigGoalSpace::Component;
    Feet[1]->PositionSpace = EIKRigGoalSpace::Additive;
    TestTrue(TEXT("Arbitrarily named goals bind"), BindWorldFootGoals(Owner, Anim, Rig));
    TestTrue(TEXT("Both goals switch to world"), Feet[0]->PositionSpace == EIKRigGoalSpace::World &&
        Feet[1]->PositionSpace == EIKRigGoalSpace::World);
    TestTrue(TEXT("Repeated binds keep original spaces"), BindWorldFootGoals(Owner, Anim, Rig));
    RestoreBlueprintGoalSpaces(Owner);
    TestTrue(TEXT("Both node-local spaces restored"), Feet[0]->PositionSpace == EIKRigGoalSpace::Component &&
        Feet[1]->PositionSpace == EIKRigGoalSpace::Additive);
    Feet[0]->TransformSource = EIKRigGoalTransformSource::Bone;
    TestFalse(TEXT("A bone-driven goal cannot take a world-space pin"), BindWorldFootGoals(Owner, Anim, Rig));
    Feet[0]->TransformSource = EIKRigGoalTransformSource::Manual;
    FAnkleGoalPair Ambiguous;
    VisitRigNodes(Anim, [&](FName Name, FAnimNode_IKRig& Node)
    {
        Ambiguous.Consider(Name, Node, Rig);
        Ambiguous.Consider(TEXT("SecondNode"), Node, Rig);
    });
    TestFalse(TEXT("Duplicate ankle drivers cannot form a unique pair"), Ambiguous.IsComplete());
    Feet[1]->Name = TEXT("Unbound");
    TestFalse(TEXT("Half a pair is rejected"), BindWorldFootGoals(Owner, Anim, Rig));
    TestTrue(TEXT("The remaining goal keeps its prior space"), Feet[0]->PositionSpace == EIKRigGoalSpace::Component);
    return true;
}

// Disposable collision fixture for the PIE integration check. It cannot create
// objects in an editor world or save anything into the user's map.
static FAutoConsoleCommandWithWorld FEgoStairTestCourse(TEXT("ego.StairIK.TestCourse"),
    TEXT("Create an eight-step, 18 cm high / 30 cm deep validation course in PIE only."),
    FConsoleCommandWithWorldDelegate::CreateLambda([](UWorld* World)
    {
        if (!World || World->WorldType != EWorldType::PIE) return;
        UStaticMesh* Cube = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
        if (!Cube) return;
        auto Box = [&](float X, float Width, float Height)
        {
            FActorSpawnParameters Params;
            Params.ObjectFlags |= RF_Transient;
            auto* Actor = World->SpawnActor<AStaticMeshActor>(FVector(100000 + X, 100000, 1000 + Height * 0.5f - 20), FRotator::ZeroRotator, Params);
            if (!Actor) return;
            Actor->Tags.Add(TEXT("EgoStairValidation"));
            Actor->GetStaticMeshComponent()->SetMobility(EComponentMobility::Movable);
            Actor->GetStaticMeshComponent()->SetStaticMesh(Cube);
            Actor->GetStaticMeshComponent()->SetCollisionProfileName(TEXT("BlockAll"));
            Actor->SetActorScale3D(FVector(Width / 100, 2.4f, (Height + 40) / 100));
        };
        Box(-80, 240, 0);
        for (int32 I = 0; I < 8; ++I) Box(55 + 30 * I, 30, 18 * (I + 1));
        Box(400, 240, 144);
        UE_LOG(LogTemp, Display, TEXT("STAIR_VALIDATION_COURSE_READY"));
    }));

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FEgoStairTreadSamplingTest, "Ego.Stair.TreadDepthSampling",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FEgoStairTreadSamplingTest::RunTest(const FString&)
{
    using namespace EgoTerrain;
    auto Profile = [](float Width, float EndDistance)
    {
        TArray<FSample> Samples;
        for (float Distance = 0.f; Distance <= EndDistance; Distance += 3.f)
        {
            const float Height = Distance < 12.f ? 52.f : Distance < 12.f + Width ? 26.f : 0.f;
            Samples.Add({true, Distance, Height, 1.f});
        }
        return Classify(Samples);
    };
    const FProfile Descending = Profile(24.f, 42.f);
    TestTrue(TEXT("A bracketed 24 cm tread supports descending stair classification"), Descending.Kind == EKind::Down);
    TestEqual(TEXT("Use both bracketed risers to estimate the tread depth"), Descending.TreadDepth, 24.f);
    TestTrue(TEXT("A bracketed 21 cm tread is rejected"), Profile(21.f, 42.f).Kind == EKind::Blocked);
    TestTrue(TEXT("A truncated tread with insufficient visible support remains unknown"),
        Profile(24.f, 30.f).Kind == EKind::Unknown);
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FEgoStairSurfaceTest, "Ego.Stair.AutomaticSurfaces",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FEgoStairSurfaceTest::RunTest(const FString&)
{
    using namespace EgoStairs;
    FSettings Settings;
    auto Surface = [](FVector Point, float Z)
    {
        FSurface S;
        S.bValid = true;
        S.Point = FVector(Point.X, Point.Y, Z);
        return S;
    };
    const FVector Forward(1, 0, 0);
    const FVector Lane(0, 12, 0);
    for (const float Sign : {-1.0f, 1.0f})
    {
        auto Staircase = [&](const FVector& P) { return Surface(P, Sign * (P.X < 15 ? 0 : P.X < 45 ? 18 : P.X < 75 ? 36 : 54)); };
        const FPlan Plan = FFootPlacementPolicy::FindLanding(FVector::ZeroVector, Lane, Forward, 34, Settings, Staircase);
        TestTrue(TEXT("Automatically finds ascending and descending treads"), Plan.bValid);
        TestTrue(TEXT("Chooses the immediately adjacent tread"), FMath::IsNearlyEqual(Plan.Surface.Point.Z, Sign * 18));
        TestTrue(TEXT("Preserves the other foot's lateral lane"), FMath::IsNearlyEqual(Plan.Surface.Point.Y, 12.0));
        TestTrue(TEXT("Full footprint is inset from the edges"), Plan.Surface.Point.X >= 25 && Plan.Surface.Point.X <= 35);
    }
    auto Landing = [&](const FVector& P) { return Surface(P, P.X < 15 ? 18 : 0); };
    const FPlan LastStep = FFootPlacementPolicy::FindLanding(FVector(0, 0, 18), Lane, Forward, 34, Settings, Landing);
    TestTrue(TEXT("Final stair landing does not stretch the stride to the scan midpoint"),
        LastStep.bValid && LastStep.Terrain == ETerrain::Down && LastStep.StepDistance <= 34.0f);
    auto EntryStairs = [&](const FVector& P) { return Surface(P, P.X < 40 ? 0 : P.X < 70 ? 18 : 36); };
    FPlan FarEntry;
    FarEntry.bValid = true; FarEntry.Terrain = ETerrain::Up;
    FarEntry.Surface = Surface(FVector(54, 12, 0), 18); FarEntry.StepDistance = 38; FarEntry.StepHeight = 18;
    const FPlan LateEntry = ConstrainUpLanding(FarEntry, FVector(16,12,0), FVector(-15,12,83), Forward,
        76, 8, 0, 38, Settings, EntryStairs);
    TestTrue(TEXT("Late upward entry approaches on the current floor inside body reach"),
        LateEntry.bValid && LateEntry.Terrain == ETerrain::Flat && LateEntry.Surface.Point.X + 15 <= 38);
    const FPlan ReadyEntry = ConstrainUpLanding(FarEntry, FVector(16,12,0), FVector(-15,12,83), Forward,
        76, 8, 35, 38, Settings, EntryStairs);
    TestTrue(TEXT("A full swing can still reach the first adjacent upward tread"),
        ReadyEntry.bValid && ReadyEntry.Terrain == ETerrain::Up && ReadyEntry.Surface.Point.Z == 18);
    const FPlan SameDown = ConstrainUpLanding(LastStep, FVector(0,0,18), FVector(-100,12,83), Forward,
        76, 8, 0, 34, Settings, Landing);
    TestTrue(TEXT("Upward entry constraint leaves accepted descending targets unchanged"),
        SameDown.Surface.Point == LastStep.Surface.Point && SameDown.StepDistance == LastStep.StepDistance);
    auto Narrow = [&](const FVector& P) { return Surface(P, P.X < 15 ? 0 : P.X < 27 ? 18 : 36); };
    TestFalse(TEXT("Never skips a narrow first tread to use a wider second one"),
        FFootPlacementPolicy::FindLanding(FVector::ZeroVector, Lane, Forward, 34, Settings, Narrow).bValid);
    auto Gap = [&](const FVector& P) { FSurface S = Surface(P, 0); S.bValid = P.X < 8 || P.X > 20; return S; };
    TestFalse(TEXT("Does not step across a missing collision surface"),
        FFootPlacementPolicy::FindLanding(FVector::ZeroVector, Lane, Forward, 34, Settings, Gap).bValid);
    auto Far = [&](const FVector& P) { return Surface(P, P.X < 80 ? 0 : 18); };
    const FPlan Approach = FFootPlacementPolicy::FindLanding(FVector::ZeroVector, Lane, Forward, 34, Settings, Far);
    TestTrue(TEXT("Approaches a distant stair with a normal stride first"), Approach.bValid && Approach.Terrain == ETerrain::Flat && Approach.StepDistance <= 34);
    auto High = [&](const FVector& P) { return Surface(P, P.X < 15 ? 0 : 60); };
    TestFalse(TEXT("Rejects an excessively high first step"),
        FFootPlacementPolicy::FindLanding(FVector::ZeroVector, Lane, Forward, 34, Settings, High).bValid);
    auto CornerHole = [&](const FVector& P) { FSurface S = Surface(P, 0); S.bValid = !(P.X > 40 && P.Y > 15); return S; };
    TestFalse(TEXT("Checks footprint corners, not just a center ray"),
        FFootPlacementPolicy::FindLanding(FVector::ZeroVector, Lane, Forward, 34, Settings, CornerHole).bValid);
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FEgoStairPelvisTest, "Ego.Stair.PelvisReach",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FEgoStairPelvisTest::RunTest(const FString&)
{
    using namespace EgoStairs;
    TestFalse(TEXT("Blocked body cannot send the trailing foot down another tread"),
        CanTransferDown(FVector(0, 0, 90), FVector(45, 10, 8), FVector(1, 0, 0), 30));
    TestTrue(TEXT("Transfer resumes once the body catches the leading support"),
        CanTransferDown(FVector(20, 0, 90), FVector(45, 10, 8), FVector(1, 0, 0), 30));
    TestFalse(TEXT("Descent transfer also works when travelling in negative X"),
        CanTransferDown(FVector(0, 0, 90), FVector(-45, 10, 8), FVector(-1, 0, 0), 30));
    float Lower = -30;
    float Upper = 15;
    TestTrue(TEXT("Descent has a feasible pelvis correction"), ReachInterval(FVector(0, 10, 80), FVector(20, 10, -20), 82, Lower, Upper));
    TestTrue(TEXT("Descent lowers the pelvis enough to reach the lower tread"), Upper < -20 && Upper > -22);
    TestTrue(TEXT("The supporting leg can share the same pelvis interval"), ReachInterval(FVector(0, -10, 80), FVector(-10, -10, 0), 82, Lower, Upper));
    const float Pelvis = FMath::Clamp(0.0f, Lower, Upper);
    TestTrue(TEXT("Corrected descending leg never exceeds its reach"), FVector::Distance(FVector(0, 10, 80 + Pelvis), FVector(20, 10, -20)) <= 82.001f);
    TestFalse(TEXT("Horizontal overreach cannot be hidden by pelvis Z"), ReachInterval(FVector(0, 0, 80), FVector(100, 0, 0), 82, Lower, Upper));
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FEgoStairPhaseTest, "Ego.Stair.V06ContactTiming",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FEgoStairPhaseTest::RunTest(const FString&)
{
    using namespace EgoStairs;
    const UEgoLocomotionCatalog* Catalog = UEgoLocomotionCatalog::LoadDefault();
    UClass* AnimationClass = nullptr;
    UPoseSearchDatabase* Stairs = nullptr;
    FString Error;
    if (!TestTrue(TEXT("The runtime stair catalog is installed"),
        Catalog && Catalog->ResolveRig(AnimationClass, Stairs, Error))) return false;
    UAnimSequence* Sequence = nullptr;
    for (int32 Index = 0; Index < Stairs->GetNumAnimationAssets(); ++Index)
    {
        UAnimSequence* Candidate = Cast<UAnimSequence>(Stairs->GetAnimationAsset(Index));
        if (Candidate && Candidate->GetFName() == FName(TEXT("StairUp_Nav_v06")))
        {
            Sequence = Candidate;
            break;
        }
    }
    if (!TestNotNull(TEXT("The active stair database includes the accepted v06 animation"), Sequence)) return false;
    for (const FName Curve : {FName(TEXT("footplant_l")), FName(TEXT("footplant_r"))})
    {
        int32 Contacts = 0;
        int32 Swings = 0;
        for (int32 I = 0; I < 128; ++I)
        {
            const FPhase Phase = SamplePhase(Sequence, Curve, Sequence->GetPlayLength() * I / 128.0f);
            if (Phase.bContact) ++Contacts;
            else
            {
                ++Swings;
                TestTrue(TEXT("Swing timing remains bounded across the loop seam"), Phase.Swing >= 0 && Phase.Swing <= 1 && Phase.Remaining < Sequence->GetPlayLength());
            }
        }
        TestTrue(*FString::Printf(TEXT("%s has both support and swing phases"), *Curve.ToString()), Contacts > 10 && Swings > 10);
    }
    return true;
}
#endif
