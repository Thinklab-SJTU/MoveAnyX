#include "ReplayTransportPivot.h"
#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FReplayCarrySwingReachTest, "Replay.Transport.CarrySwingReach",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FReplayCarrySwingReachTest::RunTest(const FString& Parameters)
{
    const FVector Hip(100., 200., 75.);
    const FVector Normal(0., .6, .8);
    const FVector Along = FVector::ForwardVector;
    const FVector2D Reach(65., 70.);

    for (const double InitialPlanarDistance : {0., 5., 40.})
    {
        FTransform Swing(FQuat::Identity, Hip - 60. * Normal + InitialPlanarDistance * Along);
        FReplayTransportPivot::FitCarrySwing(Hip, Reach, Normal, Hip + Along, Swing);
        const FVector Offset = Swing.GetLocation() - Hip;
        TestTrue(TEXT("The ankle stays at the planned clearance"),
            FMath::IsNearlyEqual(FVector::DotProduct(Offset, Normal), -60.));
        TestTrue(TEXT("The ankle remains reachable within the knee limits"),
            FMath::IsNearlyEqual(Offset.Size(), InitialPlanarDistance < 10. ? Reach.X : Reach.Y));
        TestTrue(TEXT("The ankle stays on the same side of the hip"),
            FVector::DotProduct(Offset, Along) > 0.);
    }
    FVector Previous = Hip - 60. * Normal + 25. * Along;
    const FVector Across = FVector::CrossProduct(Normal, Along);
    for (const double TargetDistance : {3., 0., -3., -25., -25., -25., -25., -25., -25., -25., -25., -25.})
    {
        FTransform Swing(FQuat::Identity, Hip - 60. * Normal + TargetDistance * Along + Across);
        FReplayTransportPivot::FitCarrySwing(Hip, Reach, Normal, Previous, Swing, 10.);
        const FVector Offset = Swing.GetLocation() - Hip;
        TestTrue(TEXT("A crossing ankle keeps its height"), FMath::IsNearlyEqual(FVector::DotProduct(Offset, Normal), -60.));
        TestTrue(TEXT("A crossing ankle still satisfies the knee limits"), Offset.Size() >= Reach.X - .001 && Offset.Size() <= Reach.Y + .001);
        TestTrue(TEXT("Crossing the hip does not step across the whole annulus"), FVector::Dist(Previous, Swing.GetLocation()) <= 10.001);
        Previous = Swing.GetLocation();
    }
    TestTrue(TEXT("The ankle can still reach the opposite side of the hip"), FVector::DotProduct(Previous - Hip, Along) < -24.);

    FTransform Crossing(FQuat::Identity, Hip - 60. * Normal + 3. * Along);
    FReplayTransportPivot::FitCarrySwing(Hip, Reach, Normal, Hip - 60. * Normal + 7. * Along,
        Crossing, 10., 6.);
    TestTrue(TEXT("Sufficient clearance lets the ankle take a direct path"),
        FVector::VectorPlaneProject(Crossing.GetLocation() - Hip, Normal).Equals(3. * Along, .001));
    TestTrue(TEXT("Direct crossing still respects minimum reach"),
        FMath::IsNearlyEqual(FVector::Dist(Crossing.GetLocation(), Hip), Reach.X));
    TestTrue(TEXT("Direct crossing only uses the clearance above the surface"),
        FVector::DotProduct(Crossing.GetLocation() - Hip, Normal) >= -66.);

    const FVector Start = 35. * Along;
    const FVector Desired = 14. * Across;
    const FVector Direct = Start + (Desired - Start).GetClampedToMaxSize(10.);
    const FVector Closest = FReplayTransportPivot::ProjectCarrySwingXY(Desired, Start, Normal, 25., 36., 10.);
    TestTrue(TEXT("When the straight swing is feasible it can advance laterally immediately"),
        Closest.Equals(Direct, .001));
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FReplayCarryStanceReachTest, "Replay.Transport.CarryStanceReach",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FReplayCarryStanceReachTest::RunTest(const FString& Parameters)
{
    const FVector Offset(75., 0., -75.);
    const double Reach = 80.;
    const FVector Demand = FReplayTransportPivot::CarryReachCorrection(Offset, Reach);

    const FVector Free = FReplayTransportPivot::FitCarryStanceDemand(Offset, Reach, Demand, 70.);
    TestTrue(TEXT("An uncapped pelvis keeps the planned correction"), Free.Equals(Demand));

    const FVector Limited = FReplayTransportPivot::FitCarryStanceDemand(Offset, Reach, Demand, 20.);
    TestTrue(TEXT("Planar correction stays within its budget"), FMath::IsNearlyEqual(Limited.Size2D(), 20.));
    TestTrue(TEXT("The remaining reachable height keeps stance contact"),
        FMath::IsNearlyEqual((Offset - Limited).Size(), Reach));
    TestTrue(TEXT("Only the extra height needed for contact is consumed"), Limited.Z < Demand.Z);

    return true;
}
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FReplayCarryPelvisReleaseTest, "Replay.Transport.CarryPelvisRelease",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FReplayCarryPelvisReleaseTest::RunTest(const FString& Parameters)
{
    FReplayTransportPivot Pivot;
    Pivot.CarryStandingLegLength = 80.;
    Pivot.CarryPlanarLimit = 30.;
    Pivot.CarryDropLimit = 9.;
    Pivot.CarryPreviousShift = FVector(-22., 0., 0.);
    Pivot.CarryPreviousVelocity = FVector(20., 0., 0.);
    Pivot.CarryStepSeconds = 1. / 30.;
    Pivot.CarryTravelDirection = FVector::ForwardVector;
    const FVector Released = Pivot.LimitCarryPelvis(FVector::ZeroVector);
    const double ReleaseSpeed = (Released.X - Pivot.CarryPreviousShift.X) / Pivot.CarryStepSeconds;
    TestTrue(TEXT("The pelvic correction recovers without a forward surge"),
        FMath::IsNearlyEqual(ReleaseSpeed, .25 * Pivot.CarryStandingLegLength));

    Pivot.StanceSeconds = .18;
    const FVector Settled = Pivot.LimitCarryPelvis(FVector::ZeroVector);
    TestTrue(TEXT("The settled support returns to the ordinary recovery rate"), Settled.X > Released.X);
    return true;
}

#endif
