// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#if WITH_DEV_AUTOMATION_TESTS
#include "AnimationPoseReadiness.h"
#include "Misc/AutomationTest.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAnimationPoseReadinessTest,
    "WalkAnywhere.Animation.InitialPoseReadiness",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::ClientContext | EAutomationTestFlags::EngineFilter)

bool FAnimationPoseReadinessTest::RunTest(const FString& Parameters)
{
    FReferenceSkeleton Reference;
    {
        FReferenceSkeletonModifier Modify(Reference, nullptr);
        Modify.Add(FMeshBoneInfo(TEXT("root"), TEXT("root"), INDEX_NONE), FTransform::Identity);
        Modify.Add(FMeshBoneInfo(TEXT("upper_arm"), TEXT("upper_arm"), 0), FTransform(FVector(0, 10, 0)));
        Modify.Add(FMeshBoneInfo(TEXT("forearm"), TEXT("forearm"), 1), FTransform(FVector(0, 20, 0)));
    }
    FPoseSnapshot Snapshot;
    Snapshot.bIsValid = true;
    Snapshot.BoneNames = {TEXT("root"), TEXT("upper_arm"), TEXT("forearm")};
    Snapshot.LocalTransforms = Reference.GetRefBonePose();
    TestFalse(TEXT("A valid bind-pose snapshot is not an authored transition"),
        SimCapturePose::HasAuthoredArticulation(Snapshot, Reference));
    Snapshot.LocalTransforms[0] = FTransform(FRotator(0, 90, 0), FVector(100, 0, 88));
    TestFalse(TEXT("Root displacement/heading does not authorize a bind-pose blend"),
        SimCapturePose::HasAuthoredArticulation(Snapshot, Reference));
    Snapshot.LocalTransforms[1].SetRotation(FQuat(FVector::ForwardVector, .4));
    TestTrue(TEXT("An articulated existing pose remains a valid transition source"),
        SimCapturePose::HasAuthoredArticulation(Snapshot, Reference));
    Snapshot.bIsValid = false;
    TestFalse(TEXT("An invalid snapshot never becomes a source"),
        SimCapturePose::HasAuthoredArticulation(Snapshot, Reference));
    TestFalse(TEXT("A default asset at spawn time zero is not an executed pose"),
        SimCapturePose::IsSourceReady(true, true, 0.f, 0.f, true, true));
    TestTrue(TEXT("A genuinely played T-pose remains a valid source"),
        SimCapturePose::IsSourceReady(true, true, .5f, 0.f, true, false));
    TestTrue(TEXT("An evaluated articulated animation graph remains valid"),
        SimCapturePose::IsSourceReady(true, false, 0.f, 1.f/30.f, true, true));
    TestFalse(TEXT("Updating only placement does not validate a reference graph pose"),
        SimCapturePose::IsSourceReady(true, false, 0.f, 1.f/30.f, true, false));
    return true;
}
#endif
