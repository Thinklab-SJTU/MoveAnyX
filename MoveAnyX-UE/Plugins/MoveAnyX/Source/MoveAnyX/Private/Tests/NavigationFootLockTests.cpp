// Copyright (c) 2026 CityParkWithEgo. All Rights Reserved.
#include "NavigationFootLock.h"
#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FNavigationFootLockParentTest,
	"MoveAnyX.Navigation.FootLock.ActualBoneParent",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FNavigationFootLockParentTest::RunTest(const FString& Parameters)
{
	const FTransform AuthoredKnee(FRotator(11, 15, 21), FVector(12, 8, 54));
	const FTransform SolvedKnee(FRotator(-12, 32, 4), FVector(13, 5, 47));
	const FTransform SolvedAnkle(FRotator(8, 15, -7), FVector(27, 10, 5));
	const FTransform RollLocal(FRotator(7, -3, 18), FVector(3, 1, -49.66));
	const FTransform AuthoredRoll = RollLocal * AuthoredKnee;
	const FTransform SolvedRoll = RollLocal * SolvedKnee;

	const FTransform Direct = NavigationFootLock::SolvedLocalTransform(
		SolvedAnkle, AuthoredKnee, AuthoredKnee, SolvedKnee);
	TestTrue(TEXT("Direct knee-to-ankle chain reaches the component-space target"),
		(Direct * SolvedKnee).Equals(SolvedAnkle, 0.001));
	const FTransform WithRoll = NavigationFootLock::SolvedLocalTransform(
		SolvedAnkle, AuthoredRoll, AuthoredKnee, SolvedKnee);
	TestTrue(TEXT("An intermediate ankle-roll joint preserves the solved foot target"),
		(WithRoll * SolvedRoll).Equals(SolvedAnkle, 0.001));
	TestTrue(TEXT("Fixture reproduces the old parent-space error"),
		FVector::Dist((Direct * SolvedRoll).GetLocation(), SolvedAnkle.GetLocation()) > 40);
	return true;
}
#endif
