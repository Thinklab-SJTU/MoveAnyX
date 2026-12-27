#if WITH_DEV_AUTOMATION_TESTS

#include "InstanceIdRegistry.h"
#include "Misc/AutomationTest.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FInstanceIdRegistryEncodingTest,
	"SimCapture.InstanceRegistry.Rgb24RoundTrip",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FInstanceIdRegistryEncodingTest::RunTest(const FString& Parameters)
{
	TestEqual(TEXT("background remains black"), FInstanceIdRegistry::EncodeId(0), FColor::Black);
	TestEqual(TEXT("first id uses red low byte"), FInstanceIdRegistry::EncodeId(1), FColor(1, 0, 0, 255));
	TestEqual(TEXT("green byte"), FInstanceIdRegistry::EncodeId(0x0100), FColor(0, 1, 0, 255));
	TestEqual(TEXT("blue byte"), FInstanceIdRegistry::EncodeId(0x010000), FColor(0, 0, 1, 255));
	TestEqual(TEXT("max id round trip"), FInstanceIdRegistry::DecodeColor(FInstanceIdRegistry::EncodeId(0xFFFFFF)), 0xFFFFFFu);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FInstanceIdRegistryAllocationTest,
	"SimCapture.InstanceRegistry.StableAllocation",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FInstanceIdRegistryAllocationTest::RunTest(const FString& Parameters)
{
	FInstanceIdRegistry Registry;
	uint32 ActorId = 0;
	uint32 RepeatedActorId = 0;
	uint32 FirstInstanceId = 0;
	uint32 RepeatedFirstInstanceId = 0;

	TestTrue(TEXT("register actor"), Registry.RegisterActor(TEXT("/World/ActorA"), ActorId));
	TestEqual(TEXT("background is skipped"), ActorId, 1u);
	TestTrue(TEXT("repeat actor"), Registry.RegisterActor(TEXT("/World/ActorA"), RepeatedActorId));
	TestEqual(TEXT("actor id is stable"), RepeatedActorId, ActorId);

	TestTrue(TEXT("reserve three plant ids"), Registry.RegisterInstancedComponent(TEXT("/World/Foliage/HISM0"), 3, FirstInstanceId));
	TestEqual(TEXT("range follows actor"), FirstInstanceId, 2u);
	TestTrue(TEXT("repeat component"), Registry.RegisterInstancedComponent(TEXT("/World/Foliage/HISM0"), 3, RepeatedFirstInstanceId));
	TestEqual(TEXT("component range is stable"), RepeatedFirstInstanceId, FirstInstanceId);
	TestEqual(TEXT("next id follows full range"), Registry.GetNextId(), 5u);

	uint32 RejectedId = 0;
	TestFalse(TEXT("same key with changed count is rejected"), Registry.RegisterInstancedComponent(TEXT("/World/Foliage/HISM0"), 4, RejectedId));
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(
	FInstanceIdRegistryCapacityTest,
	"SimCapture.InstanceRegistry.CapacityBoundary",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FInstanceIdRegistryCapacityTest::RunTest(const FString& Parameters)
{
	FInstanceIdRegistry Registry(4);
	uint32 FirstId = 0;
	uint32 ActorId = 0;
	uint32 RejectedId = 0;

	TestTrue(TEXT("reserve ids 1 to 3"), Registry.RegisterInstancedComponent(TEXT("HISM"), 3, FirstId));
	TestEqual(TEXT("range begins at one"), FirstId, 1u);
	TestTrue(TEXT("last available id"), Registry.RegisterActor(TEXT("Actor"), ActorId));
	TestEqual(TEXT("last id is four"), ActorId, 4u);
	TestFalse(TEXT("overflow is rejected"), Registry.RegisterActor(TEXT("Overflow"), RejectedId));
	TestEqual(TEXT("failed allocation leaves output at background"), RejectedId, 0u);
	return true;
}

#endif
