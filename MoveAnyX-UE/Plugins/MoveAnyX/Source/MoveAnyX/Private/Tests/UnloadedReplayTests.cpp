#include "G1ReplayActor.h"

#if WITH_DEV_AUTOMATION_TESTS
#include "Dom/JsonObject.h"
#include "Misc/AutomationTest.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FMoveAnyXUnloadedReplayTest,
    "MoveAnyX.Replay.UnloadedStatus",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FMoveAnyXUnloadedReplayTest::RunTest(const FString&)
{
    // GetReplayStatus is used to report failures before either rig is assigned.
    const FString Status = GetDefault<AG1ReplayActor>()->GetReplayStatus();
    TSharedPtr<FJsonObject> Data;
    if (!TestTrue(TEXT("Readable status before rig registration"),
        FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Status), Data) && Data.IsValid()))
        return false;
    TestEqual(TEXT("No frames"), Data->GetIntegerField(TEXT("frames")), 0);
    TestEqual(TEXT("No source bones"), Data->GetIntegerField(TEXT("source_bones")), 0);
    TestEqual(TEXT("No target bones"), Data->GetIntegerField(TEXT("target_bones")), 0);
    TestTrue(TEXT("Includes load errors"), Data->HasField(TEXT("error")));
    return true;
}
#endif
