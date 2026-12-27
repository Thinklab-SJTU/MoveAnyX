#if WITH_DEV_AUTOMATION_TESTS
#include "HumanoidLocomotionLibrary.h"
#include "Engine/World.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "Misc/AutomationTest.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FNavigationPathFacingTest,
    "MoveAnyX.Navigation.WaypointFacingOwnership",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FNavigationPathFacingTest::RunTest(const FString& Parameters)
{
    UWorld* World = UWorld::CreateWorld(EWorldType::GamePreview, false);
    if (!TestNotNull(TEXT("Preview world"), World)) return false;
    ACharacter* Character = World->SpawnActor<ACharacter>();
    UCharacterMovementComponent* Movement = Character->GetCharacterMovement();
    auto* Locomotion = NewObject<UHumanoidLocomotionComponent>(Character);
    Character->AddInstanceComponent(Locomotion);
    Locomotion->RegisterComponent();

    Character->bUseControllerRotationYaw = true;
    Movement->bOrientRotationToMovement = false;
    Movement->bUseControllerDesiredRotation = true;
    const FRotator InitialRate(0, 270, 0);
    Movement->RotationRate = InitialRate;

    Locomotion->SetPathFacing(true);
    Character->FaceRotation(FRotator(0, 105, 0), 1.f / 30.f);
    TestTrue(TEXT("A new AI focus cannot snap the pawn to the next leg"),
        FMath::IsNearlyZero(Character->GetActorRotation().Yaw));
    TestTrue(TEXT("Walking steers at a bounded rate"), Movement->bOrientRotationToMovement
        && Movement->RotationRate.Yaw > 0 && Movement->RotationRate.Yaw < 105.f * 30.f);
    TestFalse(TEXT("The AI focus does not compete with an authored turn"), Movement->bUseControllerDesiredRotation);

    // A planted turn owns yaw. Receiving another waypoint must not switch
    // movement rotation back on or save over the original controller settings.
    Movement->bOrientRotationToMovement = false;
    Locomotion->SetPathFacing(true);
    TestFalse(TEXT("An active turn keeps rotation control"), Movement->bOrientRotationToMovement);
    Locomotion->SetPathFacing(false);
    TestTrue(TEXT("Controller facing restored"), Character->bUseControllerRotationYaw
        && Movement->bUseControllerDesiredRotation && !Movement->bOrientRotationToMovement);
    TestTrue(TEXT("Original rotation rate restored"), Movement->RotationRate.Equals(InitialRate));
    World->DestroyWorld(false);
    return true;
}
#endif
