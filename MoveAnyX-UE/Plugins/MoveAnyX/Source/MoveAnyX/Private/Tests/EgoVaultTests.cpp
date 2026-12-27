#if WITH_DEV_AUTOMATION_TESTS
#include "Misc/AutomationTest.h"
#include "EgoLocomotionCatalog.h"
#include "HumanoidLocomotionLibrary.h"
#include "Engine/World.h"
#include "Engine/StaticMeshActor.h"
#include "Components/StaticMeshComponent.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "Components/CapsuleComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "AIController.h"
#include "Navigation/PathFollowingComponent.h"
#include "NavigationData.h"
#include "Engine/Engine.h"
#include "NavigationSystem.h"
#include "NavMesh/RecastNavMesh.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FEgoVaultGeometryTest,"Ego.Traversal.VaultGeometry",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FEgoVaultGeometryTest::RunTest(const FString&)
{
    auto* Catalog=UEgoLocomotionCatalog::LoadDefault();
    if(!TestTrue(TEXT("Installed vault capability is complete"),Catalog && Catalog->ActiveVault().IsValid()))return false;
    const auto& A=Catalog->ActiveVault();
    TestTrue(TEXT("Transferred travel starts at zero"),A.Sample(0).Travel.IsNearlyZero(.001f));
    TestTrue(TEXT("Vertical travel returns to the floor"),FMath::Abs(A.Sample(A.Duration).Travel.Z)<.001f);
    for(const auto& H:A.Hands)
    {
        TestEqual(TEXT("No hand IK before contact"),H.Weight(0),0.f);
        TestEqual(TEXT("Full lock at planted contact"),H.Weight((H.Plant+H.Release)*.5f),1.f);
        TestEqual(TEXT("No hand IK at clip exit"),H.Weight(A.Duration),0.f);
    }
    auto* World=UWorld::CreateWorld(EWorldType::GamePreview,false);
    if(!World)return false;
    auto Box=[&](FVector Center,FVector Size)
    {
        auto* B=World->SpawnActor<AStaticMeshActor>(Center,FRotator::ZeroRotator);
        B->GetStaticMeshComponent()->SetStaticMesh(LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube")));
        B->GetStaticMeshComponent()->SetCollisionProfileName(TEXT("BlockAll"));B->SetActorScale3D(Size/100.f);return B;
    };
    Box(FVector(0,0,-20),FVector(2000,2000,40));
    auto* C=World->SpawnActor<ACharacter>(FVector(0,0,96),FRotator::ZeroRotator);
    auto* L=NewObject<UHumanoidLocomotionComponent>(C);C->AddInstanceComponent(L);L->RegisterComponent();
    L->ActionCatalog=Catalog;L->VaultDirection=FVector::ForwardVector;L->VaultOrigin=FVector::ZeroVector;
    L->VaultBaseHeight=A.PelvisHeight+20.f;L->VaultAssessment.DistanceScale=1.f;
    float Center=0;for(const auto& H:A.Hands)Center+=(H.Wrist+H.Rotation.RotateVector(H.PalmOffset)).Y*.5f;
    auto* Obstacle=Box(FVector(Center,0,40),FVector(40,240,80));L->VaultSurface=Obstacle->GetStaticMeshComponent();
    auto Check=[&](float Height,FString& Error)
    {
        const float Top=Height+L->VaultOrigin.Z;
        Obstacle->SetActorScale3D(FVector(.4,2.4,Top/100.f));Obstacle->SetActorLocation(FVector(Center,0,Top*.5f));
        L->VaultAssessment.Height=Height;
        L->VaultSupportLowering=0.f;
        for(int32 I=0;I<2;++I)
        {
            const auto& H=A.Hands[I];const float T=(H.Plant+H.Release)*.5f;
            FVector Palm=L->VaultPoint(H.Wrist+H.Rotation.RotateVector(H.PalmOffset),T,false);
            Palm.X=FMath::Clamp(float(Palm.X),Center-12.f,Center+12.f);Palm.Z=Top+A.PalmClearance;
            const FQuat Rotation=FRotator(0,-90,0).Quaternion()*H.Rotation;
            L->VaultHandGoals[I]=FTransform(Rotation,Palm-Rotation.RotateVector(H.PalmOffset));
        }
        return L->FitVaultContacts(Error);
    };
    const float NominalCenter=Center;
    const TArray<float> Heights=A.Name==TEXT("vault_box")?TArray<float>{60.f,65.f,70.f,75.f}:TArray<float>{43.f,45.f,50.f,55.f,60.f,65.f,70.f,75.f,80.f,85.f};
    for(float MeshFloor:{0.f,5.f})
    for(float Scale:{.95f,1.f,1.05f})
    for(float Height:Heights)
    {
        L->VaultOrigin.Z=MeshFloor;L->VaultAssessment.DistanceScale=Scale;Center=NominalCenter*Scale;
        FString Error;const bool Clear=Check(Height,Error);
        TestTrue(FString::Printf(TEXT("%.0fcm world support, mesh offset %.0f, travel scale %.2f: %s"),Height+MeshFloor,MeshFloor,Scale,*Error),Clear);
    }
    auto* Ceiling=Box(FVector(Center,0,160),FVector(250,250,20));
    FString Error;TestFalse(TEXT("Low ceiling rejects traversal"),Check(80.f,Error));
    Ceiling->Destroy();
    World->DestroyWorld(false);
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FEgoVaultNavigationTest,"Ego.Traversal.VaultNavigation",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FEgoVaultNavigationTest::RunTest(const FString&)
{
    auto* Catalog=UEgoLocomotionCatalog::LoadDefault();
    if(!TestTrue(TEXT("Locomotion catalog exists"),Catalog && !Catalog->GroundActions.IsEmpty()))return false;
    auto* World=UWorld::CreateWorld(EWorldType::GamePreview,false);
    if(!World)return false;
    auto* Floor=World->SpawnActor<AStaticMeshActor>(FVector(0,0,-20),FRotator::ZeroRotator);
    Floor->GetStaticMeshComponent()->SetStaticMesh(LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube")));
    Floor->GetStaticMeshComponent()->SetCollisionProfileName(TEXT("BlockAll"));Floor->SetActorScale3D(FVector(40,40,.4));
    auto* C=World->SpawnActor<ACharacter>(FVector(0,0,90),FRotator::ZeroRotator);
    auto* AI=World->SpawnActor<AAIController>();AI->Possess(C);
    auto* F=AI->GetPathFollowingComponent();auto* M=C->GetCharacterMovement();
    F->UpdateCachedComponents();M->SetMovementMode(MOVE_Walking);
    auto* L=NewObject<UHumanoidLocomotionComponent>(C);C->AddInstanceComponent(L);L->RegisterComponent();
    L->ActionCatalog=Catalog;L->Status.RequestedSpeed=120.f;
    L->VaultOriginalOrient=M->bOrientRotationToMovement;
    L->VaultOriginalRadius=C->GetCapsuleComponent()->GetUnscaledCapsuleRadius();
    L->VaultOriginalHalf=C->GetCapsuleComponent()->GetUnscaledCapsuleHalfHeight();
    L->VaultOriginalMesh=C->GetMesh()->GetRelativeLocation();L->VaultStartLocation=C->GetActorLocation();
    L->VaultDirection=FVector::ForwardVector;
    L->VaultAssessment.Landing=FVector(400,0,L->VaultOriginalHalf+2.f);
    auto Request=[&](FVector Goal)
    {
        const TArray<FVector> Points={C->GetActorLocation()-FVector(0,0,L->VaultOriginalHalf),Goal};
        const auto Path=MakeShared<FNavigationPath,ESPMode::ThreadSafe>(Points);
        FAIMoveRequest Move;Move.SetGoalLocation(Goal);Move.SetAcceptanceRadius(12.f);
        Move.SetUsePathfinding(false);Move.SetAllowPartialPath(false);
        return AI->RequestMove(Move,Path);
    };
    auto Begin=[&]()
    {
        const FAIRequestID ID=Request(FVector(1000,0,0));
        TestTrue(TEXT("A real path-following request was accepted"),ID.IsValid());
        F->PauseMove(ID,EPathFollowingVelocityMode::Reset);
        L->VaultRequestID=ID.GetID();L->VaultActive=L->VaultStarted=true;
        L->VaultWasMoving=true;L->VaultReversing=false;
        C->GetCapsuleComponent()->SetCapsuleSize(18.f,38.f,false);M->SetMovementMode(MOVE_Custom);
        return ID;
    };
    const FAIRequestID Before=Begin();
    for(int32 Frame=0;Frame<72;++Frame)
    {
        M->Velocity=FVector(120,0,0);C->AddMovementInput(FVector::ForwardVector,1.f,true);
        L->HoldVaultMovement();
        TestTrue(TEXT("Traversal clears movement without losing paused navigation"),M->Velocity.IsNearlyZero() && F->GetStatus()==EPathFollowingStatus::Paused);
        TestEqual(TEXT("Traversal retains the same request ID"),F->GetCurrentRequestId().GetID(),Before.GetID());
    }
    L->FinishVault(true);
    TestTrue(TEXT("Landing restores standing collision"),FMath::IsNearlyEqual(C->GetCapsuleComponent()->GetUnscaledCapsuleHalfHeight(),L->VaultOriginalHalf));
    TestTrue(TEXT("Landing resumes the paused path"),F->GetStatus()==EPathFollowingStatus::Moving);
    TestEqual(TEXT("Resume preserves the goal request"),F->GetCurrentRequestId().GetID(),Before.GetID());
    TestTrue(TEXT("Landing selects moving locomotion"),M->Velocity.Size2D()>100.f && L->Status.Stage==TEXT("Walking"));
    // Explicit cancellation must never be revived by a traversal landing.
    Begin();AI->StopMovement();L->HoldVaultMovement();L->FinishVault(true);
    TestTrue(TEXT("Canceled path stays canceled at landing"),F->GetStatus()==EPathFollowingStatus::Idle && M->Velocity.IsNearlyZero());
    // A newly supplied goal takes precedence over the paused one.
    Begin();const FAIRequestID Replacement=Request(FVector(800,200,0));
    L->HoldVaultMovement();L->FinishVault(true);
    TestEqual(TEXT("Landing never resurrects an obsolete goal"),F->GetCurrentRequestId().GetID(),Replacement.GetID());
    TestTrue(TEXT("Replacement goal remains active"),F->GetStatus()==EPathFollowingStatus::Moving);
    // Negative control proves this test detects the original engine API mistake.
    Begin();M->StopMovementImmediately();
    TestTrue(TEXT("Immediate stop reproduces the original lost-path failure"),F->GetStatus()==EPathFollowingStatus::Idle);
    L->VaultStarted=false;L->FinishVault(false);
    World->DestroyWorld(false);return true;
}
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FEgoJumpCoverageTest,"Ego.Traversal.JumpCoverage",EAutomationTestFlags::EditorContext|EAutomationTestFlags::EngineFilter)
bool FEgoJumpCoverageTest::RunTest(const FString&)
{
    UWorld* World=nullptr;
    for(const auto& Context:GEngine->GetWorldContexts())
        if(Context.WorldType==EWorldType::Editor && Context.World() && Context.World()->GetMapName().Contains(TEXT("StairCourse")))World=Context.World();
    if(!TestNotNull(TEXT("Run this test with the existing StairCourse loaded"),World))return false;
    auto* Catalog=UEgoLocomotionCatalog::LoadDefault();
    if(!TestNotNull(TEXT("Catalog"),Catalog))return false;
    FActorSpawnParameters Spawn;Spawn.ObjectFlags|=RF_Transient;
    auto* C=World->SpawnActor<ACharacter>(FVector(-1782,-1500,90.15),FRotator::ZeroRotator,Spawn);
    C->GetCapsuleComponent()->SetCapsuleSize(34,88);
    auto* L=NewObject<UHumanoidLocomotionComponent>(C);C->AddInstanceComponent(L);L->RegisterComponent();L->ActionCatalog=Catalog;
    auto* Nav=FNavigationSystem::GetCurrent<UNavigationSystemV1>(World);
    auto* Recast=Nav?Cast<ARecastNavMesh>(Nav->GetDefaultNavDataInstance(FNavigationSystem::DontCreate)):nullptr;
    if(!TestNotNull(TEXT("Arena Recast navigation"),Recast)){C->Destroy();return false;}
    const float OriginalRatio=Recast->SimplificationElevationRatio;
    Recast->SimplificationElevationRatio=1.f;
    Recast->TileSizeUU=300.f;
    for(uint8 I=0;I<uint8(ENavigationDataResolution::MAX);++I)
    {Recast->SetCellSize(ENavigationDataResolution(I),10.f);Recast->SetCellHeight(ENavigationDataResolution(I),2.f);}
    Nav->Build();Recast->EnsureBuildCompletion();
    for(float Approach:{182.f,165.f,150.f})
    {
        C->SetActorLocation(FVector(-1600-Approach,-1500,90.15));
        FHitResult Floor;FCollisionQueryParams Q(SCENE_QUERY_STAT(EgoJumpCoverage),false,C);
        World->LineTraceSingleByChannel(Floor,C->GetActorLocation(),C->GetActorLocation()-FVector(0,0,150),ECC_Visibility,Q);
        C->GetCharacterMovement()->CurrentFloor.HitResult=Floor;
        FString Error;const bool Clear=L->PlanObstacleJump(FVector::ForwardVector,Error);
        AddInfo(FString::Printf(TEXT("Jump coverage approach %.1f accepted=%d: %s"),Approach,Clear,*Error));
        TestTrue(FString::Printf(TEXT("40cm obstacle with elevation-preserving navigation at %.0fcm approach: %s"),Approach,*Error),Clear);
    }
    Recast->SimplificationElevationRatio=OriginalRatio;
    C->Destroy();return true;
}
#endif
