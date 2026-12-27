#if WITH_DEV_AUTOMATION_TESTS
#include "SensorSurfaceQuery.h"
#include "Misc/AutomationTest.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "ProceduralMeshComponent.h"
#include "Components/BoxComponent.h"
#include "LidarSensorActor.h"
#include "RadarSensorActor.h"
#include "VertexSensorActor.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FSensorSurfaceQueryTest,"SimCapture.SurfaceQuery.DynamicTriangles",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FSensorSurfaceQueryTest::RunTest(const FString&)
{
    UWorld* World=UWorld::CreateWorld(EWorldType::GamePreview,false);
    if (!TestNotNull(TEXT("World"),World)) return false;
    // Explicit actor destruction below requires a registered preview world.
    GEngine->CreateNewWorldContext(EWorldType::GamePreview).SetCurrentWorld(World);
    AActor* Actor=World->SpawnActor<AActor>();
    UProceduralMeshComponent* Mesh=NewObject<UProceduralMeshComponent>(Actor);
    Actor->AddInstanceComponent(Mesh); Actor->SetRootComponent(Mesh); Mesh->RegisterComponent();
    Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    auto Geometry=[&](double X)
    {
        // Interior hit avoids relying on edge/vertex epsilon conventions.
        TArray<FVector> V; TArray<int32> T;
        for (int I=0; I<12; ++I)
        {
            const double Plane=X+I*10;
            V.Append({FVector(Plane,-50,-50),FVector(Plane,50,-50),FVector(Plane,0,50)});
            T.Append({I*3,I*3+1,I*3+2});
        }
        Mesh->CreateMeshSection(0,V,T,{},{},{},{},false);
    };
    Geometry(100);
    FSensorSurfaceQuery Query; FCollisionQueryParams Params; FHitResult Hit;
    auto Snapshot=[&](){ return Query.Snapshot(World,FVector::ZeroVector,1000,nullptr,nullptr); };
    auto Trace=[&](){ return Query.Trace(World,FVector::ZeroVector,FVector(500,0,0),Params,Hit); };
    TestTrue(TEXT("Snapshot valid"),Snapshot());
    TestTrue(TEXT("NoCollision procedural is sensed"),Trace());
    TestTrue(TEXT("Exact surface distance"),FMath::Abs(Hit.Distance-100)<.001);
    ALidarSensorActor* Lidar=World->SpawnActor<ALidarSensorActor>();
    Lidar->ConfigureLidar(1,10,120,120,0,0,.1f,0,0,0,0);
    auto Scan=Lidar->CaptureLidar();
    TestEqual(TEXT("One LiDAR return"),Scan.Num(),4);
    Lidar->SetActorScale3D(FVector(100));Lidar->InitializeSensor();
    auto Scaled=Lidar->CaptureLidar();
    TestTrue(TEXT("Mount scale cannot change LiDAR metre coordinates"),Scan==Scaled);
    ARadarSensorActor* Radar=World->SpawnActor<ARadarSensorActor>();
    Radar->ConfigureRadar(10,.1f,.1f,120,0);
    auto RadarScan=Radar->CaptureRadar();Radar->SetActorScale3D(FVector(.01));Radar->ConfigureRadar(10,.1f,.1f,120,0);
    auto RadarScaled=Radar->CaptureRadar();
    TestEqual(TEXT("One radar return"),RadarScan.Num(),4);
    TestTrue(TEXT("Mount scale cannot shorten radar range"),RadarScan==RadarScaled);
    Lidar->Destroy();Radar->Destroy();
    AActor* Occluder=World->SpawnActor<AActor>();
    UBoxComponent* Box=NewObject<UBoxComponent>(Occluder);
    Occluder->AddInstanceComponent(Box); Occluder->SetRootComponent(Box);
    Box->SetBoxExtent(FVector(10)); Box->SetCollisionProfileName(TEXT("BlockAll")); Box->RegisterComponent();
    Box->SetWorldLocation(FVector(50,0,0)); Snapshot(); Trace();
    TestTrue(TEXT("Nearer world collider wins"),FMath::Abs(Hit.Distance-40)<.001);
    Box->SetWorldLocation(FVector(300,0,0)); Snapshot(); Trace();
    TestTrue(TEXT("Nearer procedural surface wins"),FMath::Abs(Hit.Distance-100)<.001);
    Box->DestroyComponent();
    Geometry(140); Snapshot(); Trace();
    TestTrue(TEXT("Updated vertices are sampled without a tick"),FMath::Abs(Hit.Distance-140)<.001);
    Mesh->SetWorldScale3D(FVector(2,1,1)); Snapshot(); Trace();
    TestTrue(TEXT("Nonuniform scale"),FMath::Abs(Hit.Distance-280)<.001);
    Mesh->SetMeshSectionVisible(0,false); Snapshot();
    TestFalse(TEXT("Hidden section ignored"),Trace());
    Mesh->SetMeshSectionVisible(0,true); Mesh->ComponentTags.Add(TEXT("WalkAnywhere.SensorProxy")); Snapshot();
    TestFalse(TEXT("Segmentation sidecar ignored"),Trace());
    Mesh->ComponentTags.Reset();
    Query.Snapshot(World,FVector::ZeroVector,1000,nullptr,Mesh);
    TestFalse(TEXT("Mounted component ignored"),Trace());
    UProceduralMeshComponent* Held=NewObject<UProceduralMeshComponent>(Actor);
    Actor->AddInstanceComponent(Held); Held->RegisterComponent();
    Held->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Held->CreateMeshSection(0,{FVector(50,-50,-50),FVector(50,50,-50),FVector(50,0,50)},
        {0,1,2},{},{},{},{},false);
    Query.Snapshot(World,FVector::ZeroVector,1000,nullptr,Mesh);
    TestTrue(TEXT("Held component on mount actor remains sensed"),Trace());
    TestTrue(TEXT("Held surface distance"),FMath::Abs(Hit.Distance-50)<.001);
    Held->DestroyComponent();
    Snapshot();
    TestFalse(TEXT("Beyond range"),Query.Trace(World,FVector::ZeroVector,FVector(200,0,0),Params,Hit));
    TestTrue(TEXT("Two-sided scan triangles"),Query.Trace(World,FVector(500,0,0),FVector::ZeroVector,Params,Hit));
    Mesh->DestroyComponent(); Snapshot(); TestFalse(TEXT("Destroyed component removed"),Trace());
    AActor* FloorActor=World->SpawnActor<AActor>();
    UStaticMeshComponent* Floor=NewObject<UStaticMeshComponent>(FloorActor);
    FloorActor->AddInstanceComponent(Floor); FloorActor->SetRootComponent(Floor);
    Floor->SetStaticMesh(LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube")));
    Floor->SetCollisionEnabled(ECollisionEnabled::NoCollision); Floor->RegisterComponent();
    Floor->SetWorldLocation(FVector(100,0,0)); Floor->SetWorldScale3D(FVector(.1,1,1));
    UBoxComponent* HiddenBlocker=NewObject<UBoxComponent>(FloorActor);
    FloorActor->AddInstanceComponent(HiddenBlocker); HiddenBlocker->SetBoxExtent(FVector(10));
    HiddenBlocker->SetCollisionProfileName(TEXT("BlockAll")); HiddenBlocker->RegisterComponent();
    HiddenBlocker->SetWorldLocation(FVector(50,0,0)); HiddenBlocker->SetVisibility(false);
    AVertexSensorActor* Vertex=World->SpawnActor<AVertexSensorActor>();
    TArray<FString> Paths; FString Metadata;
    const TArray<float> Ranges=Vertex->TraceVisibilityRays(FVector::ZeroVector,
        {FVector(500,0,0),FVector(475,250.00025,0)},Paths,Metadata);
    TestEqual(TEXT("Sparse ray count"),Ranges.Num(),2);
    if (Ranges.Num()==2)
    {
        TestTrue(TEXT("NoCollision static visual triangle is queried"),FMath::Abs(Ranges[0]-.95f)<.001f);
        TestTrue(TEXT("Float32-rounded vertex on triangle edge is retained"),FMath::Abs(Ranges[1]-FVector(95,50,0).Length()*.01)<.0001);
    }
    if (Paths.Num()==2) TestEqual(TEXT("Sparse ray component identity"),Paths[0],Floor->GetPathName());
    Vertex->Destroy(); HiddenBlocker->DestroyComponent(); Floor->DestroyComponent();
    GEngine->DestroyWorldContext(World);
    World->DestroyWorld(false); return true;
}
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FSensorRigidVelocityTest,"SimCapture.SurfaceQuery.RigidVelocity",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FSensorRigidVelocityTest::RunTest(const FString&)
{
    UWorld* World=UWorld::CreateWorld(EWorldType::GamePreview,false);
    if (!TestNotNull(TEXT("World"),World)) return false;
    AActor* Actor=World->SpawnActor<AActor>();
    UBoxComponent* Box=NewObject<UBoxComponent>(Actor);
    Actor->AddInstanceComponent(Box);Actor->SetRootComponent(Box);
    Box->SetBoxExtent(FVector(10,40,40));Box->SetCollisionProfileName(TEXT("BlockAll"));Box->RegisterComponent();
    Box->SetWorldLocation(FVector(100,0,0));
    FSensorSurfaceQuery Query;FHitResult Hit;FVector Velocity;FCollisionQueryParams Params;
    auto Snapshot=[&](){return Query.Snapshot(World,FVector::ZeroVector,1000,nullptr,nullptr);};
    auto Trace=[&](){return Query.Trace(World,FVector(0,5,0),FVector(500,5,0),Params,Hit,&Velocity);};
    World->TimeSeconds=1;Snapshot();
    TestTrue(TEXT("Initial rigid hit"),Trace());
    TestTrue(TEXT("No invented startup velocity"),Velocity.IsNearlyZero());
    World->TimeSeconds=1.1;Box->SetWorldLocation(FVector(110,0,0),false,nullptr,ETeleportType::TeleportPhysics);Snapshot();
    TestTrue(TEXT("Translated rigid hit"),Trace());
    TestTrue(TEXT("Manual translation velocity"),Velocity.Equals(FVector(100,0,0),1.e-4));
    Query.Reset();Box->SetWorldLocation(FVector(100,0,0));World->TimeSeconds=2;Snapshot();
    World->TimeSeconds=2.1;Box->SetWorldRotation(FRotator(0,90,0),false,nullptr,ETeleportType::TeleportPhysics);Snapshot();
    TestTrue(TEXT("Rotating rigid hit"),Trace());
    // New contact (60,5,0) was material point (105,40,0) before the 90deg turn.
    TestTrue(TEXT("Rotation follows the struck material point"),Hit.ImpactPoint.Equals(FVector(60,5,0),1.e-3)
        && Velocity.Equals(FVector(-450,-350,0),1.e-2));
    Query.Reset();Snapshot();Trace();
    TestTrue(TEXT("Reset clears rigid velocity history"),Velocity.IsNearlyZero());
    Box->DestroyComponent();World->DestroyWorld(false);return true;
}
#endif
