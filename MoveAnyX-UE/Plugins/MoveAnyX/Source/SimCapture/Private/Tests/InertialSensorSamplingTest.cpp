#if WITH_DEV_AUTOMATION_TESTS
#include "Misc/AutomationTest.h"
#include "Engine/World.h"
#include "ImuSensorActor.h"
#include "GnssSensorActor.h"
#include "LidarSensorActor.h"
#include "RadarSensorActor.h"
#include "ProceduralMeshComponent.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FInertialSensorSamplingTest,"SimCapture.Sampling.InertialStartup",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FInertialSensorSamplingTest::RunTest(const FString&)
{
    UWorld* World=UWorld::CreateWorld(EWorldType::GamePreview,false);
    if (!TestNotNull(TEXT("World"),World)) return false;
    AImuSensorActor* Imu=World->SpawnActor<AImuSensorActor>();
    Imu->ConfigureImu(9.81f,0,0,0);
    Imu->SetActorLocation(FVector(10000,20000,30000));
    auto Data=Imu->CaptureImu();
    TestEqual(TEXT("IMU schema"),Data.Num(),7);
    TestTrue(TEXT("Mount relocation does not invent acceleration"),FMath::Abs(Data[0])+FMath::Abs(Data[1])<1.e-6);
    TestTrue(TEXT("Stationary specific force"),FMath::Abs(Data[2]-9.81f)<1.e-5);
    TestTrue(TEXT("Repeated paused read is stable"),Data==Imu->CaptureImu());
    AGnssSensorActor* Gnss=World->SpawnActor<AGnssSensorActor>();
    Gnss->ConfigureGnss(31,121,10); Gnss->SetActorLocation(FVector(0,0,250));
    auto Fix=Gnss->CaptureGnss();
    TestEqual(TEXT("Latitude"),Fix[0],31.0);TestEqual(TEXT("Longitude"),Fix[1],121.0);
    TestEqual(TEXT("Altitude cm to metres"),Fix[2],12.5);
    World->DestroyWorld(false);return true;
}
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FRayRepeatedSamplingTest,"SimCapture.Sampling.RepeatedRayRead",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)
bool FRayRepeatedSamplingTest::RunTest(const FString&)
{
    UWorld* World=UWorld::CreateWorld(EWorldType::GamePreview,false);
    if (!TestNotNull(TEXT("World"),World)) return false;
    AActor* Wall=World->SpawnActor<AActor>();
    auto* Mesh=NewObject<UProceduralMeshComponent>(Wall);
    Wall->AddInstanceComponent(Mesh);Wall->SetRootComponent(Mesh);Mesh->RegisterComponent();
    Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Mesh->CreateMeshSection(0,{FVector(100,-1000,-1000),FVector(100,1000,-1000),FVector(100,0,1000)},
        {0,1,2},{},{},{},{},false);
    auto* Lidar=World->SpawnActor<ALidarSensorActor>();
    Lidar->ConfigureLidar(1,10,1000,10,0,0,90,0,.01,0,11);
    const auto Points=Lidar->CaptureLidar();
    TestTrue(TEXT("LiDAR has returns"),!Points.IsEmpty());
    TestTrue(TEXT("LiDAR repeated read preserves scan and noise"),Points==Lidar->CaptureLidar());
    auto* Radar=World->SpawnActor<ARadarSensorActor>();
    Radar->ConfigureRadar(10,1,1,1000,11);
    const auto Detections=Radar->CaptureRadar();
    TestTrue(TEXT("Radar has returns"),!Detections.IsEmpty());
    TestTrue(TEXT("Radar repeated read preserves rays and Doppler"),Detections==Radar->CaptureRadar());
    World->DestroyWorld(false);return true;
}
#endif
