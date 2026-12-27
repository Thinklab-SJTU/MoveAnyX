// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "RadarSensorActor.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/PrimitiveComponent.h"
#include "Engine/World.h"
#include "RaySensorClock.h"

ARadarSensorActor::ARadarSensorActor()
{
	SensorLabel = TEXT("radar");
	RandomStream.Initialize(RandomSeed);
	CaptureComponent2D->SetComponentTickEnabled(false);
	CaptureComponent2D->SetVisibility(false);
}

void ARadarSensorActor::InitializeSensor()
{
	ClockOriginSeconds = GetWorld() ? GetWorld()->GetTimeSeconds() : 0.0;
	PreviousLocation = GetActorLocation();
	bHasPreviousLocation = false;
	PreviousSampleTime = -1.0;
	LastMeasurement.Reset();
	SurfaceQuery.Reset();
}

void ARadarSensorActor::BeginPlay()
{
	Super::BeginPlay();
	InitializeSensor();
}

void ARadarSensorActor::ConfigureRadar(
	const float InRangeMeters, const float InHorizontalFovDegrees,
	const float InVerticalFovDegrees, const int32 InPointsPerSecond, const int32 InRandomSeed)
{
	RangeMeters = InRangeMeters;
	HorizontalFovDegrees = InHorizontalFovDegrees;
	VerticalFovDegrees = InVerticalFovDegrees;
	PointsPerSecond = InPointsPerSecond;
	RandomSeed = InRandomSeed;
	InitializeSensor();
}

TArray<float> ARadarSensorActor::CaptureRadar()
{
	TArray<float> Result;
	UWorld* World = GetWorld();
	if (!World || PointsPerSecond <= 0 || RangeMeters <= 0.0f) return Result;
	const double Now = World->GetTimeSeconds();
	if (Now == PreviousSampleTime) return LastMeasurement;
	LastMeasurement.Reset();
	const double Elapsed = FMath::Max(0.0, Now - ClockOriginSeconds);
	RandomStream.Initialize(SimCapture::RaySensorClock::SampleSeed(RandomSeed, Elapsed));

	const float DeltaTime = FMath::Max(World->GetDeltaSeconds(), 1.0f / 120.0f);
	const int32 RayCount = FMath::Clamp(FMath::RoundToInt(PointsPerSecond * DeltaTime), 1, 250000);
	const FTransform SensorTransform = GetActorTransform();
	const FVector Start = SensorTransform.GetLocation();
	const double SampleDt=Now-PreviousSampleTime;
	const FVector SensorVelocity = bHasPreviousLocation && SampleDt>1.e-6 ? (Start - PreviousLocation) / SampleDt : FVector::ZeroVector;
	PreviousLocation = Start;
	bHasPreviousLocation = true;
	PreviousSampleTime = Now;

	const float RangeCm = RangeMeters * 100.0f;
	const float MaxY = FMath::Tan(FMath::DegreesToRadians(HorizontalFovDegrees * 0.5f)) * RangeCm;
	const float MaxZ = FMath::Tan(FMath::DegreesToRadians(VerticalFovDegrees * 0.5f)) * RangeCm;
	FCollisionQueryParams Params(SCENE_QUERY_STAT(SimCaptureRadar), true, this);
	Params.bTraceComplex = true;
	Params.AddIgnoredActor(this);
	UPrimitiveComponent* Mount=GetRootComponent() ? Cast<UPrimitiveComponent>(GetRootComponent()->GetAttachParent()) : nullptr;
	if (Mount) Params.AddIgnoredComponent(Mount);
	if (!SurfaceQuery.Snapshot(World, Start, FVector(RangeCm,MaxY,MaxZ).Length(), this, Mount, bIncludeStaticVisualTriangles)) return Result;

	Result.Reserve(RayCount * 4);
	for (int32 Index = 0; Index < RayCount; ++Index)
	{
		const float Radius = RandomStream.GetFraction();
		const float Angle = RandomStream.FRandRange(0.0f, 2.0f * PI);
		const FVector LocalEnd(RangeCm, MaxY * Radius * FMath::Cos(Angle), MaxZ * Radius * FMath::Sin(Angle));
		const FVector End = SensorTransform.TransformPositionNoScale(LocalEnd);
		FHitResult Hit;
		FVector TargetVelocity;
		if (!SurfaceQuery.Trace(World, Start, End, Params, Hit, &TargetVelocity)) continue;

		const FVector Direction = (Hit.ImpactPoint - Start).GetSafeNormal();
		const float RelativeVelocity = FVector::DotProduct(TargetVelocity - SensorVelocity, Direction) * 0.01f;
		const FVector LocalDirection = SensorTransform.InverseTransformVectorNoScale(Direction);
		const float Azimuth = FMath::Atan2(LocalDirection.Y, LocalDirection.X);
		const float Elevation = FMath::Atan2(LocalDirection.Z, FVector2D(LocalDirection.X, LocalDirection.Y).Size());
		Result.Add(RelativeVelocity);
		Result.Add(Azimuth);
		Result.Add(Elevation);
		Result.Add(Hit.Distance * 0.01f);
	}
	LastMeasurement = Result;
	return Result;
}

TArray<float> ARadarSensorActor::CaptureRadarWithMetadata(FString& OutMetadata)
{
    TArray<float> Data=CaptureRadar(); OutMetadata=SurfaceQuery.Diagnostics(); return Data;
}

void ARadarSensorActor::CaptureFrame(FFrameCaptureData& OutData)
{
	OutData.RadarDetections = CaptureRadar();
	OutData.bHasRadar = true;
}
