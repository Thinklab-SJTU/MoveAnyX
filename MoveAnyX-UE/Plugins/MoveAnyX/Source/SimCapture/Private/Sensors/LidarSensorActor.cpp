// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "LidarSensorActor.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/PrimitiveComponent.h"
#include "Engine/World.h"
#include "RaySensorClock.h"

ALidarSensorActor::ALidarSensorActor()
{
	SensorLabel = TEXT("lidar");
	RandomStream.Initialize(RandomSeed);
	CaptureComponent2D->SetComponentTickEnabled(false);
	CaptureComponent2D->SetVisibility(false);
}

void ALidarSensorActor::InitializeSensor()
{
	ClockOriginSeconds = GetWorld() ? GetWorld()->GetTimeSeconds() : 0.0;
	SurfaceQuery.Reset();
	LastSampleTime = -1.0;
	LastMeasurement.Reset();
}

void ALidarSensorActor::BeginPlay()
{
	Super::BeginPlay();
	InitializeSensor();
}

void ALidarSensorActor::ConfigureLidar(
	const int32 InLaserChannels, const float InRangeMeters, const int32 InPointsPerSecond,
	const float InRotationFrequency, const float InUpperFovDegrees, const float InLowerFovDegrees,
	const float InHorizontalFovDegrees, const float InAtmosphereAttenuationRate,
	const float InNoiseStdDevMeters, const float InDropoffGeneralRate, const int32 InRandomSeed)
{
	LaserChannels = InLaserChannels;
	RangeMeters = InRangeMeters;
	PointsPerSecond = InPointsPerSecond;
	RotationFrequency = InRotationFrequency;
	UpperFovDegrees = InUpperFovDegrees;
	LowerFovDegrees = InLowerFovDegrees;
	HorizontalFovDegrees = InHorizontalFovDegrees;
	AtmosphereAttenuationRate = InAtmosphereAttenuationRate;
	NoiseStdDevMeters = InNoiseStdDevMeters;
	DropoffGeneralRate = InDropoffGeneralRate;
	RandomSeed = InRandomSeed;
	InitializeSensor();
}

float ALidarSensorActor::GaussianNoise()
{
	const float U1 = FMath::Max(RandomStream.GetFraction(), UE_SMALL_NUMBER);
	const float U2 = RandomStream.GetFraction();
	return FMath::Sqrt(-2.0f * FMath::Loge(U1)) * FMath::Cos(2.0f * PI * U2);
}

TArray<float> ALidarSensorActor::CaptureLidar()
{
	TArray<float> Result;
	UWorld* World = GetWorld();
	if (!World || LaserChannels <= 0 || PointsPerSecond <= 0 || RangeMeters <= 0.0f) return Result;
	const double Now = World->GetTimeSeconds();
	if (Now == LastSampleTime) return LastMeasurement;
	LastSampleTime = Now;
	LastMeasurement.Reset();
	const double Elapsed = FMath::Max(0.0, Now - ClockOriginSeconds);
	RandomStream.Initialize(SimCapture::RaySensorClock::SampleSeed(RandomSeed, Elapsed));

	const float DeltaTime = FMath::Max(World->GetDeltaSeconds(), 1.0f / 120.0f);
	const int32 ChannelCount = FMath::Clamp(LaserChannels, 1, 256);
	const int32 TotalRays = FMath::Clamp(FMath::RoundToInt(PointsPerSecond * DeltaTime), ChannelCount, 250000);
	const int32 PointsPerChannel = FMath::Max(1, TotalRays / ChannelCount);
	const float SafeHorizontalFov = FMath::Clamp(HorizontalFovDegrees, 0.1f, 360.0f);
	const float ScanDegrees = RotationFrequency * SafeHorizontalFov * DeltaTime;
	const double HorizontalAngleDegrees = SimCapture::RaySensorClock::SectorStart(Elapsed, RotationFrequency, SafeHorizontalFov);
	const FTransform SensorTransform = GetActorTransform();
	const FVector Start = SensorTransform.GetLocation();
	const float RangeCm = RangeMeters * 100.0f;

	FCollisionQueryParams Params(SCENE_QUERY_STAT(SimCaptureLidar), true, this);
	Params.bTraceComplex = true;
	Params.AddIgnoredActor(this);
	// HOI bodies and held objects can share one actor. Ignore only the mounted
	// body component; ignoring the whole actor would erase the held object.
	UPrimitiveComponent* Mount=GetRootComponent() ? Cast<UPrimitiveComponent>(GetRootComponent()->GetAttachParent()) : nullptr;
	if (Mount) Params.AddIgnoredComponent(Mount);
	if (!SurfaceQuery.Snapshot(World, Start, RangeCm, this, Mount, bIncludeStaticVisualTriangles)) return Result;

	Result.Reserve(TotalRays * 4);
	for (int32 Channel = 0; Channel < ChannelCount; ++Channel)
	{
		const float Alpha = ChannelCount == 1 ? 0.5f : static_cast<float>(Channel) / (ChannelCount - 1);
		const float Vertical = FMath::Lerp(UpperFovDegrees, LowerFovDegrees, Alpha);
		for (int32 Point = 0; Point < PointsPerChannel; ++Point)
		{
			if (DropoffGeneralRate > 0.0f && RandomStream.GetFraction() < DropoffGeneralRate) continue;
			const float T = (static_cast<float>(Point) + 0.5f) / PointsPerChannel;
			const float Horizontal = HorizontalAngleDegrees + ScanDegrees * T - SafeHorizontalFov * 0.5f;
			const FVector LocalDirection = FRotator(Vertical, Horizontal, 0.0f).Vector();
			const FVector Direction = SensorTransform.TransformVectorNoScale(LocalDirection).GetSafeNormal();
			FHitResult Hit;
			if (!SurfaceQuery.Trace(World, Start, Start + Direction * RangeCm, Params, Hit)) continue;

			// Sensor-local metres are rigid axes, never inherited bone/actor scale.
			FVector LocalPointMeters = SensorTransform.InverseTransformPositionNoScale(Hit.ImpactPoint) * 0.01f;
			if (NoiseStdDevMeters > UE_SMALL_NUMBER)
			{
				LocalPointMeters += LocalPointMeters.GetSafeNormal() * (GaussianNoise() * NoiseStdDevMeters);
			}
			const float Intensity = FMath::Exp(-AtmosphereAttenuationRate * LocalPointMeters.Length());
			Result.Add(LocalPointMeters.X);
			Result.Add(LocalPointMeters.Y);
			Result.Add(LocalPointMeters.Z);
			Result.Add(Intensity);
		}
	}

	LastMeasurement = Result;
	return Result;
}

TArray<float> ALidarSensorActor::CaptureLidarWithMetadata(FString& OutMetadata)
{
    TArray<float> Data=CaptureLidar(); OutMetadata=SurfaceQuery.Diagnostics(); return Data;
}

void ALidarSensorActor::CaptureFrame(FFrameCaptureData& OutData)
{
	OutData.LidarPoints = CaptureLidar();
	OutData.bHasLidar = true;
}
