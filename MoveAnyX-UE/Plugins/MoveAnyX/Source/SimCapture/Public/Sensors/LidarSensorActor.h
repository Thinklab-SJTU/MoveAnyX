// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "SimCaptureSensorActor.h"
#include "SensorSurfaceQuery.h"
#include "LidarSensorActor.generated.h"

/** CARLA-style rotating ray-cast LiDAR. Returned points are sensor-local metres. */
UCLASS()
class SIMCAPTURE_API ALidarSensorActor : public ASimCaptureSensorActor
{
	GENERATED_BODY()
public:
	ALidarSensorActor();
	virtual void BeginPlay() override;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") int32 LaserChannels = 32;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") float RangeMeters = 100.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") int32 PointsPerSecond = 56000;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") float RotationFrequency = 10.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") float UpperFovDegrees = 10.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") float LowerFovDegrees = -30.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") float HorizontalFovDegrees = 360.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") float AtmosphereAttenuationRate = 0.004f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") float NoiseStdDevMeters = 0.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") float DropoffGeneralRate = 0.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") int32 RandomSeed = 0;
	/** Opt in to visible static LOD0 triangles for imported scenes without collision. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|LiDAR") bool bIncludeStaticVisualTriangles = false;
	virtual void InitializeSensor() override;
	virtual void CaptureFrame(FFrameCaptureData& OutData) override;
	UFUNCTION(BlueprintCallable, Category="SimCapture|LiDAR")
	void ConfigureLidar(int32 InLaserChannels, float InRangeMeters, int32 InPointsPerSecond,
		float InRotationFrequency, float InUpperFovDegrees, float InLowerFovDegrees,
		float InHorizontalFovDegrees, float InAtmosphereAttenuationRate,
		float InNoiseStdDevMeters, float InDropoffGeneralRate, int32 InRandomSeed);
	UFUNCTION(BlueprintCallable, Category="SimCapture|LiDAR") TArray<float> CaptureLidar();
	UFUNCTION(BlueprintCallable, Category="SimCapture|LiDAR") TArray<float> CaptureLidarWithMetadata(FString& OutMetadata);
	UFUNCTION(BlueprintCallable, Category="SimCapture|LiDAR") FString GetSurfaceQueryDiagnostics() const { return SurfaceQuery.Diagnostics(); }
private:
	FSensorSurfaceQuery SurfaceQuery;
	double ClockOriginSeconds = 0.0;
	FRandomStream RandomStream;
	double LastSampleTime = -1.0;
	TArray<float> LastMeasurement;
	float GaussianNoise();
};
