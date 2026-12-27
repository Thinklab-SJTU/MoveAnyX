// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "SimCaptureSensorActor.h"
#include "SensorSurfaceQuery.h"
#include "RadarSensorActor.generated.h"

/** CARLA-style ray-cast radar. */
UCLASS()
class SIMCAPTURE_API ARadarSensorActor : public ASimCaptureSensorActor
{
	GENERATED_BODY()
public:
	ARadarSensorActor();
	virtual void BeginPlay() override;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|Radar") float RangeMeters = 100.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|Radar") float HorizontalFovDegrees = 30.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|Radar") float VerticalFovDegrees = 30.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|Radar") int32 PointsPerSecond = 1500;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|Radar") int32 RandomSeed = 0;
	/** Opt in to visible static LOD0 triangles for imported scenes without collision. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|Radar") bool bIncludeStaticVisualTriangles = false;
	virtual void InitializeSensor() override;
	virtual void CaptureFrame(FFrameCaptureData& OutData) override;
	UFUNCTION(BlueprintCallable, Category="SimCapture|Radar")
	void ConfigureRadar(float InRangeMeters, float InHorizontalFovDegrees,
		float InVerticalFovDegrees, int32 InPointsPerSecond, int32 InRandomSeed);
	UFUNCTION(BlueprintCallable, Category="SimCapture|Radar") TArray<float> CaptureRadar();
	UFUNCTION(BlueprintCallable, Category="SimCapture|Radar") TArray<float> CaptureRadarWithMetadata(FString& OutMetadata);
	UFUNCTION(BlueprintCallable, Category="SimCapture|Radar") FString GetSurfaceQueryDiagnostics() const { return SurfaceQuery.Diagnostics(); }
private:
	FSensorSurfaceQuery SurfaceQuery;
	FRandomStream RandomStream;
	FVector PreviousLocation = FVector::ZeroVector;
	bool bHasPreviousLocation = false;
	double PreviousSampleTime = -1.0;
	double ClockOriginSeconds = 0.0;
	TArray<float> LastMeasurement;
};
