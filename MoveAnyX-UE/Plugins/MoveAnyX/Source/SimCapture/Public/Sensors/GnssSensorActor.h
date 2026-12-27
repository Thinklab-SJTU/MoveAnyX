// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "SimCaptureSensorActor.h"
#include "GnssSensorActor.generated.h"

/** Local tangent-plane GNSS sensor. Unreal origin is the configurable WGS84 datum. */
UCLASS()
class SIMCAPTURE_API AGnssSensorActor : public ASimCaptureSensorActor
{
	GENERATED_BODY()
public:
	AGnssSensorActor();

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|GNSS") double OriginLatitudeDegrees = 0.0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|GNSS") double OriginLongitudeDegrees = 0.0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|GNSS") double OriginAltitudeMeters = 0.0;

	UFUNCTION(BlueprintCallable, Category="SimCapture|GNSS")
	void ConfigureGnss(double InOriginLatitudeDegrees, double InOriginLongitudeDegrees, double InOriginAltitudeMeters);
	UFUNCTION(BlueprintCallable, Category="SimCapture|GNSS") TArray<double> CaptureGnss();
	virtual void CaptureFrame(FFrameCaptureData& OutData) override;
};
