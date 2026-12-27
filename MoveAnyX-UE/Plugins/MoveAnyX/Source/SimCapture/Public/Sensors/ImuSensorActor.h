// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "SimCaptureSensorActor.h"
#include "ImuSensorActor.generated.h"

/** First-order inertial measurement model in sensor coordinates and SI units. */
UCLASS()
class SIMCAPTURE_API AImuSensorActor : public ASimCaptureSensorActor
{
	GENERATED_BODY()
public:
	AImuSensorActor();
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|IMU") float GravityMetersPerSecondSquared = 9.81f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|IMU") float AccelerometerNoiseStdDev = 0.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|IMU") float GyroscopeNoiseStdDev = 0.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="SimCapture|IMU") int32 RandomSeed = 0;

	UFUNCTION(BlueprintCallable, Category="SimCapture|IMU")
	void ConfigureImu(float InGravityMetersPerSecondSquared, float InAccelerometerNoiseStdDev,
		float InGyroscopeNoiseStdDev, int32 InRandomSeed);
	UFUNCTION(BlueprintCallable, Category="SimCapture|IMU") TArray<float> CaptureImu();
	virtual void InitializeSensor() override;
	virtual void CaptureFrame(FFrameCaptureData& OutData) override;
private:
	FVector PreviousLocation = FVector::ZeroVector;
	FVector PreviousVelocity = FVector::ZeroVector;
	FQuat PreviousRotation = FQuat::Identity;
	bool bHasPreviousSample = false;
	bool bHasPreviousVelocity = false;
	double PreviousSampleTime = -1.0;
	double PreviousVelocityInterval = 0.0;
	TArray<float> LastMeasurement;
	FRandomStream RandomStream;
};
