// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#include "ImuSensorActor.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"

AImuSensorActor::AImuSensorActor()
{
	SensorLabel = TEXT("imu");
	RandomStream.Initialize(RandomSeed);
	if (CaptureComponent2D)
	{
		CaptureComponent2D->SetComponentTickEnabled(false);
	}
}

void AImuSensorActor::ConfigureImu(const float InGravityMetersPerSecondSquared, const float InAccelerometerNoiseStdDev,
	const float InGyroscopeNoiseStdDev, const int32 InRandomSeed)
{
	GravityMetersPerSecondSquared = FMath::Max(0.0f, InGravityMetersPerSecondSquared);
	AccelerometerNoiseStdDev = FMath::Max(0.0f, InAccelerometerNoiseStdDev);
	GyroscopeNoiseStdDev = FMath::Max(0.0f, InGyroscopeNoiseStdDev);
	RandomSeed = InRandomSeed;
	InitializeSensor();
}

void AImuSensorActor::InitializeSensor()
{
	RandomStream.Initialize(RandomSeed);
	PreviousLocation = GetActorLocation();
	PreviousVelocity = FVector::ZeroVector;
	PreviousRotation = GetActorQuat();
	bHasPreviousSample = false;
	bHasPreviousVelocity = false;
	PreviousSampleTime = -1.0;
	PreviousVelocityInterval = 0.0;
	LastMeasurement.Reset();
}

TArray<float> AImuSensorActor::CaptureImu()
{
	TArray<float> Result;
	UWorld* World = GetWorld();
	if (!World) return Result;
	const double Now = World->GetTimeSeconds();
	const double Dt = bHasPreviousSample ? Now - PreviousSampleTime : 0.0;
	// Sensor sampling may skip simulation ticks. Repeated reads of one world
	// instant must not invent acceleration or advance noise/history.
	if (bHasPreviousSample && Dt <= 1.e-6) return LastMeasurement;
	const FVector Location = GetActorLocation();
	const FQuat Rotation = GetActorQuat();
	FVector AccelerationWorld = FVector::ZeroVector;
	FVector AngularVelocityLocal = FVector::ZeroVector;
	if (bHasPreviousSample)
	{
		const FVector VelocityNow = (Location - PreviousLocation) / Dt;
		// Finite-difference velocities represent interval midpoints. Two
		// intervals are required before acceleration is observable.
		if (bHasPreviousVelocity)
			AccelerationWorld = (VelocityNow - PreviousVelocity) / (0.5 * (Dt + PreviousVelocityInterval));
		FQuat Delta = PreviousRotation.Inverse() * Rotation;
		Delta.Normalize();
		FVector Axis;
		float Angle;
		Delta.ToAxisAndAngle(Axis, Angle);
		if (Angle > PI) Angle -= 2.0f * PI;
		AngularVelocityLocal = Axis * (Angle / Dt);
	}
	if (bHasPreviousSample)
	{
		PreviousVelocity = (Location - PreviousLocation) / Dt;
		PreviousVelocityInterval = Dt;
		bHasPreviousVelocity = true;
	}
	PreviousLocation = Location;
	PreviousRotation = Rotation;
	bHasPreviousSample = true;
	PreviousSampleTime = Now;
	// Specific force: inertial acceleration minus world gravity, expressed in sensor axes.
	FVector SpecificForce = Rotation.UnrotateVector(AccelerationWorld - FVector(0.0, 0.0, -GravityMetersPerSecondSquared * 100.0)) * 0.01;
	auto GaussianNoise = [this]()
	{
		const float U1 = FMath::Max(RandomStream.FRand(), 1.0e-7f);
		const float U2 = RandomStream.FRand();
		return FMath::Sqrt(-2.0f * FMath::Loge(U1)) * FMath::Cos(2.0f * PI * U2);
	};
	SpecificForce.X += GaussianNoise() * AccelerometerNoiseStdDev;
	SpecificForce.Y += GaussianNoise() * AccelerometerNoiseStdDev;
	SpecificForce.Z += GaussianNoise() * AccelerometerNoiseStdDev;
	AngularVelocityLocal.X += GaussianNoise() * GyroscopeNoiseStdDev;
	AngularVelocityLocal.Y += GaussianNoise() * GyroscopeNoiseStdDev;
	AngularVelocityLocal.Z += GaussianNoise() * GyroscopeNoiseStdDev;
	const FVector Forward = Rotation.GetForwardVector().GetSafeNormal2D();
	const float Compass = FMath::Fmod(FMath::Atan2(Forward.X, Forward.Y) + 2.0f * PI, 2.0f * PI);
	Result = { (float)SpecificForce.X, (float)SpecificForce.Y, (float)SpecificForce.Z,
		(float)AngularVelocityLocal.X, (float)AngularVelocityLocal.Y, (float)AngularVelocityLocal.Z, Compass };
	LastMeasurement = Result;
	return Result;
}

void AImuSensorActor::CaptureFrame(FFrameCaptureData& OutData)
{
	OutData.ImuMeasurements = CaptureImu();
	OutData.bHasImu = true;
}
