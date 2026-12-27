// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#include "GnssSensorActor.h"
#include "Components/SceneCaptureComponent2D.h"

namespace
{
	constexpr double Wgs84A = 6378137.0;
	constexpr double Wgs84E2 = 6.69437999014e-3;
}

AGnssSensorActor::AGnssSensorActor()
{
	SensorLabel = TEXT("gnss");
	if (CaptureComponent2D)
	{
		CaptureComponent2D->SetComponentTickEnabled(false);
	}
}

void AGnssSensorActor::ConfigureGnss(const double InOriginLatitudeDegrees, const double InOriginLongitudeDegrees, const double InOriginAltitudeMeters)
{
	OriginLatitudeDegrees = FMath::Clamp(InOriginLatitudeDegrees, -90.0, 90.0);
	OriginLongitudeDegrees = FMath::Clamp(InOriginLongitudeDegrees, -180.0, 180.0);
	OriginAltitudeMeters = InOriginAltitudeMeters;
}

TArray<double> AGnssSensorActor::CaptureGnss()
{
	const FVector LocalMeters = GetActorLocation() * 0.01;
	const double Phi = FMath::DegreesToRadians(OriginLatitudeDegrees);
	const double SinPhi = FMath::Sin(Phi);
	const double Denom = FMath::Sqrt(1.0 - Wgs84E2 * SinPhi * SinPhi);
	const double PrimeVerticalRadius = Wgs84A / Denom;
	const double MeridionalRadius = Wgs84A * (1.0 - Wgs84E2) / (Denom * Denom * Denom);
	const double Latitude = OriginLatitudeDegrees + FMath::RadiansToDegrees(LocalMeters.Y / MeridionalRadius);
	const double CosPhi = FMath::Max(FMath::Abs(FMath::Cos(Phi)), 1.0e-8);
	const double Longitude = OriginLongitudeDegrees + FMath::RadiansToDegrees(LocalMeters.X / (PrimeVerticalRadius * CosPhi));
	TArray<double> Result;
	Result.Reserve(3);
	Result.Add(Latitude);
	Result.Add(Longitude);
	Result.Add(OriginAltitudeMeters + LocalMeters.Z);
	return Result;
}

void AGnssSensorActor::CaptureFrame(FFrameCaptureData& OutData)
{
	OutData.GnssFix = CaptureGnss();
	OutData.bHasGnss = true;
}
