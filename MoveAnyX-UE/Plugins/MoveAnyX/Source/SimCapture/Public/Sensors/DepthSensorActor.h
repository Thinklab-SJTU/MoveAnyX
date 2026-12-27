// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "SimCaptureSensorActor.h"
#include "DepthSensorActor.generated.h"

/** Depth sensor actor. */
UCLASS()
class SIMCAPTURE_API ADepthSensorActor : public ASimCaptureSensorActor
{
	GENERATED_BODY()

public:
	ADepthSensorActor();

	virtual void CaptureFrame(FFrameCaptureData& OutData) override;

protected:
	virtual void ConfigureCaptureComponent() override;
	virtual EPixelFormat GetRenderTargetFormat() const override { return PF_FloatRGBA; }
	virtual bool GetUseLinearGamma() const override { return true; }
};
