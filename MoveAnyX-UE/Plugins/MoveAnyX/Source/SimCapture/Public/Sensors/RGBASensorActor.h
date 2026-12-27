// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "CoreMinimal.h"
#include "SimCaptureSensorActor.h"
#include "RGBASensorActor.generated.h"

/** RGB / lit sensor actor. */
UCLASS()
class SIMCAPTURE_API ARGBASensorActor : public ASimCaptureSensorActor
{
	GENERATED_BODY()

public:
	ARGBASensorActor();

	virtual void CaptureFrame(FFrameCaptureData& OutData) override;

	/** Render this sensor's current view to a fixed path (for the live fp/tp view the
	 *  control window reads from disk). Overwrites Path with the latest frame. */
	void SaveLiveView(const FString& Path);

protected:
	virtual void ConfigureCaptureComponent() override;
};
