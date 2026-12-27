// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#pragma once

#include "HumanoidInteractionAnimInstance.h"
#include "FetchInteractionAnimInstance.generated.h"

/** Searched one-hand fetch playback. The other arm remains source-authored. */
UCLASS(Transient, Blueprintable)
class SIMCAPTURE_API UFetchInteractionAnimInstance : public UHumanoidInteractionAnimInstance
{
	GENERATED_BODY()

public:
	UFetchInteractionAnimInstance();
	void CaptureHoldingArm(bool bLeft);
	void ClearHoldingArm();
	bool bHoldArm = false;
	TSet<FName> HoldingArmBones;
	FPoseSnapshot HoldingPose;
protected:
	virtual FAnimInstanceProxy* CreateAnimInstanceProxy() override;
};
