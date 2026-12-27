#pragma once

#include "CoreMinimal.h"
#include "Components/PoseableMeshComponent.h"
#include "ReplayPoseableMeshComponent.generated.h"

class USkinnedAsset;

/** Keep the previous rendered pose across the replay solver's intermediate bone updates. */
UCLASS()
class MOVEANYX_API UReplayPoseableMeshComponent : public UPoseableMeshComponent
{
    GENERATED_BODY()

protected:
    virtual void CreateRenderState_Concurrent(FRegisterComponentContext* Context) override;
    virtual void SendRenderDynamicData_Concurrent() override;

private:
    TWeakObjectPtr<USkinnedAsset> SubmittedAsset;
    uint64 SubmittedFrame = MAX_uint64;
    TArray<FTransform> SubmittedPose;
    TArray<FTransform> PreviousRenderedPose;
    TArray<uint8> SubmittedVisibility;
    TArray<uint8> PreviousRenderedVisibility;
};
