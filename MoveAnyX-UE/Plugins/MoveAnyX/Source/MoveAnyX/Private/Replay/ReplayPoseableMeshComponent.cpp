#include "ReplayPoseableMeshComponent.h"
#include "Engine/SkinnedAsset.h"

void UReplayPoseableMeshComponent::CreateRenderState_Concurrent(FRegisterComponentContext* Context)
{
    SubmittedAsset.Reset();
    SubmittedFrame = MAX_uint64;
    SubmittedPose.Reset();
    SubmittedVisibility.Reset();
    PreviousRenderedPose.Reset();
    PreviousRenderedVisibility.Reset();
    Super::CreateRenderState_Concurrent(Context);
}

void UReplayPoseableMeshComponent::SendRenderDynamicData_Concurrent()
{
    const TArray<FTransform>& CurrentPose = GetComponentSpaceTransforms();
    const TArray<uint8>& CurrentVisibility = GetBoneVisibilityStates();
    USkinnedAsset* Asset = GetSkinnedAsset();

    if (Asset && !CurrentPose.IsEmpty())
    {
        if (SubmittedAsset.Get() != Asset || SubmittedPose.Num() != CurrentPose.Num())
        {
            // A new mesh has no previous rendered pose.
            PreviousRenderedPose = CurrentPose;
            PreviousRenderedVisibility = CurrentVisibility;
        }
        else if (SubmittedFrame != GFrameCounter)
        {
            // Several IK iterations may flip the component buffers in a single
            // game frame. Their intermediate poses never reached the renderer.
            PreviousRenderedPose = SubmittedPose;
            PreviousRenderedVisibility = SubmittedVisibility;
        }

        if (bDoubleBufferedComponentSpaceTransforms)
        {
            GetEditableComponentSpaceTransforms() = PreviousRenderedPose;
            GetEditableBoneVisibilityStates() = PreviousRenderedVisibility;
        }
        else
        {
            PreviousComponentSpaceTransformsArray = PreviousRenderedPose;
            PreviousBoneVisibilityStates = PreviousRenderedVisibility;
        }

        SubmittedAsset = Asset;
        SubmittedFrame = GFrameCounter;
        SubmittedPose = CurrentPose;
        SubmittedVisibility = CurrentVisibility;
    }

    Super::SendRenderDynamicData_Concurrent();
}
