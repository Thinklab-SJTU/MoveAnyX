#pragma once

#include "BoneControllers/AnimNode_SkeletalControlBase.h"
#include "EgoVaultTypes.h"
#include "../NavigationFootSurface.h"
#include "AnimNode_EgoTerrainFeet.generated.h"

struct FAnimNode_MotionMatching;
class UAnimationAsset;
class UAnimSequence;

USTRUCT(BlueprintType)
struct MOVEANYX_API FEgoLimbBones
{
    GENERATED_BODY()
    UPROPERTY(EditAnywhere, Category="Limb") FBoneReference Proximal;
    UPROPERTY(EditAnywhere, Category="Limb") FBoneReference Bend;
    UPROPERTY(EditAnywhere, Category="Limb") FBoneReference Distal;

    void Initialize(const FBoneContainer& Bones);
    bool IsValid(const FBoneContainer& Bones) const;
};

/** Applies terrain locomotion goals to explicitly configured limb chains. */
USTRUCT(BlueprintInternalUseOnly)
struct MOVEANYX_API FAnimNode_EgoTerrainFeet : public FAnimNode_SkeletalControlBase
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, Category="Rig") FBoneReference Pelvis;
    UPROPERTY(EditAnywhere, Category="Rig") FEgoLimbBones Left;
    UPROPERTY(EditAnywhere, Category="Rig") FEgoLimbBones Right;
    /** Place this instance after the authored pose and foot lock in the graph. */
    UPROPERTY(EditAnywhere, Category="Ground") bool bGroundClearanceOnly = false;

    virtual bool HasPreUpdate() const override { return true; }
    // Consume a requested one-shot at the next update of the source animation graph.
    void QueueTurn(FAnimNode_MotionMatching* Matching, UAnimSequence* Sequence, float BlendSeconds, float ClipYawDegrees = 0.f);
    bool HasQueuedTurn() const { return PendingTurnSequence != nullptr; }
    virtual void UpdateComponentPose_AnyThread(const FAnimationUpdateContext& Context) override;
    virtual void EvaluateComponentPose_AnyThread(FComponentSpacePoseContext& Output) override;
    virtual void PreUpdate(const UAnimInstance* Anim) override;
    virtual void InitializeBoneReferences(const FBoneContainer& Bones) override;
    virtual bool IsValidToEvaluate(const USkeleton* Skeleton, const FBoneContainer& Bones) override;
    virtual void EvaluateSkeletalControl_AnyThread(FComponentSpacePoseContext& Output,
        TArray<FBoneTransform>& Out) override;

private:
    FAnimNode_MotionMatching* PendingTurnPlayer = nullptr;
    UPROPERTY(Transient) TObjectPtr<UAnimSequence> PendingTurnSequence;
    float PendingTurnBlend = 0.f;
    FAnimNode_MotionMatching* TurnBlendStack = nullptr;
    TMap<TWeakObjectPtr<UAnimationAsset>, FQuat> TurnClipBasis;
    void ApplyGroundClearance(FComponentSpacePoseContext& Output, TArray<FBoneTransform>& Out);

    TWeakObjectPtr<UClass> GroundGraphClass;
    bool bOwnsGroundClearance = false;
    bool bApplyGroundClearance = false;
    TWeakObjectPtr<USkeletalMesh> SoleMesh;
    TArray<NavigationFootLock::FSoleSample> Soles[2];
    TOptional<FPlane> FloorPlanes[2];
    float GroundContactWeights[2] = {0.f, 0.f};
    FTransform Component = FTransform::Identity;
    FVector BodyRight = FVector::RightVector;
    FVector PelvisOffset = FVector::ZeroVector;
    FVector FootTargets[2] = {FVector::ZeroVector, FVector::ZeroVector};
    float FootWeights[2] = {0.0f, 0.0f};
    FEgoVaultFootTarget VaultFeet[2];
    bool bVault = false;
    bool bEnable = false;
    bool bAbsolute = false;
};
